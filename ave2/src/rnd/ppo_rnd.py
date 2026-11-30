"""PPO с двумя value-головами и RND (Путь A).

Что реализовано по Burda et al. (2018), разд. 2.2–2.3:

* два потока наград: эпизодический внешний и **неэпизодический** внутренний
  (GAE внутренней награды не обрывается на ``done``);
* раздельные дисконты γ_E и γ_I;
* преимущество ``A = c_E * A_E + c_I * A_I``;
* лосс критика = MSE(V_E) + MSE(V_I);
* r_int делится на std дисконтированных внутренних возвратов
  (оценка по всему роллауту), а не на std самой ошибки;
* предиктор RND обучается минибатчами по наблюдениям роллаута.

Совместимость: написано под stable-baselines3 >= 2.0 (gymnasium).
``collect_rollouts`` и ``train`` переопределены целиком и опираются только
на публичные/стабильные атрибуты PPO.
"""

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import obs_as_tensor
from torch.nn import functional as F

from .buffer import DualRolloutBuffer
from .gae import compute_gae, discounted_forward_returns
from .rnd_module import RNDModule
from .running_mean_std import RunningMeanStd


class RNDPPO(PPO):
    """PPO + RND с раздельными головами.

    :param rnd_module: модуль RND (тот же объект, что в ``IntrinsicRewardWrapper``).
        Опционален только ради ``PPO.load`` (инференс); для обучения обязателен.
    :param ext_coef: c_E — вес внешнего преимущества
    :param int_coef: c_I — вес внутреннего преимущества
    :param gamma_int: γ_I — дисконт внутренней награды
    :param rnd_epochs: эпох обучения предиктора на каждом роллауте
    :param rnd_batch_size: размер минибатча предиктора
    :param rnd_update_proportion: доля наблюдений роллаута, на которых учится предиктор
    """

    def __init__(
        self,
        *args,
        rnd_module: RNDModule | None = None,
        ext_coef: float = 2.0,
        int_coef: float = 1.0,
        gamma_int: float = 0.99,
        int_norm: str = "running",
        rnd_epochs: int = 4,
        rnd_batch_size: int = 32,
        rnd_update_proportion: float = 1.0,
        stats_hook=None,
        **kwargs,
    ) -> None:
        # Атрибуты нужно задать до super().__init__ — он вызывает _setup_model().
        self.rnd_module = rnd_module
        self.ext_coef = ext_coef
        self.int_coef = int_coef
        self.gamma_int = gamma_int
        if int_norm not in ("running", "rollout"):
            raise ValueError("int_norm должен быть 'running' или 'rollout'")
        # running: std бегущей статистики всех роллаутов (как в статье);
        # rollout: std возвратов текущего роллаута (не помнит начальный всплеск новизны).
        self.int_norm = int_norm
        self.rnd_epochs = rnd_epochs
        self.rnd_batch_size = rnd_batch_size
        self.rnd_update_proportion = rnd_update_proportion
        # Вызывается в конце train() как stats_hook(num_timesteps, {ключ: значение}).
        # logger.record для этого не годится: SB3 делает dump_logs ДО train(),
        # и значения из train() попадали бы в файл со сдвигом на роллаут.
        self.stats_hook = stats_hook
        self.int_ret_rms = RunningMeanStd(shape=())
        self.dual_buffer: DualRolloutBuffer | None = None
        self._rff_state: np.ndarray | None = None
        self._rnd_rng = np.random.default_rng(kwargs.get("seed"))
        self._rollout_stats: dict[str, float] = {}
        super().__init__(*args, **kwargs)

    # ---------- служебное ----------

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.target_kl is not None:
            raise ValueError("RNDPPO не поддерживает target_kl")
        self.dual_buffer = DualRolloutBuffer(
            self.n_steps, self.n_envs, self.observation_space.shape, self.device
        )
        self._rff_state = np.zeros(self.n_envs, dtype=np.float64)

    def _excluded_save_params(self) -> list[str]:
        # Не тянем в best_model.zip буфер и RND-модуль (они сохраняются отдельно).
        return super()._excluded_save_params() + [
            "rnd_module",
            "dual_buffer",
            "int_ret_rms",
            "_rff_state",
            "_rnd_rng",
            "_rollout_stats",
            "stats_hook",
        ]

    # ---------- сбор опыта ----------

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int) -> bool:
        assert self._last_obs is not None, "_setup_learn() не вызван"
        if not isinstance(self.action_space, spaces.Discrete):
            raise NotImplementedError("RNDPPO рассчитан на Discrete-действия (MiniGrid)")
        if self.rnd_module is None:
            raise RuntimeError("RNDPPO требует rnd_module для обучения")

        buf = self.dual_buffer
        assert buf is not None
        self.policy.set_training_mode(False)
        buf.reset()
        callback.on_rollout_start()

        n_steps = 0
        while n_steps < n_rollout_steps:
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values_ext, values_int, log_probs = self.policy.forward_two(obs_tensor)
            actions_np = actions.cpu().numpy()

            new_obs, rewards, dones, infos = env.step(actions_np)
            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            n_steps += 1

            # Сырая внутренняя награда для s_{t+1} (посчитана wrapper'ом внутри среды).
            r_int_raw = np.array([info.get("r_int", 0.0) for info in infos], dtype=np.float64)

            # Обрыв по тайм-лимиту: бутстрапим ВНЕШНЮЮ награду значением V_ext(s_terminal).
            # Внутренняя награда неэпизодическая — отдельной обработки не требует.
            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * float(terminal_value.item())

            buf.add(
                self._last_obs,
                actions_np,
                rewards,
                r_int_raw,
                self._last_episode_starts,
                values_ext,
                values_int,
                log_probs,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with th.no_grad():
            last_ext, last_int = self.policy.predict_values_two(
                obs_as_tensor(new_obs, self.device)
            )
        self._compute_targets(
            last_ext.cpu().numpy().reshape(-1),
            last_int.cpu().numpy().reshape(-1),
            np.asarray(dones, dtype=np.float64),
        )

        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def _compute_targets(
        self, last_ext: np.ndarray, last_int: np.ndarray, last_dones: np.ndarray
    ) -> None:
        """Нормировка r_int, два GAE и смешивание преимуществ."""
        buf = self.dual_buffer
        assert buf is not None and self._rff_state is not None

        returns_filter, self._rff_state = discounted_forward_returns(
            buf.rewards_int_raw, self.gamma_int, self._rff_state
        )
        self.int_ret_rms.update(returns_filter.reshape(-1))  # всегда обновляем — для диагностики
        if self.int_norm == "running":
            int_scale = float(np.sqrt(self.int_ret_rms.var + 1e-8))
        else:
            int_scale = float(returns_filter.std()) + 1e-8
        buf.rewards_int = buf.rewards_int_raw / int_scale

        adv_ext, buf.returns_ext = compute_gae(
            buf.rewards_ext,
            buf.values_ext,
            last_ext,
            buf.episode_starts,
            last_dones,
            self.gamma,
            self.gae_lambda,
            episodic=True,
        )
        adv_int, buf.returns_int = compute_gae(
            buf.rewards_int,
            buf.values_int,
            last_int,
            buf.episode_starts,
            last_dones,
            self.gamma_int,
            self.gae_lambda,
            episodic=False,
        )
        buf.advantages = self.ext_coef * adv_ext + self.int_coef * adv_int

        self._rollout_stats = {
            "rnd/int_reward_raw_mean": float(buf.rewards_int_raw.mean()),
            "rnd/int_reward_norm_mean": float(buf.rewards_int.mean()),
            "rnd/int_return_std": int_scale,
            "rnd/adv_ext_std": float(adv_ext.std()),
            "rnd/adv_int_std": float(adv_int.std()),
        }

    # ---------- обучение ----------

    def train(self) -> None:
        buf = self.dual_buffer
        assert buf is not None
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        normalize_adv = getattr(self, "normalize_advantage", True)

        pg_losses, v_ext_losses, v_int_losses, entropy_losses, clip_fracs = [], [], [], [], []

        for _ in range(self.n_epochs):
            for batch in buf.get(self.batch_size, self._rnd_rng):
                actions = batch.actions.long().flatten()
                v_ext, v_int, log_prob, entropy = self.policy.evaluate_actions_two(
                    batch.obs, actions
                )
                v_ext, v_int = v_ext.flatten(), v_int.flatten()

                adv = batch.advantages
                if normalize_adv and len(adv) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                ratio = th.exp(log_prob - batch.old_log_prob)
                pg_loss = -th.min(
                    adv * ratio, adv * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                ).mean()

                v_ext_loss = F.mse_loss(batch.returns_ext, v_ext)
                v_int_loss = F.mse_loss(batch.returns_int, v_int)

                entropy_loss = -th.mean(-log_prob) if entropy is None else -th.mean(entropy)

                loss = (
                    pg_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * (v_ext_loss + v_int_loss)
                )

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

                pg_losses.append(pg_loss.item())
                v_ext_losses.append(v_ext_loss.item())
                v_int_losses.append(v_int_loss.item())
                entropy_losses.append(entropy_loss.item())
                clip_fracs.append(th.mean((th.abs(ratio - 1) > clip_range).float()).item())

        rnd_loss = self._train_rnd_predictor()

        self._n_updates += self.n_epochs
        self.logger.record("train/policy_gradient_loss", float(np.mean(pg_losses)))
        self.logger.record("train/value_loss_ext", float(np.mean(v_ext_losses)))
        self.logger.record("train/value_loss_int", float(np.mean(v_int_losses)))
        self.logger.record("train/entropy_loss", float(np.mean(entropy_losses)))
        self.logger.record("train/clip_fraction", float(np.mean(clip_fracs)))
        self.logger.record("rnd/loss", rnd_loss)
        for key, value in self._rollout_stats.items():
            self.logger.record(key, value)

        if self.stats_hook is not None:
            self.stats_hook(
                self.num_timesteps,
                {
                    **self._rollout_stats,
                    "rnd/loss": rnd_loss,
                    "train/value_loss_ext": float(np.mean(v_ext_losses)),
                    "train/value_loss_int": float(np.mean(v_int_losses)),
                    "train/entropy": -float(np.mean(entropy_losses)),
                },
            )

    def _train_rnd_predictor(self) -> float:
        """Обучение предиктора на наблюдениях только что собранного роллаута."""
        assert self.dual_buffer is not None and self.rnd_module is not None
        obs = self.dual_buffer.flat_obs()  # (T*N, C, H, W) — раскладка VecTransposeImage
        total = len(obs)
        losses: list[float] = []
        for _ in range(self.rnd_epochs):
            idx = self._rnd_rng.permutation(total)
            if self.rnd_update_proportion < 1.0:
                idx = idx[: max(1, int(total * self.rnd_update_proportion))]
            for start in range(0, len(idx), self.rnd_batch_size):
                batch_idx = idx[start : start + self.rnd_batch_size]
                losses.append(self.rnd_module.train_on_batch(obs[batch_idx]))
        return float(np.mean(losses)) if losses else 0.0
