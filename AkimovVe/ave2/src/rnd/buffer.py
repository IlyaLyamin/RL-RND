"""Буфер роллаута с двумя потоками наград (внешний и внутренний)."""

from dataclasses import dataclass

import numpy as np
import torch as th


@dataclass
class DualBatch:
    obs: th.Tensor
    actions: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor  # уже смешанные: c_E * A_E + c_I * A_I
    returns_ext: th.Tensor
    returns_int: th.Tensor


class DualRolloutBuffer:
    """Хранит один роллаут формы ``(T, N, ...)``.

    Преимущества/возвраты заполняются снаружи (``RNDPPO``), после того как
    известны нормировка внутренней награды и V(s_T) обеих голов.
    """

    def __init__(
        self, buffer_size: int, n_envs: int, obs_shape: tuple[int, ...], device: th.device
    ) -> None:
        self.size = buffer_size
        self.n_envs = n_envs
        self.obs_shape = tuple(obs_shape)
        self.device = device
        self.reset()

    def reset(self) -> None:
        t, n = self.size, self.n_envs
        self.obs = np.zeros((t, n, *self.obs_shape), dtype=np.float32)
        self.actions = np.zeros((t, n), dtype=np.int64)
        self.log_probs = np.zeros((t, n), dtype=np.float32)
        self.rewards_ext = np.zeros((t, n), dtype=np.float64)
        self.rewards_int_raw = np.zeros((t, n), dtype=np.float64)
        self.rewards_int = np.zeros((t, n), dtype=np.float64)
        self.values_ext = np.zeros((t, n), dtype=np.float64)
        self.values_int = np.zeros((t, n), dtype=np.float64)
        self.episode_starts = np.zeros((t, n), dtype=np.float64)
        self.advantages = np.zeros((t, n), dtype=np.float64)
        self.returns_ext = np.zeros((t, n), dtype=np.float64)
        self.returns_int = np.zeros((t, n), dtype=np.float64)
        self.pos = 0

    @property
    def full(self) -> bool:
        return self.pos >= self.size

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        reward_ext: np.ndarray,
        reward_int_raw: np.ndarray,
        episode_start: np.ndarray,
        value_ext: th.Tensor,
        value_int: th.Tensor,
        log_prob: th.Tensor,
    ) -> None:
        if self.full:
            raise RuntimeError("Буфер переполнен: вызовите reset() перед новым роллаутом")
        i = self.pos
        self.obs[i] = np.asarray(obs, dtype=np.float32).reshape(self.n_envs, *self.obs_shape)
        self.actions[i] = np.asarray(actions).reshape(self.n_envs)
        self.rewards_ext[i] = reward_ext
        self.rewards_int_raw[i] = reward_int_raw
        self.episode_starts[i] = episode_start
        self.values_ext[i] = value_ext.detach().cpu().numpy().reshape(self.n_envs)
        self.values_int[i] = value_int.detach().cpu().numpy().reshape(self.n_envs)
        self.log_probs[i] = log_prob.detach().cpu().numpy().reshape(self.n_envs)
        self.pos += 1

    def flat_obs(self) -> np.ndarray:
        """Все наблюдения роллаута: ``(T*N, *obs_shape)``."""
        return self.obs.reshape(self.size * self.n_envs, *self.obs_shape)

    def get(self, batch_size: int, rng: np.random.Generator):
        """Итератор по перемешанным минибатчам (как ``RolloutBuffer.get`` в SB3)."""
        total = self.size * self.n_envs
        flat_obs = self.flat_obs()
        flat = {
            "actions": self.actions.reshape(total),
            "log_probs": self.log_probs.reshape(total),
            "advantages": self.advantages.reshape(total).astype(np.float32),
            "returns_ext": self.returns_ext.reshape(total).astype(np.float32),
            "returns_int": self.returns_int.reshape(total).astype(np.float32),
        }
        indices = rng.permutation(total)

        def to_t(a: np.ndarray) -> th.Tensor:
            return th.as_tensor(a, device=self.device)

        for start in range(0, total, batch_size):
            idx = indices[start : start + batch_size]
            yield DualBatch(
                obs=to_t(flat_obs[idx]),
                actions=to_t(flat["actions"][idx]),
                old_log_prob=to_t(flat["log_probs"][idx]),
                advantages=to_t(flat["advantages"][idx]),
                returns_ext=to_t(flat["returns_ext"][idx]),
                returns_int=to_t(flat["returns_int"][idx]),
            )
