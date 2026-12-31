"""Обучение PPO + RND на одной карте MiniGrid

Один цикл обучения:
1. Сбор rollout: N_STEPS шагов в каждой из N_ENVS копий среды
2. Внутренние награды RND для всех next_obs rollout одним проходом
3. Обновление статистик нормализации наблюдений по obs rollout
4. Нормализация r_int делением на std дисконтированного intrinsic return
5. GAE отдельно для внутренней (неэпизодической) и внешней (эпизодической) награды
6. N_EPOCHS эпох по N_MINIBATCHES минибатчам: общий шаг Adam для PPO и predictor

Перед обучением статистики нормализации наблюдений набираются
по шагам случайного агента

Алгоритм выбирается в changable_params["algorithm"]: "PPO_RND" - PPO + RND,
"PPO_RND_ACTION" - PPO + RND по паре (s, a): сети из upgrade_rnd/upgrade_rnd_networks.py
получают текущее наблюдение s и действие a вместо следующего наблюдения s',
"PPO_RND_COUNT" - PPO + RND с эпизодическим счётчиком из upgrade_rnd/episodic_count.py:
r_int делится на sqrt(числа посещений клетки в эпизоде), а после нормализации умножается на COUNT_INT_SCALE,
любое другое значение (в collect_rnd - "PPO") - тот же PPO на той же сети, но RND выключен полностью:
нет target и predictor, нет r_int, шагов случайного агента и лосса V_int, A = A_ext

Карты задаются в changable_params["map_seeds"]: "fixed" - все эпизоды на карте с зерном seed,
"random" - каждый эпизод новая карта, зёрна карт идут из генератора с зерном seed

Ранняя остановка (fixed_params): нет роста лучшей награды за no_improve_episodes эпизодов
или награда больше high_reward_bound в n_high_reward эпизодах подряд; 0 выключает условие

Для дообучения в train передаётся weights_path: из best_model.pt берутся веса actor_critic,
RND (target, predictor, нормализация) начинается заново
"""

import logging
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from actor_critic import ActorCritic
from environment import Environment, _require_map_name, _require_seed
from memory import Memory
from rnd_networks import PredictorNetwork, TargetNetwork

# Сети RND по паре (s, a) лежат в соседней папке upgrade_rnd
sys.path.append(str(Path(__file__).resolve().parents[1] / "upgrade_rnd"))
from upgrade_rnd_networks import ActionPredictorNetwork, ActionTargetNetwork
from episodic_count import EpisodicCounter

# Константы Значения из таблиц 2-5 статьи и кода авторов
N_ENVS = 4
# Длина rollout в каждой копии среды
N_STEPS = 128
# Число эпох оптимизации на одном rollout
N_EPOCHS = 4
# Число минибатчей Градиент вычисляетсяпо минибатчу
N_MINIBATCHES = 4
# Скорость обучения Adam
LEARNING_RATE = 1e-4
# Коэффициент энтропийного бонуса
ENT_COEF = 0.001
# Порог клиппинга отношения вероятностей PPO
CLIP_RANGE = 0.1
# Коэффициент value loss В лоссе он умножается на 0.5
VF_COEF = 1.0
# Ограничение нормы градиента 0, то есть клиппинга нет
MAX_GRAD_NORM = 0.0
# Дисконт для внутренней награды
GAMMA_INT = 0.99
# Дисконт для внешней награды
GAMMA_EXT = 0.999
# Параметр лямбда в GAE
GAE_LAMBDA = 0.95
# Веса преимуществ: A = INT_COEF * A_int + EXT_COEF * A_ext
INT_COEF = 1.0
EXT_COEF = 2.0
# Доля опыта, на которой учится predictor
PREDICTOR_PROPORTION = 0.25
# Множитель нормированной r_int у PPO_RND_COUNT, чтобы бонус был заметен на фоне внешней награды
COUNT_INT_SCALE = 10.0
# Число шагов случайного агента в каждой копии для начальной нормализации наблюдений
RANDOM_AGENT_STEPS = 128 * 50
# Через сколько шагов случайного агента обновлять статистики
RANDOM_AGENT_UPDATE_EVERY = 128
# Границы клиппинга нормализованных наблюдений для target и predictor
OBS_CLIP = 5.0
# Малая добавка к дисперсии
OBS_EPS = 1e-8
# Начальный счётчик в RunningMeanStd
RMS_EPS = 1e-4
# Каждое N-е обновление пишется в консоль
LOG_EVERY_UPDATES = 10
# Каждый N-й завершённый эпизод пишется в консоль
LOG_EVERY_EPISODES = 100

# Папка запуска лежит внутри папки ver<номер>
RUN_VER_NAME = re.compile(r"^ver(\d+)$")

logger = logging.getLogger("train_rnd")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
logger.propagate = False


# Проверки аргументов train
def _require_run_dir(run_dir: object) -> str:
    """Проверяет папку запуска: она лежит внутри папки ver<номер>, например .../ver<номер>/<алгоритм>"""
    if type(run_dir) is not str or run_dir == "":
        raise TypeError("run_dir должен быть непустой строкой")
    if not any(RUN_VER_NAME.fullmatch(parent.name) for parent in Path(run_dir).parents):
        raise ValueError("папка запуска должна лежать внутри папки ver<номер>")
    return run_dir


def recent_goals(goal_hits: list[bool], success_window: int) -> tuple[int, int]:
    """Сколько эпизодов из последних success_window закончились целью, и сколько их было"""
    tail = goal_hits[-success_window:]
    return sum(tail), len(tail)


def high_reward_streak(rewards: list[float], bound: float, n_episodes: int) -> bool:
    """Все ли последние n_episodes эпизодов закончились с наградой больше bound; n_episodes = 0 - нет"""
    return 0 < n_episodes <= len(rewards) and all(reward > bound for reward in rewards[-n_episodes:])


# Нормализация
class RunningMeanStd:
    """Скользящие среднее и дисперсия для входа predict и target сети"""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.mean = torch.zeros(shape)
        self.var = torch.ones(shape)
        self.count = RMS_EPS

    def update(self, x: torch.Tensor) -> None:
        """Добавляет батч x, первая ось - номер примера"""
        x = x.float()
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]

        # Параллельный алгоритм объединения двух выборок
        delta = batch_mean - self.mean
        total = self.count + batch_count
        m2 = self.var * self.count + batch_var * batch_count + delta ** 2 * self.count * batch_count / total
        self.mean = self.mean + delta * batch_count / total
        self.var = m2 / total
        self.count = total


class RewardForwardFilter:
    """Дисконтированная сумма r_int по времени для каждой копии среды"""

    def __init__(self, gamma: float) -> None:
        self.gamma = gamma
        self.rewems: torch.Tensor | None = None

    def update(self, rewards: torch.Tensor) -> torch.Tensor:
        """Добавляет награды одного шага (n_envs,) и возвращает текущий дисконтированный return"""
        if self.rewems is None:
            self.rewems = rewards.clone()
        else:
            self.rewems = self.rewems * self.gamma + rewards
        return self.rewems


def normalize_obs(obs: torch.Tensor, obs_rms: RunningMeanStd) -> torch.Tensor:
    """Нормализация наблюдений для target и predictor с клипингом"""
    x = (obs.float() - obs_rms.mean) / torch.sqrt(obs_rms.var + OBS_EPS)
    return x.clamp(-OBS_CLIP, OBS_CLIP)


def init_obs_rms(env: Environment, obs_rms: RunningMeanStd) -> None:
    """Начальные выборочное среднее и выборочная дисперсия наблюдений по шагам случайного агента"""
    collected = [env.reset()]
    for _ in range(RANDOM_AGENT_STEPS):
        obs, _, _, _ = env.step(env.sample_actions())
        collected.append(obs)
        if len(collected) % RANDOM_AGENT_UPDATE_EVERY == 0:
            batch = torch.as_tensor(np.concatenate(collected))
            obs_rms.update(batch)
            collected.clear()


def normalize_intrinsic_rewards(
    rewards_int: torch.Tensor, reward_filter: RewardForwardFilter, reward_rms: RunningMeanStd
) -> torch.Tensor:
    """Делит r_int на std дисконтированного intrinsic return Среднее не вычитается, клиппинга нет

    :param rewards_int: сырые внутренние награды (n_steps, n_envs)
    """
    discounted = torch.stack([reward_filter.update(step_rewards) for step_rewards in rewards_int])
    reward_rms.update(discounted.reshape(-1))
    return rewards_int / torch.sqrt(reward_rms.var)


# RND
def rnd_errors(
    target: TargetNetwork | ActionTargetNetwork,
    predictor: PredictorNetwork | ActionPredictorNetwork,
    obs: torch.Tensor,
    obs_rms: RunningMeanStd,
    actions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ошибка predictor для каждого наблюдения: среднее по признакам MSE target predict

    :param obs: наблюдения формы (B, H, W, C): s' у RND статьи, s у RND по действию
    :param actions: None у RND статьи; действия a, сделанные в s, формы (B,) у RND по действию
    :return: ошибки формы (B,)
    """
    x = normalize_obs(obs, obs_rms)
    if actions is None:
        with torch.no_grad():
            target_features = target(x)
        predicted_features = predictor(x)
    else:
        with torch.no_grad():
            target_features = target(x, actions)
        predicted_features = predictor(x, actions)
    return ((predicted_features - target_features) ** 2).mean(dim=-1)


def compute_intrinsic_rewards(
    target: TargetNetwork | ActionTargetNetwork,
    predictor: PredictorNetwork | ActionPredictorNetwork,
    memory: Memory,
    obs_rms: RunningMeanStd,
    use_action: bool,
) -> torch.Tensor:
    """Сырые r_int сразу для всего rollout: по next_obs, а при use_action по парам (obs, action)

    :return: награды формы (n_steps, n_envs)
    """
    if use_action:
        obs = memory.obs.reshape(-1, *memory.obs_shape)
        actions = memory.actions.reshape(-1)
    else:
        obs = memory.next_obs.reshape(-1, *memory.obs_shape)
        actions = None
    with torch.no_grad():
        errors = rnd_errors(target, predictor, obs, obs_rms, actions)
    return errors.reshape(memory.n_steps, memory.n_envs)


# Сбор опыта
def collect_rollout(
    env: Environment,
    net: ActorCritic,
    memory: Memory,
    obs: np.ndarray,
    timestep: int,
    counter: EpisodicCounter | None = None,
) -> tuple[np.ndarray, list[tuple[float, int, int, tuple[int, list[int]]]]]:
    """Играет текущей политикой N_STEPS шагов во всех копиях и заполняет memory

    :param obs: наблюдения, с которых начинается rollout
    :param timestep: сколько шагов среды сделано до этого rollout суммарно по всем копиям
    :param counter: эпизодический счётчик у PPO_RND_COUNT, иначе None
    :return: наблюдения после последнего шага и список (награда, длина, timestep конца,
        (зерно карты, действия)) законченных эпизодов
    """
    memory.clear()
    finished: list[tuple[float, int, int, tuple[int, list[int]]]] = []
    with torch.no_grad():
        while not memory.is_full():
            # Клетки агентов в состоянии obs - для heatmap
            memory.add_positions(env.agent_positions())
            obs_tensor = torch.as_tensor(obs)
            action, log_prob, value_int, value_ext = net.act(obs_tensor)
            next_obs, reward_ext, done, episodes = env.step(action.cpu().numpy())
            if counter is not None:
                # Клетки агентов после шага - для эпизодического счётчика
                counter.visit(env.agent_positions(), done)
            memory.add(obs, action, log_prob, value_int, value_ext, reward_ext, done, next_obs)
            # После этого шага всего сделано timestep + memory.step * n_envs шагов среды
            step_end = timestep + memory.step * memory.n_envs
            finished.extend(
                (reward, steps, step_end, replay)
                for (reward, steps), replay in zip(episodes, env.finished_replays)
            )
            obs = next_obs

        # V после последнего шага нужны для бутстрапа в GAE
        _, last_value_int, last_value_ext = net(torch.as_tensor(obs))
        memory.set_last_values(last_value_int, last_value_ext)
    return obs, finished


# GAE
def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    last_value: torch.Tensor,
    dones: torch.Tensor | None,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE от конца rollout к началу

    :param rewards: награды (n_steps, n_envs)
    :param values: V(s_t), собранные при rollout (n_steps, n_envs)
    :param last_value: V после последнего шага (n_envs,), бутстрап
    :param dones: флаги конца эпизода (n_steps, n_envs); None - поток неэпизодический
    :param gamma: дисконт
    :return: преимущества и returns = преимущества + V, формы (n_steps, n_envs)
    """
    n_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(last_value)
    for t in reversed(range(n_steps)):
        next_value = values[t + 1] if t + 1 < n_steps else last_value
        # Если эпизод закончился на шаге t, будущее нового эпизода не учитывается
        not_done = torch.ones_like(last_value) if dones is None else 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        last_gae = delta + gamma * GAE_LAMBDA * not_done * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


# Лоссы
def policy_loss(log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Clipped surrogate loss PPO"""
    ratio = torch.exp(log_probs - old_log_probs)
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - CLIP_RANGE, 1.0 + CLIP_RANGE)
    return torch.max(unclipped, clipped).mean()


def value_loss(
    value_ext: torch.Tensor,
    returns_ext: torch.Tensor,
    value_int: torch.Tensor | None = None,
    returns_int: torch.Tensor | None = None,
) -> torch.Tensor:
    """Сумма MSE value-голов, каждая с множителем 0.5 * VF_COEF; без RND только V_ext"""
    loss = 0.5 * VF_COEF * ((value_ext - returns_ext) ** 2).mean()
    if value_int is not None:
        loss = loss + 0.5 * VF_COEF * ((value_int - returns_int) ** 2).mean()
    return loss


def predictor_loss(errors: torch.Tensor) -> torch.Tensor:
    """Ошибка predictor на случайной доле PREDICTOR_PROPORTION минибатча"""
    mask = (torch.rand_like(errors) < PREDICTOR_PROPORTION).float()
    return (mask * errors).sum() / mask.sum().clamp(min=1.0)


# Обновление
def flatten(x: torch.Tensor) -> torch.Tensor:
    """(n_steps, n_envs, ...) -> (n_steps * n_envs, ...)"""
    return x.reshape(-1, *x.shape[2:])


def flatten_by_env(x: torch.Tensor) -> torch.Tensor:
    """(n_steps, n_envs, ...) -> (n_envs * n_steps, ...): сначала все шаги копии 0, потом копии 1 и т.д"""
    return x.transpose(0, 1).reshape(-1, *x.shape[2:])


def update(
    net: ActorCritic,
    target: TargetNetwork | ActionTargetNetwork | None,
    predictor: PredictorNetwork | ActionPredictorNetwork | None,
    optimizer: torch.optim.Optimizer,
    memory: Memory,
    advantages: torch.Tensor,
    returns_int: torch.Tensor | None,
    returns_ext: torch.Tensor,
    obs_rms: RunningMeanStd | None,
    use_action: bool,
) -> dict[str, float]:
    """N_EPOCHS эпох по N_MINIBATCHES минибатчам с общим шагом Adam для PPO и predictor

    Если predictor None (алгоритм PPO), predictor не учится и V_int не входит в лосс
    При use_action predictor учится на парах (obs, action), иначе на next_obs

    Опыт разворачивается по копиям среды, и минибатч - подряд идущий кусок без перемешивания
    При нескольких копиях это копии среды целиком со всеми шагами rollout,
    а при одной копии - подряд идущие шаги rollout

    :return: лоссы последнего минибатча, для логов
    """
    obs_all = flatten_by_env(memory.obs)
    next_obs_all = flatten_by_env(memory.next_obs)
    actions_all = flatten_by_env(memory.actions)
    log_probs_all = flatten_by_env(memory.log_probs)
    advantages_all = flatten_by_env(advantages)
    returns_ext_all = flatten_by_env(returns_ext)
    use_rnd = predictor is not None
    if use_rnd:
        returns_int_all = flatten_by_env(returns_int)

    n_samples = memory.n_steps * memory.n_envs
    batch_size = n_samples // N_MINIBATCHES
    params = list(net.parameters()) + (list(predictor.parameters()) if use_rnd else [])
    for _ in range(N_EPOCHS):
        for start in range(0, n_samples, batch_size):
            batch = slice(start, start + batch_size)

            log_probs, entropy, value_int, value_ext = net.evaluate(obs_all[batch], actions_all[batch])
            pg_loss = policy_loss(log_probs, log_probs_all[batch], advantages_all[batch])
            ent_loss = -ENT_COEF * entropy.mean()
            if use_rnd:
                vf_loss = value_loss(value_ext, returns_ext_all[batch], value_int, returns_int_all[batch])
                if use_action:
                    errors = rnd_errors(target, predictor, obs_all[batch], obs_rms, actions_all[batch])
                else:
                    errors = rnd_errors(target, predictor, next_obs_all[batch], obs_rms)
                aux_loss = predictor_loss(errors)
            else:
                vf_loss = value_loss(value_ext, returns_ext_all[batch])
                aux_loss = torch.zeros(())
            loss = pg_loss + ent_loss + vf_loss + aux_loss

            optimizer.zero_grad()
            loss.backward()
            if MAX_GRAD_NORM > 0:
                nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            optimizer.step()

    return {
        "loss": loss.item(),
        "entropy": entropy.mean().item(),
        "aux_loss": aux_loss.item(),
    }


# Основной цикл
def set_seed(seed: int) -> None:
    """Фиксирует генераторы случайных чисел numpy и PyTorch"""
    np.random.seed(seed)
    torch.manual_seed(seed)


class EpisodeStats:
    """Логи эпизодов, лучшая модель и ранняя остановка"""

    def __init__(self, map_dir: Path, fixed: dict[str, int | float]) -> None:
        self._map_dir = map_dir
        self._no_improve_episodes = int(fixed["no_improve_episodes"])
        self._reward_delta = float(fixed["reward_delta"])
        self._success_window = int(fixed["success_window"])
        self._high_reward_bound = float(fixed["high_reward_bound"])
        self._n_high_reward = int(fixed["n_high_reward"])
        self._reward_file = (map_dir / "reward.txt").open("w", encoding="utf-8")
        self._steps_file = (map_dir / "steps_per_ep.txt").open("w", encoding="utf-8")
        # Награда по шагу среды, на котором закончился эпизод: строка "<timestep> <награда>"
        self._reward_timesteps_file = (map_dir / "reward_timesteps.txt").open("w", encoding="utf-8")
        self._best_reward = -float("inf")
        self._episodes_without_improvement = 0
        self._episode = 0
        self._goal_hits: list[bool] = []
        self._rewards: list[float] = []

    def add(
        self,
        reward: float,
        steps: int,
        timestep: int,
        net: ActorCritic,
        predictor: PredictorNetwork | ActionPredictorNetwork | None,
    ) -> bool:
        """Записывает законченный эпизод

        :param timestep: шаг среды (суммарно по всем копиям), на котором закончился эпизод
        :param predictor: None у алгоритма PPO, тогда в best_model.pt только actor_critic
        :return: False, если пора остановить обучение
        """
        self._episode += 1
        self._reward_file.write(f"{self._episode} {reward:.6f}\n")
        self._steps_file.write(f"{self._episode} {steps}\n")
        self._reward_timesteps_file.write(f"{timestep} {reward:.6f}\n")
        self._reward_file.flush()
        self._steps_file.flush()
        self._reward_timesteps_file.flush()

        self._goal_hits.append(reward > 0)
        self._rewards.append(reward)
        if self._episode % LOG_EVERY_EPISODES == 0:
            logger.info("Эпизод %s завершён, reward %.6f", self._episode, reward)

        if reward > self._best_reward + self._reward_delta:
            self._best_reward = reward
            models = {"actor_critic": net.state_dict()}
            if predictor is not None:
                models["predictor"] = predictor.state_dict()
            torch.save(models, self._map_dir / "best_model.pt")
            self._episodes_without_improvement = 0
        else:
            self._episodes_without_improvement += 1

        if high_reward_streak(self._rewards, self._high_reward_bound, self._n_high_reward):
            logger.info(
                "Остановка: награда больше %s в %s эпизодах подряд",
                self._high_reward_bound,
                self._n_high_reward,
            )
            return False
        if self._episodes_without_improvement < self._no_improve_episodes or self._no_improve_episodes == 0:
            return True
        logger.info(
            "Остановка: награда не выросла больше чем на %s за %s эпизодов. Лучшая награда %.6f",
            self._reward_delta,
            self._no_improve_episodes,
            self._best_reward,
        )
        return False

    def close(self) -> None:
        if not self._reward_file.closed:
            self._reward_file.close()
        if not self._steps_file.closed:
            self._steps_file.close()
        if not self._reward_timesteps_file.closed:
            self._reward_timesteps_file.close()

    def goal_count(self) -> tuple[int, int]:
        return recent_goals(self._goal_hits, self._success_window)


class HeatmapWriter:
    """Сохраняет heatmap каждого отрезка обучения в heatmaps.npz

    В файле: heatmaps (n, высота, ширина) - доля шагов отрезка в каждой клетке,
    segments (n, 2) - шаги начала и конца отрезка, walls (высота, ширина) - стены карты
    """

    def __init__(self, path: Path, walls: np.ndarray) -> None:
        self._path = path
        self._walls = walls
        self._heatmaps: list[np.ndarray] = []
        self._segments: list[tuple[int, int]] = []

    def write(self, memory: Memory, start: int, end: int) -> None:
        """Сохраняет heatmap из memory за шаги start..end и обнуляет её"""
        counts = memory.heatmap.numpy()
        if counts.sum() == 0:
            return
        self._heatmaps.append(counts / counts.sum())
        self._segments.append((start, end))
        memory.reset_heatmap()
        np.savez(self._path, heatmaps=np.stack(self._heatmaps), segments=np.array(self._segments), walls=self._walls)


class IntrinsicRewardWriter:
    """Пишет среднюю за rollout r_int: сырую в intrinsic_raw.txt, нормированную в intrinsic_norm.txt

    Строки вида "<timestep> <r_int>"
    """

    def __init__(self, map_dir: Path) -> None:
        self._raw_file = (map_dir / "intrinsic_raw.txt").open("w", encoding="utf-8")
        self._norm_file = (map_dir / "intrinsic_norm.txt").open("w", encoding="utf-8")

    def write(self, timestep: int, raw: torch.Tensor, normalized: torch.Tensor) -> None:
        self._raw_file.write(f"{timestep} {raw.mean().item():.6f}\n")
        self._norm_file.write(f"{timestep} {normalized.mean().item():.6f}\n")
        self._raw_file.flush()
        self._norm_file.flush()

    def close(self) -> None:
        if not self._raw_file.closed:
            self._raw_file.close()
        if not self._norm_file.closed:
            self._norm_file.close()


def train(
    map_name: str,
    run_dir: str,
    fixed_params: dict[str, int | float],
    changable_params: dict[str, str],
    seed: int,
    weights_path: str | None = None,
    on_episode: Callable[[ActorCritic, float, tuple[int, list[int]]], None] | None = None,
) -> tuple[float, int, int]:
    """Обучает PPO или PPO + RND на одной карте и пишет логи в ``run_dir/map_name``

    :param map_name: полный id карты, например ``MiniGrid-Empty-8x8-v0``
    :param run_dir: папка запуска внутри папки ver<номер>, например ``.../ver<номер>/<алгоритм>``
    :param fixed_params: лимиты обучения, окно успеха, ``reward_delta``, ``n_heatmaps`` -
        сколько heatmap снять за обучение, ``high_reward_bound`` и ``n_high_reward`` -
        остановка, когда награда больше порога в n эпизодах подряд (0 - не останавливать)
    :param changable_params: ``algorithm`` - ``PPO``, ``PPO_RND``, ``PPO_RND_ACTION`` или ``PPO_RND_COUNT``;
        ``map_seeds`` - ``fixed``
        (одна карта с зерном seed) или ``random`` (новая карта каждый эпизод); обучение всегда на CPU
    :param seed: общий сид для всех карт
    :param weights_path: путь до best_model.pt для дообучения; None - обучение с нуля
    :param on_episode: вызывается после каждого законченного эпизода с текущей сетью, наградой эпизода
        и (зерно карты, действия) эпизода, по которым его можно переиграть
    :return: время до остановки в секундах и число целей среди последних эпизодов окна
    """
    map_name = _require_map_name(map_name)
    run_dir = _require_run_dir(run_dir)
    fixed = fixed_params
    # PPO_RND_ACTION - тот же PPO + RND, но сети RND получают пару (s, a)
    use_action = changable_params["algorithm"] == "PPO_RND_ACTION"
    # PPO_RND_COUNT - тот же PPO + RND, но r_int уменьшается при повторных посещениях клетки в эпизоде
    use_count = changable_params["algorithm"] == "PPO_RND_COUNT"
    use_rnd = changable_params["algorithm"] == "PPO_RND" or use_action or use_count
    random_maps = changable_params["map_seeds"] == "random"
    seed = _require_seed(seed)
    set_seed(seed)

    map_dir = Path(run_dir) / map_name
    map_dir.mkdir(parents=True, exist_ok=True)
    stats = EpisodeStats(map_dir, fixed)
    intrinsic_writer = IntrinsicRewardWriter(map_dir) if use_rnd else None
    env: Environment | None = None
    try:
        env = Environment(map_name, N_ENVS, fixed["max_episode_steps"], seed, random_maps)
        net = ActorCritic(env.obs_shape, env.n_actions)
        if weights_path is not None:
            # Дообучение: берутся только веса actor_critic, RND начинается заново
            net.load_state_dict(torch.load(weights_path)["actor_critic"])
        target: TargetNetwork | ActionTargetNetwork | None = None
        predictor: PredictorNetwork | ActionPredictorNetwork | None = None
        obs_rms: RunningMeanStd | None = None
        parameters = list(net.parameters())
        if use_action:
            target = ActionTargetNetwork(env.obs_shape, env.n_actions)
            predictor = ActionPredictorNetwork(env.obs_shape, env.n_actions)
        elif use_rnd:
            target = TargetNetwork(env.obs_shape)
            predictor = PredictorNetwork(env.obs_shape)
        if use_rnd:
            parameters += list(predictor.parameters())
            obs_rms = RunningMeanStd(env.obs_shape)
            reward_rms = RunningMeanStd(())
            reward_filter = RewardForwardFilter(GAMMA_INT)
        # Один оптимизатор на policy/value и predictor Target не обучается
        optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
        memory = Memory(N_STEPS, N_ENVS, env.obs_shape, env.grid_shape)
        counter = EpisodicCounter(N_ENVS) if use_count else None

        started = time.perf_counter()

        if use_rnd:
            logger.info("Начальная нормализация наблюдений: %s шагов случайного агента", RANDOM_AGENT_STEPS)
            init_obs_rms(env, obs_rms)

        obs = env.reset()
        n_updates = fixed["total_timesteps"] // (N_STEPS * N_ENVS)
        # Шаги среды считаются только по rollout политики, без шагов случайного агента
        timesteps = 0
        # heatmap копится по отрезкам: отрезок k кончается на обновлении n_updates * k // n_heatmaps
        n_heatmaps = fixed["n_heatmaps"]
        heatmap_ends = {n_updates * k // n_heatmaps for k in range(1, n_heatmaps + 1)}
        heatmap_writer = HeatmapWriter(map_dir / "heatmaps.npz", env.wall_mask())
        segment_start = 0
        memory.reset_heatmap()
        for update_index in range(1, n_updates + 1):
            # 1. Сбор опыта текущей политикой
            obs, episodes = collect_rollout(env, net, memory, obs, timesteps, counter)
            timesteps += N_STEPS * N_ENVS
            if update_index in heatmap_ends:
                heatmap_writer.write(memory, segment_start, timesteps)
                segment_start = timesteps

            # Логи эпизодов и ранняя остановка
            stop = False
            for reward, steps, step_end, replay in episodes:
                if on_episode is not None:
                    on_episode(net, reward, replay)
                if not stats.add(reward, steps, step_end, net, predictor):
                    stop = True
                    break
            if stop:
                # Недособранный отрезок тоже сохраняется
                heatmap_writer.write(memory, segment_start, timesteps)
                break

            if use_rnd:
                # 2. Внутренние награды по старым статистикам нормализации
                rewards_int = compute_intrinsic_rewards(target, predictor, memory, obs_rms, use_action)

                # 3. Статистики нормализации обновляются по obs после rollout
                obs_rms.update(flatten(memory.obs))

                # 4. Нормализация r_int Внешняя награда не нормализуется
                # У PPO_RND_COUNT ошибка predictor сначала делится на sqrt(посещений клетки в эпизоде)
                bonus = rewards_int * counter.take_scales() if use_count else rewards_int
                rewards_int_norm = normalize_intrinsic_rewards(bonus, reward_filter, reward_rms)
                if use_count:
                    rewards_int_norm = COUNT_INT_SCALE * rewards_int_norm
                memory.set_rewards_int(rewards_int_norm)
                intrinsic_writer.write(timesteps, rewards_int, memory.rewards_int)

            # 5. GAE: внутренний поток неэпизодический, внешний обрывается на конце эпизода
            adv_ext, returns_ext = compute_gae(
                memory.rewards_ext, memory.values_ext, memory.last_value_ext, memory.dones, GAMMA_EXT
            )
            if use_rnd:
                adv_int, returns_int = compute_gae(
                    memory.rewards_int, memory.values_int, memory.last_value_int, None, GAMMA_INT
                )
                advantages = INT_COEF * adv_int + EXT_COEF * adv_ext
            else:
                # Обычный PPO: только внешнее преимущество, без множителя EXT_COEF
                returns_int = None
                advantages = adv_ext

            # 6. PPO-эпохи и обучение predictor
            losses = update(
                net, target, predictor, optimizer, memory,
                advantages, returns_int, returns_ext, obs_rms, use_action,
            )

            if update_index % LOG_EVERY_UPDATES == 0:
                mean_reward = np.mean([episode[0] for episode in episodes]) if episodes else float("nan")
                r_int = rewards_int.mean().item() if use_rnd else float("nan")
                logger.info(
                    "Обновление %s/%s, шагов %s, эпизодов %s, средняя награда %.3f, "
                    "r_int %.4f, loss %.4f, aux %.4f, энтропия %.3f",
                    update_index, n_updates, timesteps, len(episodes),
                    mean_reward, r_int, losses["loss"],
                    losses["aux_loss"], losses["entropy"],
                )

        elapsed = time.perf_counter() - started
        return elapsed, *stats.goal_count()
    finally:
        stats.close()
        if intrinsic_writer is not None:
            intrinsic_writer.close()
        if env is not None:
            env.close()
