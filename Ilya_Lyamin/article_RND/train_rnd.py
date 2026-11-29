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
"""

import logging

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from actor_critic import ActorCritic
from environment import Environment, _require_positive_int, _require_seed
from memory import Memory, _require_device
from rnd_networks import PredictorNetwork, TargetNetwork

# Константы Значения из таблиц 2-5 статьи и кода авторов
# Число параллельных копий среды
N_ENVS = 128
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

logger = logging.getLogger("train_rnd")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
logger.propagate = False


# Нормализация
class RunningMeanStd:
    """Скользящие среднее и дисперсия для входа predict и target сети"""

    def __init__(self, shape: tuple[int, ...], device: torch.device) -> None:
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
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


def init_obs_rms(env: Environment, obs_rms: RunningMeanStd, device: torch.device) -> None:
    """Начальные выборочное среднее и выборочная дисперсия наблюдений по шагам случайного агента"""
    collected = [env.reset()]
    for _ in range(RANDOM_AGENT_STEPS):
        obs, _, _, _ = env.step(env.sample_actions())
        collected.append(obs)
        if len(collected) % RANDOM_AGENT_UPDATE_EVERY == 0:
            batch = torch.as_tensor(np.concatenate(collected), device=device)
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
    target: TargetNetwork, predictor: PredictorNetwork, next_obs: torch.Tensor, obs_rms: RunningMeanStd
) -> torch.Tensor:
    """Ошибка predictor для каждого наблюдения: среднее по признакам MSE target predict

    :param next_obs: наблюдения s' формы (B, H, W, C)
    :return: ошибки формы (B,)
    """
    x = normalize_obs(next_obs, obs_rms)
    with torch.no_grad():
        target_features = target(x)
    predicted_features = predictor(x)
    return ((predicted_features - target_features) ** 2).mean(dim=-1)


def compute_intrinsic_rewards(
    target: TargetNetwork, predictor: PredictorNetwork, memory: Memory, obs_rms: RunningMeanStd
) -> torch.Tensor:
    """Сырые r_int сразу для всех next_obs rollout

    :return: награды формы (n_steps, n_envs)
    """
    next_obs = memory.next_obs.reshape(-1, *memory.obs_shape)
    with torch.no_grad():
        errors = rnd_errors(target, predictor, next_obs, obs_rms)
    return errors.reshape(memory.n_steps, memory.n_envs)


# Сбор опыта
def collect_rollout(
    env: Environment, net: ActorCritic, memory: Memory, obs: np.ndarray
) -> tuple[np.ndarray, list[tuple[float, int]]]:
    """Играет текущей политикой N_STEPS шагов во всех копиях и заполняет memory

    :param obs: наблюдения, с которых начинается rollout
    :return: наблюдения после последнего шага и список (награда, длина) законченных эпизодов
    """
    memory.clear()
    finished: list[tuple[float, int]] = []
    with torch.no_grad():
        while not memory.is_full():
            obs_tensor = torch.as_tensor(obs, device=memory.device)
            action, log_prob, value_int, value_ext = net.act(obs_tensor)
            next_obs, reward_ext, done, episodes = env.step(action.cpu().numpy())
            memory.add(obs, action, log_prob, value_int, value_ext, reward_ext, done, next_obs)
            finished.extend(episodes)
            obs = next_obs

        # V после последнего шага нужны для бутстрапа в GAE
        _, last_value_int, last_value_ext = net(torch.as_tensor(obs, device=memory.device))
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
    value_int: torch.Tensor, value_ext: torch.Tensor, returns_int: torch.Tensor, returns_ext: torch.Tensor
) -> torch.Tensor:
    """Сумма MSE двух value-голов, каждая с множителем 0.5 * VF_COEF"""
    loss_int = 0.5 * VF_COEF * ((value_int - returns_int) ** 2).mean()
    loss_ext = 0.5 * VF_COEF * ((value_ext - returns_ext) ** 2).mean()
    return loss_int + loss_ext


def predictor_loss(errors: torch.Tensor) -> torch.Tensor:
    """Ошибка predictor на случайной доле PREDICTOR_PROPORTION минибатча"""
    mask = (torch.rand_like(errors) < PREDICTOR_PROPORTION).float()
    return (mask * errors).sum() / mask.sum().clamp(min=1.0)


# Обновление
def flatten(x: torch.Tensor) -> torch.Tensor:
    """(n_steps, n_envs, ...) -> (n_steps * n_envs, ...)"""
    return x.reshape(-1, *x.shape[2:])


def update(
    net: ActorCritic,
    target: TargetNetwork,
    predictor: PredictorNetwork,
    optimizer: torch.optim.Optimizer,
    memory: Memory,
    advantages: torch.Tensor,
    returns_int: torch.Tensor,
    returns_ext: torch.Tensor,
    obs_rms: RunningMeanStd,
) -> dict[str, float]:
    """N_EPOCHS эпох по N_MINIBATCHES минибатчам с общим шагом Adam для PPO и predictor

    Минибатч - это несколько копий среды целиком со всеми шагами rollout,
    копии берутся по порядку, без перемешивания

    :return: лоссы последнего минибатча, для логов
    """
    envs_per_batch = memory.n_envs // N_MINIBATCHES
    params = list(net.parameters()) + list(predictor.parameters())
    for _ in range(N_EPOCHS):
        for start in range(0, memory.n_envs, envs_per_batch):
            envs = slice(start, start + envs_per_batch)
            obs = flatten(memory.obs[:, envs])
            next_obs = flatten(memory.next_obs[:, envs])

            log_probs, entropy, value_int, value_ext = net.evaluate(obs, flatten(memory.actions[:, envs]))
            pg_loss = policy_loss(log_probs, flatten(memory.log_probs[:, envs]), flatten(advantages[:, envs]))
            vf_loss = value_loss(value_int, value_ext, flatten(returns_int[:, envs]), flatten(returns_ext[:, envs]))
            ent_loss = -ENT_COEF * entropy.mean()
            aux_loss = predictor_loss(rnd_errors(target, predictor, next_obs, obs_rms))
            loss = pg_loss + ent_loss + vf_loss + aux_loss

            optimizer.zero_grad()
            loss.backward()
            if MAX_GRAD_NORM > 0:
                nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            optimizer.step()

    return {
        "loss": loss.item(),
        "pg_loss": pg_loss.item(),
        "vf_loss": vf_loss.item(),
        "entropy": entropy.mean().item(),
        "aux_loss": aux_loss.item(),
    }


# Основной цикл
def set_seed(seed: int) -> None:
    """Фиксирует генераторы случайных чисел numpy и PyTorch"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Детерминированные свёртки cuDNN, иначе на cuda результаты могут слегка отличаться
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(
    map_name: str, total_timesteps: int, max_episode_steps: int, seed: int, device: str
) -> tuple[ActorCritic, PredictorNetwork, list[tuple[float, int]]]:
    """Обучает PPO + RND на одной карте

    :param map_name: полный id карты, например ``MiniGrid-DoorKey-5x5-v0``
    :param total_timesteps: бюджет шагов среды суммарно по всем копиям
    :param max_episode_steps: лимит шагов в одном эпизоде
    :param seed:
    :param device: ``cpu`` или ``cuda``
    :return: обученные ActorCritic и predictor, список (награда, длина) всех эпизодов
    """
    total_timesteps = _require_positive_int("total_timesteps", total_timesteps)
    seed = _require_seed(seed)
    torch_device = _require_device(device)
    set_seed(seed)

    env = Environment(map_name, N_ENVS, max_episode_steps, seed)
    try:
        net = ActorCritic(env.obs_shape, env.n_actions).to(torch_device)
        target = TargetNetwork(env.obs_shape).to(torch_device)
        predictor = PredictorNetwork(env.obs_shape).to(torch_device)
        # Один оптимизатор на policy/value и predictor Target не обучается
        optimizer = torch.optim.Adam(
            list(net.parameters()) + list(predictor.parameters()), lr=LEARNING_RATE
        )
        memory = Memory(N_STEPS, N_ENVS, env.obs_shape, device)

        obs_rms = RunningMeanStd(env.obs_shape, torch_device)
        reward_rms = RunningMeanStd((), torch_device)
        reward_filter = RewardForwardFilter(GAMMA_INT)

        logger.info("Начальная нормализация наблюдений: %s шагов случайного агента", RANDOM_AGENT_STEPS)
        init_obs_rms(env, obs_rms, torch_device)

        obs = env.reset()
        all_episodes: list[tuple[float, int]] = []
        n_updates = total_timesteps // (N_STEPS * N_ENVS)
        for update_index in range(1, n_updates + 1):
            # 1. Сбор опыта текущей политикой
            obs, episodes = collect_rollout(env, net, memory, obs)
            all_episodes.extend(episodes)

            # 2. Внутренние награды по старым статистикам нормализации
            rewards_int = compute_intrinsic_rewards(target, predictor, memory, obs_rms)

            # 3. Статистики нормализации обновляются по obs после rollout
            obs_rms.update(flatten(memory.obs))

            # 4. Нормализация r_int Внешняя награда не нормализуется
            memory.set_rewards_int(normalize_intrinsic_rewards(rewards_int, reward_filter, reward_rms))

            # 5. GAE: внутренний поток неэпизодический, внешний обрывается на конце эпизода
            adv_int, returns_int = compute_gae(
                memory.rewards_int, memory.values_int, memory.last_value_int, None, GAMMA_INT
            )
            adv_ext, returns_ext = compute_gae(
                memory.rewards_ext, memory.values_ext, memory.last_value_ext, memory.dones, GAMMA_EXT
            )
            advantages = INT_COEF * adv_int + EXT_COEF * adv_ext

            # 6. PPO-эпохи и обучение predictor
            losses = update(
                net, target, predictor, optimizer, memory,
                advantages, returns_int, returns_ext, obs_rms,
            )

            if update_index % LOG_EVERY_UPDATES == 0:
                mean_reward = np.mean([r for r, _ in episodes]) if episodes else float("nan")
                logger.info(
                    "Обновление %s/%s, шагов %s, эпизодов %s, средняя награда %.3f, "
                    "r_int %.4f, loss %.4f, aux %.4f, энтропия %.3f",
                    update_index, n_updates, update_index * N_STEPS * N_ENVS, len(episodes),
                    mean_reward, rewards_int.mean().item(), losses["loss"],
                    losses["aux_loss"], losses["entropy"],
                )
        return net, predictor, all_episodes
    finally:
        env.close()
