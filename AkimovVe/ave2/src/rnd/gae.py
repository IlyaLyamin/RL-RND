"""GAE и дисконтированные «прямые» возвраты на чистом numpy.

Вынесено отдельно от torch/SB3, чтобы логику двух голов можно было
проверить юнит-тестами без среды.

Все массивы имеют форму ``(T, N)``: T шагов, N параллельных сред.
Соглашение SB3: ``episode_starts[t] = True``, если шаг ``t`` — первый
в новом эпизоде (то есть на шаге ``t-1`` был ``done``).
"""

import numpy as np


def discounted_forward_returns(
    rewards: np.ndarray,
    gamma: float,
    state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Фильтр ``R_t = gamma * R_{t-1} + r_t`` без сброса на границах эпизодов.

    Используется только для оценки масштаба внутренней награды
    (Burda et al., 2018: делим r_int на std этих возвратов).

    :param state: ``R_{-1}`` формы ``(N,)`` — перенос между роллаутами
    :return: возвраты ``(T, N)`` и новое состояние ``(N,)``
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    acc = (
        np.zeros(rewards.shape[1:], dtype=np.float64)
        if state is None
        else np.asarray(state, dtype=np.float64).copy()
    )
    out = np.empty_like(rewards)
    for t in range(rewards.shape[0]):
        acc = gamma * acc + rewards[t]
        out[t] = acc
    return out, acc


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    last_values: np.ndarray,
    episode_starts: np.ndarray,
    last_dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
    episodic: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE(λ) для одной головы.

    :param episodic: ``True`` — границы эпизодов обрезают бутстрап
        (внешняя награда). ``False`` — возврат не обрывается на ``done``
        (внутренняя награда по Burda et al.: «некончающийся» возврат).
    :param last_values: V(s_T), форма ``(N,)``
    :param last_dones: done на последнем шаге роллаута, форма ``(N,)``
    :return: ``(advantages, returns)``, где ``returns = advantages + values``
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    last_values = np.asarray(last_values, dtype=np.float64)
    episode_starts = np.asarray(episode_starts, dtype=np.float64)
    last_dones = np.asarray(last_dones, dtype=np.float64)

    steps = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    last_gae = np.zeros(rewards.shape[1:], dtype=np.float64)
    for t in reversed(range(steps)):
        if t == steps - 1:
            non_terminal = 1.0 - last_dones if episodic else np.ones_like(last_dones)
            next_values = last_values
        else:
            non_terminal = (
                1.0 - episode_starts[t + 1] if episodic else np.ones_like(episode_starts[t + 1])
            )
            next_values = values[t + 1]
        delta = rewards[t] + gamma * next_values * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values
