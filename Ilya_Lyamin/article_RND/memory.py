"""Хранилище опыта за один rollout PPO + RND.

За rollout агент делает n_steps шагов в каждой из n_envs копий среды.
На каждом шаге в Memory записывается одна строка на каждую копию.
Внутренняя награда RND добавляется отдельно, после сбора всего rollout, она считается сразу для всех next_obs.
"""

import numpy as np
import torch

from environment import _require_positive_int


def _require_obs_shape(obs_shape: object) -> tuple[int, int, int]:
    """Проверяет форму наблюдения (H, W, C)."""
    if type(obs_shape) is not tuple or len(obs_shape) != 3:
        raise TypeError("obs_shape должен быть кортежем (H, W, C)")
    for size in obs_shape:
        _require_positive_int("размер obs_shape", size)
    return obs_shape


def _require_shape(name: str, value: object, shape: tuple[int, ...]) -> torch.Tensor:
    """Проверяет, что значение приводится к тензору нужной формы."""
    tensor = torch.as_tensor(value)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} должен иметь форму {shape}, получено {tuple(tensor.shape)}")
    return tensor


class Memory:
    """Опыт за один rollout: тензоры формы (n_steps, n_envs, ...), всё на CPU."""

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        obs_shape: tuple[int, int, int],
        grid_shape: tuple[int, int],
    ) -> None:
        """
        :param n_steps: число шагов rollout в каждой копии среды
        :param n_envs: число копий среды
        :param obs_shape: форма наблюдения (H, W, C)
        :param grid_shape: размер сетки карты (высота, ширина) для heatmap
        """
        self.n_steps = _require_positive_int("n_steps", n_steps)
        self.n_envs = _require_positive_int("n_envs", n_envs)
        self.obs_shape = _require_obs_shape(obs_shape)

        size = (self.n_steps, self.n_envs)
        # Наблюдения MiniGrid - индексы объектов, они помещаются в uint8.
        self.obs = torch.zeros(size + self.obs_shape, dtype=torch.uint8)
        self.next_obs = torch.zeros_like(self.obs)
        self.actions = torch.zeros(size, dtype=torch.long)
        self.log_probs = torch.zeros(size)
        self.values_int = torch.zeros(size)
        self.values_ext = torch.zeros(size)
        self.rewards_ext = torch.zeros(size)
        self.rewards_int = torch.zeros(size)
        self.dones = torch.zeros(size, dtype=torch.bool)
        # V для наблюдения после последнего шага: нужны для бутстрапа в GAE.
        self.last_value_int = torch.zeros(self.n_envs)
        self.last_value_ext = torch.zeros(self.n_envs)
        # Сколько раз агенты стояли в каждой клетке за текущий отрезок обучения.
        # clear() её не трогает: отрезок длиннее одного rollout, обнуляет reset_heatmap().
        self.heatmap = torch.zeros(grid_shape)

        self.step = 0

    def add(
        self,
        obs: np.ndarray,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value_int: torch.Tensor,
        value_ext: torch.Tensor,
        reward_ext: np.ndarray,
        done: np.ndarray,
        next_obs: np.ndarray,
    ) -> None:
        """Записывает один шаг всех копий среды. У каждого аргумента первая ось - n_envs."""
        if self.is_full():
            raise RuntimeError("Memory заполнена, перед новым rollout вызовите clear()")
        n = self.n_envs
        t = self.step
        self.obs[t] = _require_shape("obs", obs, (n,) + self.obs_shape)
        self.actions[t] = _require_shape("action", action, (n,))
        self.log_probs[t] = _require_shape("log_prob", log_prob, (n,))
        self.values_int[t] = _require_shape("value_int", value_int, (n,))
        self.values_ext[t] = _require_shape("value_ext", value_ext, (n,))
        self.rewards_ext[t] = _require_shape("reward_ext", reward_ext, (n,))
        self.dones[t] = _require_shape("done", done, (n,))
        self.next_obs[t] = _require_shape("next_obs", next_obs, (n,) + self.obs_shape)
        self.step += 1

    def set_last_values(self, value_int: torch.Tensor, value_ext: torch.Tensor) -> None:
        """Записывает V_int и V_ext для наблюдения после последнего шага rollout."""
        self.last_value_int = _require_shape("value_int", value_int, (self.n_envs,))
        self.last_value_ext = _require_shape("value_ext", value_ext, (self.n_envs,))

    def set_rewards_int(self, rewards_int: torch.Tensor) -> None:
        """Записывает внутренние награды RND за весь rollout, форма (n_steps, n_envs)."""
        if not self.is_full():
            raise RuntimeError("внутренние награды задаются после заполнения Memory")
        size = (self.n_steps, self.n_envs)
        self.rewards_int = _require_shape("rewards_int", rewards_int, size)

    def add_positions(self, positions: np.ndarray) -> None:
        """Добавляет в heatmap по 1 в клетку (x, y) каждой копии, форма positions (n_envs, 2)."""
        for x, y in _require_shape("positions", positions, (self.n_envs, 2)).tolist():
            self.heatmap[y, x] += 1

    def reset_heatmap(self) -> None:
        """Обнуляет heatmap перед новым отрезком."""
        self.heatmap.zero_()

    def is_full(self) -> bool:
        """Собран ли уже весь rollout."""
        return self.step == self.n_steps

    def clear(self) -> None:
        """Готовит Memory к новому rollout. Старые значения перезапишутся при add."""
        self.step = 0
