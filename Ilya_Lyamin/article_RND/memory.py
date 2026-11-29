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


def _require_device(device: object) -> torch.device:
    """Проверяет устройство PyTorch."""
    if type(device) is not str or device not in {"cpu", "cuda"}:
        raise TypeError("device должен быть 'cpu' или 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda', но PyTorch не видит видеокарту")
    return torch.device(device)


def _require_shape(name: str, value: object, shape: tuple[int, ...]) -> torch.Tensor:
    """Проверяет, что значение приводится к тензору нужной формы."""
    tensor = torch.as_tensor(value)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} должен иметь форму {shape}, получено {tuple(tensor.shape)}")
    return tensor


class Memory:
    """Опыт за один rollout: тензоры формы (n_steps, n_envs, ...)."""

    def __init__(
        self, n_steps: int, n_envs: int, obs_shape: tuple[int, int, int], device: str
    ) -> None:
        """
        :param n_steps: число шагов rollout в каждой копии среды
        :param n_envs: число копий среды
        :param obs_shape: форма наблюдения (H, W, C)
        :param device: ``cpu`` или ``cuda``
        """
        self.n_steps = _require_positive_int("n_steps", n_steps)
        self.n_envs = _require_positive_int("n_envs", n_envs)
        self.obs_shape = _require_obs_shape(obs_shape)
        self.device = _require_device(device)

        size = (self.n_steps, self.n_envs)
        # Наблюдения MiniGrid - индексы объектов, они помещаются в uint8.
        self.obs = torch.zeros(size + self.obs_shape, dtype=torch.uint8, device=self.device)
        self.next_obs = torch.zeros_like(self.obs)
        self.actions = torch.zeros(size, dtype=torch.long, device=self.device)
        self.log_probs = torch.zeros(size, device=self.device)
        self.values_int = torch.zeros(size, device=self.device)
        self.values_ext = torch.zeros(size, device=self.device)
        self.rewards_ext = torch.zeros(size, device=self.device)
        self.rewards_int = torch.zeros(size, device=self.device)
        self.dones = torch.zeros(size, dtype=torch.bool, device=self.device)
        # V для наблюдения после последнего шага: нужны для бутстрапа в GAE.
        self.last_value_int = torch.zeros(self.n_envs, device=self.device)
        self.last_value_ext = torch.zeros(self.n_envs, device=self.device)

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
        self.obs[t] = _require_shape("obs", obs, (n,) + self.obs_shape).to(self.device)
        self.actions[t] = _require_shape("action", action, (n,)).to(self.device)
        self.log_probs[t] = _require_shape("log_prob", log_prob, (n,)).to(self.device)
        self.values_int[t] = _require_shape("value_int", value_int, (n,)).to(self.device)
        self.values_ext[t] = _require_shape("value_ext", value_ext, (n,)).to(self.device)
        self.rewards_ext[t] = _require_shape("reward_ext", reward_ext, (n,)).to(self.device)
        self.dones[t] = _require_shape("done", done, (n,)).to(self.device)
        self.next_obs[t] = _require_shape("next_obs", next_obs, (n,) + self.obs_shape).to(self.device)
        self.step += 1

    def set_last_values(self, value_int: torch.Tensor, value_ext: torch.Tensor) -> None:
        """Записывает V_int и V_ext для наблюдения после последнего шага rollout."""
        self.last_value_int = _require_shape("value_int", value_int, (self.n_envs,)).to(self.device)
        self.last_value_ext = _require_shape("value_ext", value_ext, (self.n_envs,)).to(self.device)

    def set_rewards_int(self, rewards_int: torch.Tensor) -> None:
        """Записывает внутренние награды RND за весь rollout, форма (n_steps, n_envs)."""
        if not self.is_full():
            raise RuntimeError("внутренние награды задаются после заполнения Memory")
        size = (self.n_steps, self.n_envs)
        self.rewards_int = _require_shape("rewards_int", rewards_int, size).to(self.device)

    def is_full(self) -> bool:
        """Собран ли уже весь rollout."""
        return self.step == self.n_steps

    def clear(self) -> None:
        """Готовит Memory к новому rollout. Старые значения перезапишутся при add."""
        self.step = 0
