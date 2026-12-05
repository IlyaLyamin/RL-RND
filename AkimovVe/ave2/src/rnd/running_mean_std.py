"""Онлайн-оценка среднего и дисперсии (параллельный алгоритм Welford/Chan)."""

import numpy as np


class RunningMeanStd:
    """Скользящие mean/var по батчам. Форма статистик задаётся ``shape``."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0.0
        self._eps = epsilon

    def update(self, x: np.ndarray) -> None:
        """Добавить наблюдение (форма ``shape``) или батч (``(B, *shape)``)."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape == self.mean.shape:
            arr = arr[None, ...]
        batch_mean = arr.mean(axis=0)
        batch_var = arr.var(axis=0)
        batch_count = arr.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total
        self.mean = new_mean
        self.var = m2 / total
        self.count = total

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """``(x - mean) / sqrt(var)``; пока данных < 2 — возвращает x как есть."""
        if self.count < 2:
            return np.asarray(x, dtype=np.float64)
        return (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
