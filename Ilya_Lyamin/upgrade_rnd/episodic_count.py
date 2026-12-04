"""Эпизодический счётчик посещений клеток для RND (как в RIDE и NGU)

Внутренняя награда делится на корень из числа посещений клетки в текущем эпизоде:
r_int = rnd(s') / sqrt(N_эпизод(s')). Первое посещение даёт полный бонус, повторные - всё меньше.
Клетка - позиция агента (x, y). В начале нового эпизода счётчик копии среды обнуляется
"""

import numpy as np
import torch


class EpisodicCounter:
    """Счётчики посещений клеток в текущем эпизоде, по одному на каждую копию среды"""

    def __init__(self, n_envs: int) -> None:
        """
        :param n_envs: число копий среды
        """
        self._counts: list[dict[tuple[int, int], int]] = [{} for _ in range(n_envs)]
        # Множители 1 / sqrt(N) за текущий rollout, по строке на шаг
        self._scales: list[np.ndarray] = []

    def visit(self, positions: np.ndarray, dones: np.ndarray) -> None:
        """Учитывает клетки, где агенты оказались после шага, и запоминает множители

        Если эпизод закончился, среда уже перезапущена, и позиция - старт нового эпизода,
        поэтому счётчик этой копии сначала обнуляется

        :param positions: клетки (x, y) агентов после шага, форма (n_envs, 2)
        :param dones: флаги конца эпизода на этом шаге, форма (n_envs,)
        """
        scales = np.empty(len(positions), dtype=np.float32)
        for i, (position, done) in enumerate(zip(positions, dones)):
            if done:
                self._counts[i].clear()
            cell = (int(position[0]), int(position[1]))
            self._counts[i][cell] = self._counts[i].get(cell, 0) + 1
            scales[i] = self._counts[i][cell] ** -0.5
        self._scales.append(scales)

    def take_scales(self) -> torch.Tensor:
        """Множители за rollout формы (n_steps, n_envs); после вызова список очищается"""
        scales = torch.as_tensor(np.stack(self._scales))
        self._scales.clear()
        return scales
