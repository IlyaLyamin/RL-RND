"""Набор параллельных сред MiniGrid для сбора опыта агентом.

Опыт собирается сразу в нескольких копиях среды.
Класс Environment создаёт n_envs копий одной карты, подаёт им действия
одним вызовом step и сам перезапускает среду, в которой закончился эпизод.
"""

import gymnasium as gym
import minigrid
import numpy as np
from minigrid.core.world_object import Wall
from minigrid.wrappers import ImgObsWrapper


def _require_map_name(map_name: object) -> str:
    """Проверяет, что передано полное имя зарегистрированной карты."""
    if type(map_name) is not str or map_name == "":
        raise TypeError("map_name должен быть непустой строкой с полным id карты")
    _ = minigrid.__version__  # импорт minigrid регистрирует карты в gymnasium
    try:
        gym.spec(map_name)
    except gym.error.Error as exc:
        raise ValueError(f"неизвестная карта {map_name!r}") from exc
    return map_name


def _require_positive_int(name: str, value: object) -> int:
    """Проверяет, что значение — целое число больше нуля."""
    if type(value) is not int or value < 1:
        raise TypeError(f"{name} должен быть целым числом >= 1")
    return value


def _require_seed(seed: object) -> int:
    """Проверяет зерно генератора. Ноль допустим."""
    if type(seed) is not int or seed < 0:
        raise TypeError("seed должен быть целым числом >= 0")
    return seed


def _require_actions(actions: object, n_envs: int, n_actions: int) -> np.ndarray:
    """Проверяет, что передано по одному допустимому действию на каждую среду."""
    actions = np.asarray(actions)
    if actions.shape != (n_envs,):
        raise ValueError(f"actions должен иметь форму ({n_envs},), получено {actions.shape}")
    if not np.issubdtype(actions.dtype, np.integer):
        raise TypeError("actions должен содержать целые числа")
    if actions.min() < 0 or actions.max() >= n_actions:
        raise ValueError(f"действия должны быть в диапазоне [0, {n_actions - 1}]")
    return actions


class Environment:
    """n_envs копий одной карты MiniGrid с общим интерфейсом reset/step."""

    def __init__(
        self, map_name: str, n_envs: int, max_episode_steps: int, seed: int, random_maps: bool = False
    ) -> None:
        """
        :param map_name: полный id карты, например ``MiniGrid-DoorKey-5x5-v0``
        :param n_envs: число параллельных копий среды
        :param max_episode_steps: лимит шагов в одном эпизоде
        :param seed: зерно карты; каждый reset всех копий идёт с этим зерном, поэтому
            все копии во всех эпизодах - одна и та же карта; пространство действий копии i
            получает зерно seed + i
        :param random_maps: True - каждый reset идёт с новым зерном карты, зёрна берутся
            из генератора с зерном seed, поэтому прогон всё равно повторяется
        """
        self.map_name = _require_map_name(map_name)
        self.n_envs = _require_positive_int("n_envs", n_envs)
        self.max_episode_steps = _require_positive_int("max_episode_steps", max_episode_steps)
        self.seed = _require_seed(seed)
        self.random_maps = random_maps
        self._map_rng = np.random.default_rng(self.seed)

        self._envs = [
            ImgObsWrapper(gym.make(self.map_name, max_steps=self.max_episode_steps))
            for _ in range(self.n_envs)
        ]
        # У пространства действий свой генератор, его reset(seed=...) не задаёт
        for i, env in enumerate(self._envs):
            env.action_space.seed(self.seed + i)
        self.obs_shape: tuple[int, int, int] = self._envs[0].observation_space.shape
        self.n_actions: int = int(self._envs[0].action_space.n)
        # Размер сетки карты (высота, ширина) в клетках
        self.grid_shape: tuple[int, int] = (self._envs[0].unwrapped.height, self._envs[0].unwrapped.width)

        self._episode_rewards = np.zeros(self.n_envs, dtype=np.float32)
        self._episode_lengths = np.zeros(self.n_envs, dtype=np.int64)
        # Зерно карты и действия текущего эпизода каждой копии: по ним эпизод можно переиграть
        self._episode_seeds = [self.seed] * self.n_envs
        self._episode_actions: list[list[int]] = [[] for _ in range(self.n_envs)]
        # (зерно карты, действия) эпизодов, закончившихся на последнем step, в том же порядке, что finished
        self.finished_replays: list[tuple[int, list[int]]] = []

    def _map_seed(self) -> int:
        """Зерно карты для очередного reset: seed или следующее зерно из генератора"""
        if self.random_maps:
            return int(self._map_rng.integers(2**31 - 1))
        return self.seed

    def reset(self) -> np.ndarray:
        """Запускает первый эпизод во всех копиях.

        :return: наблюдения формы (n_envs, H, W, C)
        """
        self._episode_seeds = [self._map_seed() for _ in self._envs]
        obs = [env.reset(seed=seed)[0] for env, seed in zip(self._envs, self._episode_seeds)]
        self._episode_actions = [[] for _ in self._envs]
        self._episode_rewards[:] = 0
        self._episode_lengths[:] = 0
        return np.stack(obs)

    def agent_positions(self) -> np.ndarray:
        """Клетки (x, y), где сейчас стоят агенты всех копий, форма (n_envs, 2)."""
        return np.array([env.unwrapped.agent_pos for env in self._envs], dtype=np.int64)

    def wall_mask(self) -> np.ndarray:
        """Стены карты: bool (высота, ширина). Берётся текущая карта копии 0, при random_maps карты разные."""
        grid = self._envs[0].unwrapped.grid
        return np.array(
            [[isinstance(grid.get(x, y), Wall) for x in range(grid.width)] for y in range(grid.height)]
        )

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, int]]]:
        """Делает по одному шагу в каждой копии.

        Если эпизод в копии закончился, она сразу перезапускается,
        и вместо последнего наблюдения возвращается первое наблюдение нового эпизода.

        :param actions: по одному действию на каждую копию, форма (n_envs,)
        :return: наблюдения (n_envs, H, W, C), внешние награды (n_envs,),
            флаги конца эпизода (n_envs,) и список (награда, длина)
            для эпизодов, закончившихся на этом шаге; их (зерно карты, действия) - в finished_replays
        """
        actions = _require_actions(actions, self.n_envs, self.n_actions)

        all_obs = []
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=bool)
        finished: list[tuple[float, int]] = []
        self.finished_replays = []

        for i, env in enumerate(self._envs):
            obs, reward, terminated, truncated, _ = env.step(int(actions[i]))
            rewards[i] = reward
            dones[i] = terminated or truncated
            self._episode_rewards[i] += reward
            self._episode_lengths[i] += 1
            self._episode_actions[i].append(int(actions[i]))

            if dones[i]:
                finished.append((float(self._episode_rewards[i]), int(self._episode_lengths[i])))
                self.finished_replays.append((self._episode_seeds[i], self._episode_actions[i]))
                self._episode_rewards[i] = 0
                self._episode_lengths[i] = 0
                self._episode_actions[i] = []
                # При random_maps=False тот же сид, чтобы новый эпизод шёл на той же карте
                self._episode_seeds[i] = self._map_seed()
                obs, _ = env.reset(seed=self._episode_seeds[i])
            all_obs.append(obs)

        return np.stack(all_obs), rewards, dones, finished

    def sample_actions(self) -> np.ndarray:
        """Случайные действия для всех копий: нужны для начальной нормализации наблюдений RND."""
        return np.array([env.action_space.sample() for env in self._envs])

    def close(self) -> None:
        """Закрывает все копии среды."""
        for env in self._envs:
            env.close()
