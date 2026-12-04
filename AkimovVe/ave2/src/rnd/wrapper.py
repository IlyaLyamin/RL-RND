"""Reward-wrapper Пути A: НЕ смешивает награды.

``step`` возвращает чистую внешнюю награду, а сырую внутреннюю кладёт
в ``info["r_int"]``. Суммировать их — задача не wrapper'а: ``RNDPPO``
считает отдельные преимущества и отдельные value-головы.

Побочный плюс: ``Monitor`` (стоит снаружи) видит только ``r_ext``, поэтому
``episode["r"]`` — настоящая внешняя награда эпизода.
"""

import gymnasium as gym

from .rnd_module import RNDModule


class IntrinsicRewardWrapper(gym.Wrapper):
    """Считает сырой ``r_int`` для s_{t+1}; награду среды не меняет."""

    def __init__(self, env: gym.Env, rnd: RNDModule) -> None:
        super().__init__(env)
        self.rnd = rnd

    def step(self, action):
        obs, r_ext, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["r_ext"] = float(r_ext)
        info["r_int"] = self.rnd.raw_intrinsic_reward(obs, update_stats=True)
        return obs, r_ext, terminated, truncated, info
