"""Random Network Distillation (Burda et al., 2018) — батчевая версия для Пути A.

Отличия от ``ave/src/rnd/rnd_module.py`` (Путь B):

* предиктор обучается минибатчами по данным роллаута (из ``RNDPPO.train``),
  а не одним градиентным шагом на каждом шаге среды;
* наблюдения нормируются поэлементно и обрезаются в ``[-clip, clip]``
  (как в статье); ``intrinsic`` здесь «сырой» — нормировка награды делается
  в ``RNDPPO`` по std дисконтированных возвратов, как в статье;
* раскладка наблюдения (HWC/CHW) задаётся явно (``channels_last``),
  а не угадывается эвристикой.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .running_mean_std import RunningMeanStd


class _Encoder(nn.Module):
    """Та же архитектура, что в Пути B: 2 свёртки + AdaptiveAvgPool + Linear."""

    def __init__(self, in_channels: int, feature_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(32, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class RNDModule:
    """Фиксированная случайная сеть-цель + обучаемый предиктор.

    :param obs_shape: форма одного наблюдения; ``(H, W, C)`` при
        ``channels_last=True``, иначе ``(C, H, W)``
    :param channels_last: раскладка наблюдений, которые приходят из среды
        (MiniGrid + ``ImgObsWrapper`` даёт HWC)
    """

    def __init__(
        self,
        obs_shape: tuple[int, ...],
        feature_dim: int = 128,
        lr: float = 1e-4,
        device: str | torch.device = "cpu",
        channels_last: bool = True,
        obs_clip: float = 5.0,
    ) -> None:
        if len(obs_shape) != 3:
            raise ValueError(f"Ожидалось изображение (3 оси), получено {obs_shape}")
        self.channels_last = channels_last
        self.obs_shape = (
            (obs_shape[2], obs_shape[0], obs_shape[1]) if channels_last else tuple(obs_shape)
        )  # всегда CHW
        self.obs_clip = obs_clip
        self.device = torch.device(device)

        self.target = _Encoder(self.obs_shape[0], feature_dim).to(self.device)
        self.predictor = _Encoder(self.obs_shape[0], feature_dim).to(self.device)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.obs_rms = RunningMeanStd(shape=self.obs_shape)

    # ---------- подготовка наблюдений ----------

    def _to_chw(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float64)
        return np.transpose(arr, (2, 0, 1)) if self.channels_last else arr

    def _prep(self, chw: np.ndarray) -> torch.Tensor:
        """Нормировка по накопленным статистикам + обрезка → тензор."""
        norm = np.clip(self.obs_rms.normalize(chw), -self.obs_clip, self.obs_clip)
        return torch.as_tensor(norm.astype(np.float32), device=self.device)

    def update_obs_stats(self, obs: np.ndarray) -> None:
        """Обновить статистики наблюдений одним кадром среды (исходная раскладка)."""
        self.obs_rms.update(self._to_chw(obs))

    # ---------- награда и обучение ----------

    @torch.no_grad()
    def raw_intrinsic_reward(self, obs: np.ndarray, update_stats: bool = True) -> float:
        """Сырая внутренняя награда = MSE(predictor(s), target(s)). ≥ 0, без нормировки."""
        chw = self._to_chw(obs)
        if update_stats:
            self.obs_rms.update(chw)
        x = self._prep(chw).unsqueeze(0)
        return float(((self.target(x) - self.predictor(x)) ** 2).mean().item())

    def train_on_batch(self, obs_chw_batch: np.ndarray) -> float:
        """Один шаг SGD предиктора на батче ``(B, C, H, W)`` (всегда CHW, как в буфере SB3)."""
        x = self._prep(np.asarray(obs_chw_batch, dtype=np.float64))
        with torch.no_grad():
            tgt = self.target(x)
        loss = ((self.predictor(x) - tgt) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    # ---------- сохранение ----------

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "target": self.target.state_dict(),
                "predictor": self.predictor.state_dict(),
                "obs_mean": self.obs_rms.mean,
                "obs_var": self.obs_rms.var,
                "obs_count": self.obs_rms.count,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.target.load_state_dict(state["target"])
        self.predictor.load_state_dict(state["predictor"])
        self.obs_rms.mean = state["obs_mean"]
        self.obs_rms.var = state["obs_var"]
        self.obs_rms.count = state["obs_count"]
