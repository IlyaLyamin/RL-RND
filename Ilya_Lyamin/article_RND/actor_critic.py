"""Сеть ActorCritic для PPO + RND на картах MiniGrid.

Свёртки повторяют MinigridFeaturesExtractor из time_measurements/train_PPO.py:
три свёртки 2×2 на 16, 32 и 64 канала.
Остальная часть сделана как в официальном коде RND (Burda et al., 2018):
- общие слои FC 256 и FC 448;
- отдельный остаточный слой FC 448 для policy и отдельный для value;
- из ветки policy выходят логиты действий,
  из ветки value выходят обе головы: V_int (RND) и V_ext (награда среды).
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical

# Свёртки для картинки MiniGrid.
CNN_CHANNELS = (16, 32, 64)
CNN_KERNEL = 2
# Размеры полносвязных слоёв из кода RND.
FC_DIM = 256
HIDDEN_DIM = 448
# Масштабы ортогональной инициализации из кода RND.
SHARED_INIT_SCALE = 2 ** 0.5
RESIDUAL_INIT_SCALE = 0.1
HEAD_INIT_SCALE = 0.01


def linear(in_features: int, out_features: int, scale: float) -> nn.Linear:
    """Линейный слой с ортогональной инициализацией весов и нулевым смещением."""
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain=scale)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    """Свёртки, общие FC-слои, ветки policy и value, головы: действие, V_int и V_ext."""

    def __init__(self, obs_shape: tuple[int, int, int], n_actions: int) -> None:
        """
        :param obs_shape: форма наблюдения MiniGrid (H, W, C)
        :param n_actions: число действий агента
        """
        super().__init__()
        height, width, channels = obs_shape

        in_channels = channels
        layers: list[nn.Module] = []
        for out_channels in CNN_CHANNELS:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=CNN_KERNEL))
            layers.append(nn.ReLU())
            in_channels = out_channels
        layers.append(nn.Flatten())
        self.cnn = nn.Sequential(*layers)

        with torch.no_grad():
            sample = torch.zeros(1, channels, height, width)
            n_flatten = self.cnn(sample).shape[1]

        self.shared = nn.Sequential(
            linear(n_flatten, FC_DIM, SHARED_INIT_SCALE), nn.ReLU(),
            linear(FC_DIM, HIDDEN_DIM, SHARED_INIT_SCALE), nn.ReLU(),
        )
        self.policy_hidden = nn.Sequential(
            linear(HIDDEN_DIM, HIDDEN_DIM, RESIDUAL_INIT_SCALE), nn.ReLU()
        )
        self.value_hidden = nn.Sequential(
            linear(HIDDEN_DIM, HIDDEN_DIM, RESIDUAL_INIT_SCALE), nn.ReLU()
        )

        self.policy_head = linear(HIDDEN_DIM, n_actions, HEAD_INIT_SCALE)
        self.value_int_head = linear(HIDDEN_DIM, 1, HEAD_INIT_SCALE)
        self.value_ext_head = linear(HIDDEN_DIM, 1, HEAD_INIT_SCALE)

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        :param obs: батч наблюдений формы (B, H, W, C), как их отдаёт ImgObsWrapper
        :return: логиты действий (B, n_actions), V_int (B,), V_ext (B,)
        """
        x = obs.float().permute(0, 3, 1, 2)
        features = self.shared(self.cnn(x))

        # Остаточные слои: к признакам прибавляется выход своей ветки.
        policy_features = features + self.policy_hidden(features)
        value_features = features + self.value_hidden(features)

        logits = self.policy_head(policy_features)
        value_int = self.value_int_head(value_features).squeeze(-1)
        value_ext = self.value_ext_head(value_features).squeeze(-1)
        return logits, value_int, value_ext

    def act(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Выбирает действие при сборе опыта.

        :return: действие, его log-вероятность, V_int, V_ext
        """
        logits, value_int, value_ext = self(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value_int, value_ext

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Пересчитывает выход сети для уже сделанных действий в PPO-эпохах.

        :return: log-вероятность действий, энтропия, V_int, V_ext
        """
        logits, value_int, value_ext = self(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value_int, value_ext
