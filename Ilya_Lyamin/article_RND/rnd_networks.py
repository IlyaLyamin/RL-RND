"""Сети target и predictor для RND (Burda et al., 2018).

Обе сети получают нормализованное следующее наблюдение s' и выдают
вектор признаков длины REP_SIZE. Target случайная и не обучается,
predictor учится повторять её выход. Ошибка predictor - внутренняя награда.
"""

import torch
import torch.nn as nn

from actor_critic import CNN_CHANNELS, CNN_KERNEL, SHARED_INIT_SCALE, linear

# Длина вектора признаков на выходе обеих сетей.
REP_SIZE = 512
# Ширина скрытых слоёв predictor
PREDICTOR_HIDDEN_DIM = 512
# Масштаб ортогональной инициализации всех слоёв RND.
RND_INIT_SCALE = SHARED_INIT_SCALE


def build_cnn(obs_shape: tuple[int, int, int]) -> tuple[nn.Sequential, int]:
    """Свёртки RND с leaky ReLU.

    :param obs_shape: форма наблюдения (H, W, C)
    :return: свёрточная часть и длина её выхода после Flatten
    """
    height, width, channels = obs_shape

    in_channels = channels
    layers: list[nn.Module] = []
    for out_channels in CNN_CHANNELS:
        conv = nn.Conv2d(in_channels, out_channels, kernel_size=CNN_KERNEL)
        nn.init.orthogonal_(conv.weight, gain=RND_INIT_SCALE)
        nn.init.zeros_(conv.bias)
        layers.append(conv)
        layers.append(nn.LeakyReLU())
        in_channels = out_channels
    layers.append(nn.Flatten())
    cnn = nn.Sequential(*layers)

    with torch.no_grad():
        n_flatten = cnn(torch.zeros(1, channels, height, width)).shape[1]
    return cnn, n_flatten


class TargetNetwork(nn.Module):
    """Случайная замороженная сеть: свёртки и линейный слой на REP_SIZE."""

    def __init__(self, obs_shape: tuple[int, int, int]) -> None:
        """
        :param obs_shape: форма наблюдения (H, W, C)
        """
        super().__init__()
        self.cnn, n_flatten = build_cnn(obs_shape)
        self.head = linear(n_flatten, REP_SIZE, RND_INIT_SCALE)

        # Target никогда не обучается.
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        :param obs: нормализованные наблюдения формы (B, H, W, C)
        :return: признаки формы (B, REP_SIZE)
        """
        x = obs.permute(0, 3, 1, 2)
        return self.head(self.cnn(x))


class PredictorNetwork(nn.Module):
    """Обучаемая сеть: свёртки и три линейных слоя, учится повторять target."""

    def __init__(self, obs_shape: tuple[int, int, int]) -> None:
        """
        :param obs_shape: форма наблюдения (H, W, C)
        """
        super().__init__()
        self.cnn, n_flatten = build_cnn(obs_shape)
        self.head = nn.Sequential(
            linear(n_flatten, PREDICTOR_HIDDEN_DIM, RND_INIT_SCALE), nn.ReLU(),
            linear(PREDICTOR_HIDDEN_DIM, PREDICTOR_HIDDEN_DIM, RND_INIT_SCALE), nn.ReLU(),
            linear(PREDICTOR_HIDDEN_DIM, REP_SIZE, RND_INIT_SCALE),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        :param obs: нормализованные наблюдения формы (B, H, W, C)
        :return: предсказанные признаки target формы (B, REP_SIZE)
        """
        x = obs.permute(0, 3, 1, 2)
        return self.head(self.cnn(x))
