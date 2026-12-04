"""Сети target и predictor для RND по паре (состояние, действие)

В отличие от rnd_networks, сети получают нормализованное текущее наблюдение s
и действие a, которое агент сделал в s. Обе сети выдают по вектору признаков
длины ACTION_REP_SIZE на каждое действие, и берётся вектор сделанного действия.
Так у каждого действия своя случайная функция от состояния, и ошибка predictor
большая для пар (s, a), которые агент пробовал редко
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

# Свёртки и константы сетей статьи лежат в соседней папке article_RND
sys.path.append(str(Path(__file__).resolve().parents[1] / "article_RND"))

from actor_critic import linear
from rnd_networks import PREDICTOR_HIDDEN_DIM, RND_INIT_SCALE, build_cnn

# Длина вектора признаков для одного действия
ACTION_REP_SIZE = 128


def select_action(features: torch.Tensor, actions: torch.Tensor, n_actions: int) -> torch.Tensor:
    """Берёт из выхода сети вектор признаков сделанного действия

    :param features: выход сети формы (B, n_actions * ACTION_REP_SIZE)
    :param actions: действия формы (B,)
    :return: признаки формы (B, ACTION_REP_SIZE)
    """
    features = features.reshape(-1, n_actions, ACTION_REP_SIZE)
    return features[torch.arange(features.shape[0]), actions]


class ActionTargetNetwork(nn.Module):
    """Случайная замороженная сеть: свёртки и линейный слой на n_actions * ACTION_REP_SIZE"""

    def __init__(self, obs_shape: tuple[int, int, int], n_actions: int) -> None:
        """
        :param obs_shape: форма наблюдения (H, W, C)
        :param n_actions: число действий агента
        """
        super().__init__()
        self.n_actions = n_actions
        self.cnn, n_flatten = build_cnn(obs_shape)
        self.head = linear(n_flatten, n_actions * ACTION_REP_SIZE, RND_INIT_SCALE)

        # Target никогда не обучается
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        :param obs: нормализованные наблюдения s формы (B, H, W, C)
        :param actions: действия a, сделанные в s, формы (B,)
        :return: признаки формы (B, ACTION_REP_SIZE)
        """
        x = obs.permute(0, 3, 1, 2)
        return select_action(self.head(self.cnn(x)), actions, self.n_actions)


class ActionPredictorNetwork(nn.Module):
    """Обучаемая сеть: свёртки и три линейных слоя, учится повторять ActionTargetNetwork"""

    def __init__(self, obs_shape: tuple[int, int, int], n_actions: int) -> None:
        """
        :param obs_shape: форма наблюдения (H, W, C)
        :param n_actions: число действий агента
        """
        super().__init__()
        self.n_actions = n_actions
        self.cnn, n_flatten = build_cnn(obs_shape)
        self.head = nn.Sequential(
            linear(n_flatten, PREDICTOR_HIDDEN_DIM, RND_INIT_SCALE), nn.ReLU(),
            linear(PREDICTOR_HIDDEN_DIM, PREDICTOR_HIDDEN_DIM, RND_INIT_SCALE), nn.ReLU(),
            linear(PREDICTOR_HIDDEN_DIM, n_actions * ACTION_REP_SIZE, RND_INIT_SCALE),
        )

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        :param obs: нормализованные наблюдения s формы (B, H, W, C)
        :param actions: действия a, сделанные в s, формы (B,)
        :return: предсказанные признаки target формы (B, ACTION_REP_SIZE)
        """
        x = obs.permute(0, 3, 1, 2)
        return select_action(self.head(self.cnn(x)), actions, self.n_actions)
