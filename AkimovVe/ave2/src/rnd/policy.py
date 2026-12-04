"""ActorCriticPolicy с двумя value-головами (внешней и внутренней).

Архитектура (Burda et al., 2018, разд. 2.3): общий CNN + общий MLP-trunk,
затем три линейные головы: policy, V_ext и V_int.

``forward``/``evaluate_actions``/``predict_values`` из SB3 остаются
совместимыми и работают с *внешней* головой (``value_net``). Двухголовые
варианты вынесены в отдельные методы ``*_two`` — так не ломается контракт
базового класса (его вызывает, например, SB3-код загрузки/предсказания).
"""

import torch as th
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy


class TwoHeadActorCriticPolicy(ActorCriticPolicy):
    """Добавляет ``value_net_int`` поверх стандартной ``ActorCriticPolicy``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not self.share_features_extractor:
            raise ValueError("TwoHeadActorCriticPolicy поддерживает только общий features extractor")

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        # Вторая value-голова на том же латенте, что и value_net.
        self.value_net_int = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            self.value_net_int.apply(lambda m: self.init_weights(m, gain=1.0))
        # Оптимизатор базового класса уже создан и не содержит новых параметров —
        # пересоздаём его с теми же настройками.
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    # ---------- вспомогательное ----------

    def _latents(self, obs: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        features = self.extract_features(obs)
        return self.mlp_extractor(features)  # (latent_pi, latent_vf)

    # ---------- двухголовые варианты ----------

    def forward_two(
        self, obs: th.Tensor, deterministic: bool = False
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """Сбор опыта: ``(actions, V_ext, V_int, log_prob)``."""
        latent_pi, latent_vf = self._latents(obs)
        dist = self._get_action_dist_from_latent(latent_pi)
        actions = dist.get_actions(deterministic=deterministic)
        log_prob = dist.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, self.value_net(latent_vf), self.value_net_int(latent_vf), log_prob

    def predict_values_two(self, obs: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """``(V_ext, V_int)`` — для бутстрапа в конце роллаута."""
        _, latent_vf = self._latents(obs)
        return self.value_net(latent_vf), self.value_net_int(latent_vf)

    def evaluate_actions_two(
        self, obs: th.Tensor, actions: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor | None]:
        """Обучение: ``(V_ext, V_int, log_prob, entropy)``."""
        latent_pi, latent_vf = self._latents(obs)
        dist = self._get_action_dist_from_latent(latent_pi)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return self.value_net(latent_vf), self.value_net_int(latent_vf), log_prob, entropy
