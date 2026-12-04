"""Тесты двухголовой политики и RNDPPO (включая короткий сквозной прогон)."""

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from AkimovVe.ave2.src.rnd import RNDPPO, TwoHeadActorCriticPolicy
from AkimovVe.ave2.train import train

OBS_SPACE = spaces.Box(0, 255, shape=(3, 7, 7), dtype=np.uint8)  # CHW, как после VecTransposeImage
ACT_SPACE = spaces.Discrete(7)


def _policy():
    return TwoHeadActorCriticPolicy(
        OBS_SPACE,
        ACT_SPACE,
        lr_schedule=lambda _: 3e-4,
        normalize_images=False,
    )


def test_second_value_head_exists_and_is_optimized():
    policy = _policy()
    assert hasattr(policy, "value_net_int")
    opt_params = {id(p) for g in policy.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in opt_params for p in policy.value_net_int.parameters())


def test_forward_two_shapes():
    policy = _policy()
    obs = torch.as_tensor(OBS_SPACE.sample()[None]).repeat(5, 1, 1, 1)
    actions, v_ext, v_int, log_prob = policy.forward_two(obs)
    assert actions.shape == (5,)
    assert v_ext.shape == v_int.shape == (5, 1)
    assert log_prob.shape == (5,)
    v_e2, v_i2 = policy.predict_values_two(obs)
    assert v_e2.shape == v_i2.shape == (5, 1)


def test_heads_are_independent_and_both_receive_gradients():
    policy = _policy()
    obs = torch.as_tensor(OBS_SPACE.sample()[None]).repeat(4, 1, 1, 1)
    actions = torch.zeros(4, dtype=torch.long)
    v_ext, v_int, _, _ = policy.evaluate_actions_two(obs, actions)
    # Разные начальные веса голов -> разные предсказания.
    assert not torch.allclose(v_ext, v_int)
    (v_int.sum()).backward()
    assert policy.value_net_int.weight.grad is not None
    # Потеря по V_int не трогает внешнюю голову.
    assert policy.value_net.weight.grad is None or torch.all(policy.value_net.weight.grad == 0)
    # ...но градиент доходит до общей ветки критика (её делят обе value-головы).
    critic_branch = policy.mlp_extractor.value_net.parameters()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in critic_branch)


def test_standard_api_still_uses_external_head():
    policy = _policy()
    obs = torch.as_tensor(OBS_SPACE.sample()[None]).repeat(3, 1, 1, 1)
    assert torch.allclose(policy.predict_values(obs), policy.predict_values_two(obs)[0])


FIXED = {
    "max_episode_steps": 64,
    "total_timesteps": 2048,  # ровно один роллаут PPO
    "no_improve_episodes": 10_000,
    "n_success": 1,
    "success_window": 10,
    "reward_delta": 0.02,
    "use_rnd": True,
    "rnd_feature_dim": 16,
    "rnd_obs_init_steps": 50,
}


def test_end_to_end_rnd_run_writes_logs(tmp_path):
    run_dir = tmp_path / "laptop_cpu_ver0"
    seconds, goals, counted = train(
        "MiniGrid-Empty-5x5-v0", str(run_dir), FIXED, {"device": "cpu"}, seed=0
    )
    map_dir = run_dir / "MiniGrid-Empty-5x5-v0"
    assert seconds > 0
    for name in ("reward.txt", "steps_per_ep.txt", "fps.txt", "intrinsic_reward.txt",
                 "rnd_stats.txt", "rnd_module.pt"):
        assert (map_dir / name).exists(), name
    rows = (map_dir / "rnd_stats.txt").read_text().strip().splitlines()
    assert len(rows) == 2  # заголовок + один роллаут
    values = [float(x) for x in rows[1].split()]
    assert all(np.isfinite(values))


def test_end_to_end_baseline_unchanged(tmp_path):
    run_dir = tmp_path / "laptop_cpu_ver0"
    params = {**FIXED, "use_rnd": False}
    train("MiniGrid-Empty-5x5-v0", str(run_dir), params, {"device": "cpu"}, seed=0)
    map_dir = run_dir / "MiniGrid-Empty-5x5-v0"
    assert (map_dir / "reward.txt").exists()
    assert not (map_dir / "rnd_stats.txt").exists()
    assert not (map_dir / "intrinsic_reward.txt").exists()
