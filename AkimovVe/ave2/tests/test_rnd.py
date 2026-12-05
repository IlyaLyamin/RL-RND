"""Тесты RND-модуля, wrapper'а и статистик."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from minigrid.wrappers import ImgObsWrapper

from AkimovVe.ave2.src.rnd import IntrinsicRewardWrapper, RNDModule, RunningMeanStd


def test_running_mean_std_matches_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, size=(500, 4))
    rms = RunningMeanStd(shape=(4,))
    for chunk in np.array_split(data, 7):
        rms.update(chunk)
    assert np.allclose(rms.mean, data.mean(axis=0), atol=1e-6)
    assert np.allclose(rms.var, data.var(axis=0), atol=1e-6)


def test_running_mean_std_scalar_batches():
    rms = RunningMeanStd(shape=())
    rms.update(np.arange(10.0))
    assert np.isclose(rms.mean, 4.5)
    assert np.isclose(rms.var, np.arange(10.0).var())


def _module(channels_last=True, **kw):
    shape = (7, 7, 3) if channels_last else (3, 7, 7)
    torch.manual_seed(0)
    return RNDModule(obs_shape=shape, feature_dim=16, lr=1e-2, channels_last=channels_last, **kw)


def test_target_is_frozen():
    rnd = _module()
    assert all(not p.requires_grad for p in rnd.target.parameters())
    before = [p.clone() for p in rnd.target.parameters()]
    batch = np.random.default_rng(0).integers(0, 10, size=(8, 3, 7, 7)).astype(np.float32)
    for _ in range(5):
        rnd.train_on_batch(batch)
    assert all(torch.equal(a, b) for a, b in zip(before, rnd.target.parameters()))


def test_raw_reward_is_nonnegative_and_layout_agnostic():
    rng = np.random.default_rng(0)
    hwc = rng.integers(0, 10, size=(7, 7, 3))
    rnd_hwc = _module(channels_last=True)
    rnd_chw = _module(channels_last=False)
    r1 = rnd_hwc.raw_intrinsic_reward(hwc, update_stats=False)
    r2 = rnd_chw.raw_intrinsic_reward(np.transpose(hwc, (2, 0, 1)), update_stats=False)
    assert r1 >= 0.0
    assert np.isclose(r1, r2, rtol=1e-4)


def test_training_reduces_novelty_of_seen_obs_more_than_unseen():
    rng = np.random.default_rng(0)
    seen = rng.integers(0, 10, size=(32, 3, 7, 7)).astype(np.float32)
    unseen = rng.integers(0, 10, size=(32, 3, 7, 7)).astype(np.float32)
    rnd = _module()
    rnd.obs_rms.update(np.concatenate([seen, unseen]))

    def err(batch):
        with torch.no_grad():
            x = rnd._prep(batch.astype(np.float64))
            return float(((rnd.target(x) - rnd.predictor(x)) ** 2).mean())

    seen_before = err(seen)
    for _ in range(300):
        rnd.train_on_batch(seen)
    assert err(seen) < 0.2 * seen_before
    assert err(unseen) > err(seen)


def test_wrapper_returns_pure_external_reward_and_exposes_r_int():
    base = ImgObsWrapper(gym.make("MiniGrid-Empty-5x5-v0"))
    ref = ImgObsWrapper(gym.make("MiniGrid-Empty-5x5-v0"))
    rnd = RNDModule(base.observation_space.shape, feature_dim=16, channels_last=True)
    env = IntrinsicRewardWrapper(base, rnd)

    obs, _ = env.reset(seed=0)
    ref.reset(seed=0)
    for _ in range(30):
        action = env.action_space.sample()
        _, r, term, trunc, info = env.step(action)
        _, r_ref, _, _, _ = ref.step(action)
        assert r == r_ref  # награда НЕ смешана с внутренней
        assert info["r_ext"] == float(r)
        assert info["r_int"] >= 0.0
        if term or trunc:
            env.reset()
            ref.reset()
