"""Тесты раздельного GAE (чистый numpy, без среды)."""

import numpy as np

from AkimovVe.ave2.src.rnd.gae import compute_gae, discounted_forward_returns


def test_episode_without_breaks_matches_monte_carlo():
    rewards = np.array([[0.0], [0.0], [1.0]])
    values = np.zeros((3, 1))
    starts = np.array([[1.0], [0.0], [0.0]])
    adv, ret = compute_gae(rewards, values, np.zeros(1), starts, np.ones(1), 0.9, 1.0)
    assert np.allclose(adv[:, 0], [0.81, 0.9, 1.0])
    assert np.allclose(ret, adv + values)


def test_episodic_head_cuts_bootstrap_at_episode_boundary():
    rewards = np.ones((4, 1))
    values = np.zeros((4, 1))
    starts = np.array([[1.0], [0.0], [1.0], [0.0]])  # новый эпизод на шагах 0 и 2
    adv, _ = compute_gae(rewards, values, np.zeros(1), starts, np.zeros(1), 0.5, 1.0)
    assert np.allclose(adv[:, 0], [1.5, 1.0, 1.5, 1.0])


def test_non_episodic_head_ignores_done():
    rewards = np.ones((4, 1))
    values = np.zeros((4, 1))
    starts = np.array([[1.0], [0.0], [1.0], [0.0]])
    adv, _ = compute_gae(
        rewards, values, np.zeros(1), starts, np.zeros(1), 0.5, 1.0, episodic=False
    )
    assert np.allclose(adv[:, 0], [1.875, 1.75, 1.5, 1.0])


def test_last_done_zeroes_bootstrap_only_for_episodic_head():
    rewards = np.zeros((1, 1))
    values = np.zeros((1, 1))
    last = np.array([10.0])
    starts = np.zeros((1, 1))
    adv_e, _ = compute_gae(rewards, values, last, starts, np.ones(1), 0.9, 0.95, episodic=True)
    adv_i, _ = compute_gae(rewards, values, last, starts, np.ones(1), 0.9, 0.95, episodic=False)
    assert adv_e[0, 0] == 0.0
    assert np.isclose(adv_i[0, 0], 9.0)


def test_envs_are_independent():
    rng = np.random.default_rng(0)
    r, v = rng.random((5, 2)), rng.random((5, 2))
    last, starts = rng.random(2), np.zeros((5, 2))
    both, _ = compute_gae(r, v, last, starts, np.zeros(2), 0.99, 0.95)
    first, _ = compute_gae(r[:, :1], v[:, :1], last[:1], starts[:, :1], np.zeros(1), 0.99, 0.95)
    assert np.allclose(both[:, 0], first[:, 0])


def test_forward_filter_carries_state_between_rollouts():
    x = np.random.default_rng(1).random((6, 2))
    full, _ = discounted_forward_returns(x, 0.9)
    part1, state = discounted_forward_returns(x[:3], 0.9)
    part2, _ = discounted_forward_returns(x[3:], 0.9, state)
    assert np.allclose(full, np.vstack([part1, part2]))
