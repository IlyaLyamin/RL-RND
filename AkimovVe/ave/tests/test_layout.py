"""Регрессия: RNDModule должен правильно читать реальные наблюдения MiniGrid (HWC)."""

import numpy as np
import torch

from AkimovVe.ave.src.rnd import RNDModule


def test_hwc_minigrid_shape_is_detected_as_channels_last():
    rnd = RNDModule(obs_shape=(7, 7, 3), feature_dim=16)
    assert rnd.channels_last is True
    assert rnd.obs_shape == (3, 7, 7)  # внутри всегда CHW


def test_chw_shape_is_not_transposed():
    rnd = RNDModule(obs_shape=(3, 7, 7), feature_dim=16)
    assert rnd.channels_last is False
    assert rnd.obs_shape == (3, 7, 7)


def test_hwc_and_chw_inputs_give_identical_target_features():
    hwc = np.random.default_rng(0).integers(0, 10, size=(7, 7, 3)).astype(np.float32)
    chw = np.transpose(hwc, (2, 0, 1))

    torch.manual_seed(0)
    a = RNDModule(obs_shape=(7, 7, 3), feature_dim=16, channels_last=True)
    torch.manual_seed(0)
    b = RNDModule(obs_shape=(3, 7, 7), feature_dim=16, channels_last=False)

    xa = torch.as_tensor(a._to_chw_np(hwc).astype(np.float32))[None]
    xb = torch.as_tensor(b._to_chw_np(chw).astype(np.float32))[None]
    assert torch.equal(xa, xb)  # одна и та же картинка в CHW
    with torch.no_grad():
        assert torch.allclose(a.target(xa), b.target(xb))
