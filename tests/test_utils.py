import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless test runs

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from PINN import Net
from dataset import FluidDataset
from utils import (
    build_4ch_input,
    evaluate_single_geometry,
    get_dataset_stats,
    load_pinn_model,
    save_comparison_plot,
)


# =====================================================================
# Data & Preprocessing
# =====================================================================

def test_get_dataset_stats_exact():
    """Verify exact global channel-wise mean and std across batches."""
    # Sample 0: ux=0, uy=2, p=10 | Sample 1: ux=2, uy=6, p=10
    # Expected means: [1.0, 4.0, 10.0] | Expected stds: [1.0, 2.0, 0.0]
    H, W = 8, 8
    dummy_in = torch.zeros((2, 4, H, W))
    ux = torch.stack([torch.full((1, H, W), 0.0), torch.full((1, H, W), 2.0)])
    uy = torch.stack([torch.full((1, H, W), 2.0), torch.full((1, H, W), 6.0)])
    p = torch.stack([torch.full((1, H, W), 10.0), torch.full((1, H, W), 10.0)])

    loader = DataLoader(TensorDataset(dummy_in, ux, uy, p), batch_size=1)
    mean, std = get_dataset_stats(loader)

    assert np.allclose(mean, [1.0, 4.0, 10.0], atol=1e-6)
    assert np.allclose(std, [1.0, 2.0, 0.0], atol=1e-6)


def test_build_4ch_input_parity_with_dataset(tmp_path):
    """Inference preprocessing (build_4ch_input) must match FluidDataset.__getitem__ exactly."""
    H, W = 16, 32
    mask = np.ones((H, W), dtype=np.float32)
    mask[4:12, 8:16] = 0.0

    npz_path = tmp_path / "mask_000.npz"
    np.savez_compressed(
        npz_path,
        mask=mask.astype(np.bool_),
        velocity=np.zeros((2, H, W), dtype=np.float32),
        pressure=np.zeros((H, W), dtype=np.float32),
    )

    ds_input, _, _, _ = FluidDataset([str(npz_path)])[0]
    util_input = build_4ch_input(mask)

    assert util_input.shape == (1, 4, H, W)
    assert util_input.dtype == torch.float32
    assert torch.allclose(util_input[0], ds_input, atol=1e-6)


# =====================================================================
# Model Loading & Evaluation
# =====================================================================

def test_load_pinn_model(tmp_path):
    """load_pinn_model must restore weights, normalization buffers, and set eval mode."""
    device = torch.device("cpu")
    original = Net(target_mean=[0.1, -0.2, 0.33], target_std=[0.05, 0.02, 0.01])

    ckpt_path = tmp_path / "model.pth"
    torch.save({"model_state": original.state_dict()}, ckpt_path)

    loaded = load_pinn_model(str(ckpt_path), device)

    assert not loaded.training
    for (k1, v1), (k2, v2) in zip(original.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2
        assert torch.allclose(v1, v2)


def test_evaluate_single_geometry_and_plot(tmp_path):
    """Run a fast 2-iteration benchmark on a tiny 16x16 geometry and verify plot export."""
    H, W = 16, 16
    device = torch.device("cpu")
    model = Net(target_mean=[0.0, 0.0, 0.33], target_std=[0.01, 0.01, 0.01]).eval()

    mask = np.ones((H, W), dtype=np.int64)
    mask[6:10, 6:10] = 0

    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    np.save(mask_dir / "mask_000.npy", mask)

    npz_path = tmp_path / "mask_000.npz"
    vel = np.full((2, H, W), 0.01, dtype=np.float32)
    vel[:, mask == 0] = 0.0
    np.savez_compressed(
        npz_path,
        mask=mask.astype(np.bool_),
        velocity=vel,
        pressure=np.full((H, W), 0.33, dtype=np.float32),
    )

    result = evaluate_single_geometry(
        model=model,
        npz_filepath=str(npz_path),
        mask_dir=str(mask_dir),
        device=device,
        lbm_iters=2,
    )

    expected_keys = {
        "name", "mae", "mdape", "pinn_ms", "lbm_s",
        "speedup", "pred_mag", "true_mag", "abs_error", "pct_error"
    }
    assert expected_keys.issubset(result.keys())
    assert result["name"] == "mask_000"
    assert result["pinn_ms"] > 0.0
    assert result["lbm_s"] > 0.0
    assert np.isfinite(result["mae"])

    out_dir = tmp_path / "plots"
    out_dir.mkdir()
    saved_path = save_comparison_plot(result, str(out_dir))
    assert os.path.isfile(saved_path)