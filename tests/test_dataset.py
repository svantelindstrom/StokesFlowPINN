import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dataset import FluidDataset


@pytest.fixture
def synthetic_npz_files(tmp_path):
    """Create two small synthetic .npz simulation bundles in a temporary directory."""
    H, W = 16, 32
    file_paths = []

    for i in range(2):
        mask = np.ones((H, W), dtype=np.bool_)
        mask[4:12, 10:18] = False  # Solid obstacle in the center

        velocity = np.zeros((2, H, W), dtype=np.float32)
        velocity[0] = 0.02 * (i + 1)  # ux
        velocity[1] = -0.01 * (i + 1)  # uy

        pressure = np.full((H, W), 0.33 + 0.01 * i, dtype=np.float32)

        path = tmp_path / f"mask_{i:03d}.npz"
        np.savez_compressed(path, mask=mask, velocity=velocity, pressure=pressure)
        file_paths.append(str(path))

    return file_paths, H, W


def test_dataset_length(synthetic_npz_files):
    file_paths, _, _ = synthetic_npz_files
    ds = FluidDataset(file_paths)
    assert len(ds) == len(file_paths)


def test_getitem_shapes_and_dtypes(synthetic_npz_files):
    file_paths, H, W = synthetic_npz_files
    ds = FluidDataset(file_paths)
    inputs, ux, uy, p = ds[0]

    assert inputs.shape == (4, H, W)
    assert ux.shape == (1, H, W)
    assert uy.shape == (1, H, W)
    assert p.shape == (1, H, W)

    for tensor in (inputs, ux, uy, p):
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()


def test_sdf_sign_convention(synthetic_npz_files):
    """SDF (channel 1) must be strictly positive in fluid cells and negative in solid cells."""
    file_paths, _, _ = synthetic_npz_files
    ds = FluidDataset(file_paths)
    inputs, _, _, _ = ds[0]

    mask_ch = inputs[0]
    sdf_ch = inputs[1]

    assert (sdf_ch[mask_ch == 1.0] > 0.0).all()
    assert (sdf_ch[mask_ch == 0.0] < 0.0).all()


def test_spatial_coordinate_grids(synthetic_npz_files):
    """x_grid (channel 2) and y_grid (channel 3) must span [-1, 1] along W and H."""
    file_paths, _, _ = synthetic_npz_files
    ds = FluidDataset(file_paths)
    inputs, _, _, _ = ds[0]

    x_grid = inputs[2]
    y_grid = inputs[3]

    # x_grid spans [-1, 1] across columns (dim=1)
    assert torch.isclose(x_grid[:, 0], torch.tensor(-1.0)).all()
    assert torch.isclose(x_grid[:, -1], torch.tensor(1.0)).all()

    # y_grid spans [-1, 1] across rows (dim=0)
    assert torch.isclose(y_grid[0, :], torch.tensor(-1.0)).all()
    assert torch.isclose(y_grid[-1, :], torch.tensor(1.0)).all()


def test_target_values_match_saved_npz(synthetic_npz_files):
    file_paths, _, _ = synthetic_npz_files
    ds = FluidDataset(file_paths)
    _, ux, uy, p = ds[1]

    assert torch.allclose(ux, torch.full_like(ux, 0.04))
    assert torch.allclose(uy, torch.full_like(uy, -0.02))
    assert torch.allclose(p, torch.full_like(p, 0.34))


def test_dataloader_batching(synthetic_npz_files):
    file_paths, H, W = synthetic_npz_files
    ds = FluidDataset(file_paths)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    inputs, ux, uy, p = next(iter(loader))
    assert inputs.shape == (2, 4, H, W)
    assert ux.shape == (2, 1, H, W)
    assert uy.shape == (2, 1, H, W)
    assert p.shape == (2, 1, H, W)