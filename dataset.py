import torch
from torch.utils.data import Dataset
import numpy as np
from scipy.ndimage import distance_transform_edt

class FluidDataset(Dataset):
    """PyTorch Dataset for 2D Stokes flow geometries and LBM ground-truth fields."""
    def __init__(self, file_paths: list[str]) -> None:
        """Initialize the dataset with paths to `.npz` simulation bundles.

        Args:
            file_paths: List of file paths to `.npz` files containing
                `mask`, `velocity`, and `pressure` arrays.
        """
        self.file_paths = file_paths

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load a geometry and build its 4-channel input tensor and target fields.

        Args:
            index: Sample index into `file_paths`.

        Returns:
            A 4-tuple of float32 tensors `(inputs, ux, uy, p)`:
                - inputs: Shape `(4, H, W)` containing `(mask, normalized SDF, x_grid, y_grid)`.
                - ux: Horizontal velocity component of shape `(1, H, W)`.
                - uy: Vertical velocity component of shape `(1, H, W)`.
                - p: Pressure field of shape `(1, H, W)`.
        """
        with np.load(self.file_paths[index]) as data:
            mask_np = data['mask'].astype(np.float32)
            H, W = mask_np.shape

            # Signed Distance Function (positive in fluid, negative in solid)
            dist_fluid = distance_transform_edt(mask_np)
            dist_solid = distance_transform_edt(1.0 - mask_np)
            sdf = (dist_fluid - dist_solid) / float(H)

            # Normalized spatial coordinate grids [-1, 1]
            y_grid, x_grid = np.meshgrid(
                np.linspace(-1.0, 1.0, H),
                np.linspace(-1.0, 1.0, W),
                indexing='ij'
            )

            # Stack into 4 channels: [4, H, W]
            inputs = np.stack([mask_np, sdf, x_grid, y_grid], axis=0).astype(np.float32)
            inputs = torch.from_numpy(inputs)

            u = torch.from_numpy(data['velocity']).float()
            ux = u[0:1, :, :]
            uy = u[1:2, :, :]
            p = torch.from_numpy(data['pressure']).float().unsqueeze(0)

        return inputs, ux, uy, p