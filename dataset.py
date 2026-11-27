import torch
from torch.utils.data import Dataset
import numpy as np
from scipy.ndimage import distance_transform_edt

class FluidDataset(Dataset):
    def __init__(self, file_paths):
        self.file_paths = file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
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