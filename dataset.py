import torch
from torch.utils.data import Dataset
import numpy as np

class FluidDataset(Dataset):
    def __init__(self,file_paths):
        self.file_paths = file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        with np.load(self.file_paths[index]) as data:

            mask = torch.tensor(data['mask'],dtype=torch.float32)
            mask = mask.unsqueeze(0)

            u = torch.from_numpy(data['velocity'])
            ux = u[0:1,:,:]
            uy = u[1:2,:,:]
            p = torch.from_numpy(data['pressure'])
            p = p.unsqueeze(0)

        return mask, ux, uy, p