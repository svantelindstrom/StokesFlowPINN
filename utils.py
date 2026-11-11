import torch
import numpy as np

def get_dataset_stats(train_loader):
    # Initialize accumulators for 3 channels (ux, uy, p)
    total_sum = torch.zeros(3)
    total_sum_sq = torch.zeros(3)
    total_pixels = 0
    
    # Disable gradient tracking to save memory and speed up calculation
    with torch.no_grad():
        for _, batch_ux, batch_uy, batch_p in train_loader:
            
            # Stack into a single target tensor: [Batch, 3, Height, Width]
            targets = torch.cat([batch_ux, batch_uy, batch_p], dim=1)
            
            # Sum over Batch (0), Height (2), and Width (3) axes
            # This leaves us with a 1D tensor of 3 values
            total_sum += targets.sum(dim=[0, 2, 3])
            total_sum_sq += (targets ** 2).sum(dim=[0, 2, 3])
            
            # Count the exact number of pixels/grid points processed so far
            batch_pixels = targets.shape[0] * targets.shape[2] * targets.shape[3]
            total_pixels += batch_pixels

    # Compute global mean: E[X]
    mean = total_sum / total_pixels
    
    # Compute global standard deviation using: Var = E[X^2] - (E[X])^2
    variance = (total_sum_sq / total_pixels) - (mean ** 2)
    std = torch.sqrt(variance)
    
    # Return as lists or 1D arrays so your UNet class can easily reshape them
    return mean.tolist(), std.tolist() 