import torch
import torch.nn.functional as F

def stokes_loss(prediction, mask, dx, dy, mu=1/6, epsilon=1e-8):
    ux = prediction[:, 0:1, :, :]
    uy = prediction[:, 1:2, :, :]
    p = prediction[:, 2:3, :, :]

    device = prediction.device

    # Scale first derivatives by grid spacing (dx, dy)
    diff_x_kernel = (torch.tensor([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.5], [0.0, 0.0, 0.0]], device=device) / dx).view(1, 1, 3, 3)
    diff_y_kernel = (torch.tensor([[0.0, -0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], device=device) / dy).view(1, 1, 3, 3)

    # Scale second derivatives (Laplacian) by grid spacing squared (dx^2, dy^2)
    # This matrix mathematically resolves to your original [1, -4, 1] if dx == dy
    laplacian_kernel = torch.tensor([
        [0.0, 1.0 / (dy**2), 0.0], 
        [1.0 / (dx**2), -2.0 / (dx**2) - 2.0 / (dy**2), 1.0 / (dx**2)], 
        [0.0, 1.0 / (dy**2), 0.0]
    ], device=device).view(1, 1, 3, 3)

    # Explicitly pad the tensors with replicate mode (pads 1 pixel on left, right, top, bottom)
    ux_padded = F.pad(ux, pad=(1, 1, 1, 1), mode='replicate')
    uy_padded = F.pad(uy, pad=(1, 1, 1, 1), mode='replicate')
    p_padded = F.pad(p, pad=(1, 1, 1, 1), mode='replicate')

    # First derivatives
    dux_dx = F.conv2d(ux_padded, diff_x_kernel)
    duy_dy = F.conv2d(uy_padded, diff_y_kernel)

    dp_dx = F.conv2d(p_padded, diff_x_kernel)
    dp_dy = F.conv2d(p_padded, diff_y_kernel)

    # Second derivatives
    laplace_ux = F.conv2d(ux_padded, laplacian_kernel)
    laplace_uy = F.conv2d(uy_padded, laplacian_kernel)

    # Mass conservation:
    mass_residual = dux_dx + duy_dy

    # Momentum conservation:
    momentum_residual_x = mu * laplace_ux - dp_dx
    momentum_residual_y = mu * laplace_uy - dp_dy

    fluid_pixels = mask.sum()

    loss_mass = torch.abs(mass_residual * mask).sum() / (fluid_pixels + epsilon)
    loss_momentum_x = torch.abs(momentum_residual_x * mask).sum() / (fluid_pixels + epsilon)
    loss_momentum_y = torch.abs(momentum_residual_y * mask).sum() / (fluid_pixels + epsilon)

    stokes_loss = loss_mass + loss_momentum_x + loss_momentum_y
    
    return stokes_loss

def boundary_loss(prediction, true_ux, true_uy, true_p):
    # Extract the first column (X=0) for the Inlet
    pred_inlet_ux = prediction[:, 0:1, :, 0]
    pred_inlet_uy = prediction[:, 1:2, :, 0]
    
    true_inlet_ux = true_ux[:, 0:1, :, 0]
    true_inlet_uy = true_uy[:, 0:1, :, 0]
    
    # Extract the last column (X=-1) for Outlet Pressure
    pred_outlet_p = prediction[:, 2:3, :, -1]
    true_outlet_p = true_p[:, 0:1, :, -1]
    
    # Calculate MAE for the boundaries
    inlet_loss = F.l1_loss(pred_inlet_ux, true_inlet_ux) + F.l1_loss(pred_inlet_uy, true_inlet_uy)
    outlet_loss = F.l1_loss(pred_outlet_p, true_outlet_p)
    
    return inlet_loss + outlet_loss

def mae_loss(prediction, true_ux, true_uy, true_p):
    ux = prediction[:, 0:1, :, :]
    uy = prediction[:, 1:2, :, :]
    p = prediction[:, 2:3, :, :]

    # Standard Mean Absolute Error penalizes all regions equally
    ux_loss = torch.nn.functional.l1_loss(ux, true_ux)
    uy_loss = torch.nn.functional.l1_loss(uy, true_uy)
    p_loss = torch.nn.functional.l1_loss(p, true_p)
    
    return ux_loss + uy_loss + p_loss