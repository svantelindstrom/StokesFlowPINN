import torch
import torch.nn.functional as F
from PINN import Net

def test_unet_output_shape():
    model = Net()
    batch_size = 2
    # Input: (B, 1, 256, 128) - matching your binary mask shape
    x = torch.zeros(batch_size, 1, 256, 128) 
    
    output = model(x)
    
    # Output must be (B, 3, 256, 128) for ux, uy, and pressure
    expected_shape = (batch_size, 3, 256, 128)
    assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"

def test_unet_gradient_flow():
    model = Net()
    # Use a smaller grid for a faster unit test
    x = torch.randn(1, 1, 64, 64) 
    target = torch.randn(1, 3, 64, 64) 
    
    output = model(x)
    
    # 1. PINNs require gradients to calculate PDE residuals
    assert output.requires_grad == True, "Output tensor lost its gradient tracking."
    
    # 2. Perform a dummy backward pass using MAE loss
    loss = F.l1_loss(output, target)
    loss.backward()
    
    # 3. Verify gradients successfully propagated to the very first encoder layer
    assert model.e11.weight.grad is not None, "Gradients did not reach the first layer."
    assert torch.sum(torch.abs(model.e11.weight.grad)) > 0, "Gradients are perfectly zero."