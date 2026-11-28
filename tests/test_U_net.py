import torch
import torch.nn.functional as F
from PINN import Net


def test_unet_output_shape():
    """Verify forward pass maps (B, 4, H, W) geometric inputs to (B, 3, H, W) flow fields."""
    model = Net(target_mean=[0.0, 0.0, 0.0], target_std=[1.0, 1.0, 1.0])
    batch_size = 2
    x = torch.zeros(batch_size, 4, 256, 128)

    output = model(x)

    expected_shape = (batch_size, 3, 256, 128)
    assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"


def test_unet_gradient_flow():
    """Verify gradients flow cleanly from L1 loss back to the first encoder layer."""
    model = Net(target_mean=[0.0, 0.0, 0.0], target_std=[1.0, 1.0, 1.0])
    x = torch.randn(1, 4, 64, 64)
    target = torch.randn(1, 3, 64, 64)

    output = model(x)

    assert output.requires_grad, "Output tensor lost its gradient tracking."

    loss = F.l1_loss(output, target)
    loss.backward()

    assert model.e11.weight.grad is not None, "Gradients did not reach the first layer."
    assert torch.isfinite(model.e11.weight.grad).all(), "Non-finite gradients detected."
    assert torch.sum(torch.abs(model.e11.weight.grad)) > 0, "Gradients are zero."


def test_unet_unnormalised_prediction():
    """Verify unnormalised_prediction rescales forward() output using registered buffers."""
    mean = [0.01, -0.02, 0.33]
    std = [0.05, 0.04, 0.10]
    model = Net(target_mean=mean, target_std=std).eval()
    x = torch.randn(2, 4, 32, 32)

    with torch.no_grad():
        norm_out = model(x)
        unnorm_out = model.unnormalised_prediction(x)

    expected = norm_out * model.target_std + model.target_mean
    assert unnorm_out.shape == (2, 3, 32, 32)
    assert torch.allclose(unnorm_out, expected, atol=1e-6)