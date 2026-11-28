import pytest
import torch

from loss import boundary_loss, mae_loss, stokes_loss


# =====================================================================
# stokes_loss
# =====================================================================

def test_stokes_loss_constant_fields():
    """Constant velocity and pressure fields have zero derivatives and zero residual."""
    B, H, W = 2, 16, 32
    ux = torch.full((B, 1, H, W), 0.5)
    uy = torch.full((B, 1, H, W), -0.2)
    p = torch.full((B, 1, H, W), 1.3)
    pred = torch.cat([ux, uy, p], dim=1)
    mask = torch.ones((B, 1, H, W))

    loss = stokes_loss(pred, mask, dx=1.0, dy=1.0)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


@pytest.mark.parametrize("dx, dy", [(1.0, 1.0), (0.5, 0.25)])
def test_stokes_loss_analytical_poiseuille_flow(dx, dy):
    """Exact 2D Poiseuille flow must yield ~0 Stokes PDE residual on interior fluid cells."""
    H, W = 16, 32
    mu = 1.0 / 6.0

    y = torch.arange(H, dtype=torch.float32) * dy
    x = torch.arange(W, dtype=torch.float32) * dx
    Y, X = torch.meshgrid(y, x, indexing="ij")

    # Parabolic profile: ux(y) = y * (H_phys - y) -> d2(ux)/dy2 = -2.0
    H_phys = (H - 1) * dy
    ux = Y * (H_phys - Y)
    uy = torch.zeros_like(ux)
    # Momentum balance: mu * (-2.0) - dp/dx = 0 -> dp/dx = -2 * mu
    p = -2.0 * mu * X + 1.0

    pred = torch.stack([ux, uy, p], dim=0).unsqueeze(0)  # (1, 3, H, W)

    # Mask out the 1-pixel outer boundary where replicate padding alters derivatives
    mask = torch.zeros((1, 1, H, W))
    mask[:, :, 1:-1, 1:-1] = 1.0

    loss = stokes_loss(pred, mask, dx=dx, dy=dy, mu=mu)
    assert loss.item() < 1e-5


def test_stokes_loss_detects_mass_violation():
    """A diverging velocity field (dux/dx = 1) must produce a positive residual."""
    H, W = 16, 16
    x = torch.arange(W, dtype=torch.float32).view(1, 1, 1, W).expand(1, 1, H, W)
    zeros = torch.zeros((1, 1, H, W))
    pred = torch.cat([x, zeros, zeros], dim=1)

    mask = torch.zeros((1, 1, H, W))
    mask[:, :, 1:-1, 1:-1] = 1.0

    loss = stokes_loss(pred, mask, dx=1.0, dy=1.0)
    assert torch.isclose(loss, torch.tensor(1.0), atol=1e-5)


def test_stokes_loss_ignores_solid_cells():
    """Arbitrary values inside solid cells (mask == 0) must not affect the PDE loss."""
    H, W = 16, 16
    pred = torch.zeros((1, 3, H, W))
    mask = torch.zeros((1, 1, H, W))
    mask[:, :, 2:6, 2:6] = 1.0

    # Inject large noise far from the fluid region
    pred[:, :, 10:15, 10:15] = 999.0

    loss = stokes_loss(pred, mask, dx=1.0, dy=1.0)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


# =====================================================================
# boundary_loss
# =====================================================================

def test_boundary_loss_invariant_to_interior():
    """Perturbing interior pixels (columns 1:-1) must leave boundary_loss at 0."""
    B, H, W = 2, 16, 32
    true_ux = torch.zeros((B, 1, H, W))
    true_uy = torch.zeros((B, 1, H, W))
    true_p = torch.zeros((B, 1, H, W))

    pred = torch.zeros((B, 3, H, W))
    pred[:, :, :, 1:-1] = 42.0  # Perturb interior only

    loss = boundary_loss(pred, true_ux, true_uy, true_p)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_boundary_loss_inlet_and_outlet_values():
    """Verify exact L1 contributions from inlet velocity (x=0) and outlet pressure (x=-1)."""
    B, H, W = 1, 8, 16
    true_ux = torch.zeros((B, 1, H, W))
    true_uy = torch.zeros((B, 1, H, W))
    true_p = torch.zeros((B, 1, H, W))

    pred = torch.zeros((B, 3, H, W))
    pred[:, 0:1, :, 0] = 1.0   # Inlet ux error = 1.0
    pred[:, 1:2, :, 0] = 2.0   # Inlet uy error = 2.0
    pred[:, 2:3, :, -1] = 3.0  # Outlet p error = 3.0

    loss = boundary_loss(pred, true_ux, true_uy, true_p)
    assert torch.isclose(loss, torch.tensor(6.0), atol=1e-6)


# =====================================================================
# mae_loss & Gradients
# =====================================================================

def test_mae_loss_exact():
    """Verify channel-wise summed MAE arithmetic."""
    B, H, W = 2, 8, 8
    true_ux = torch.zeros((B, 1, H, W))
    true_uy = torch.zeros((B, 1, H, W))
    true_p = torch.zeros((B, 1, H, W))

    zero_pred = torch.zeros((B, 3, H, W))
    assert torch.isclose(mae_loss(zero_pred, true_ux, true_uy, true_p), torch.tensor(0.0))

    offset_pred = torch.cat([
        torch.full((B, 1, H, W), 1.0),
        torch.full((B, 1, H, W), 2.0),
        torch.full((B, 1, H, W), 3.0),
    ], dim=1)
    assert torch.isclose(mae_loss(offset_pred, true_ux, true_uy, true_p), torch.tensor(6.0))


def test_all_losses_backpropagate_cleanly():
    """All three losses must produce finite, non-None gradients on the prediction tensor."""
    B, H, W = 2, 16, 16
    pred = torch.randn((B, 3, H, W), requires_grad=True)
    mask = torch.ones((B, 1, H, W))
    true_ux = torch.randn((B, 1, H, W))
    true_uy = torch.randn((B, 1, H, W))
    true_p = torch.randn((B, 1, H, W))

    total_loss = (
        stokes_loss(pred, mask, dx=1.0, dy=1.0)
        + boundary_loss(pred, true_ux, true_uy, true_p)
        + mae_loss(pred, true_ux, true_uy, true_p)
    )
    total_loss.backward()

    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()