import os
import glob
import time
import random
import torch
from torch.utils.data import random_split, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
from typing import Any
from matplotlib.figure import Figure

from PINN import Net
from LBM_solver import LBM_stokes_solver


# =====================================================================
# Data & Preprocessing
# =====================================================================

def get_dataset_stats(train_loader:DataLoader) -> tuple[list[float],list[float]]:
    """Compute global channel-wise mean and std for `(ux, uy, p)` over a DataLoader.    

    Args:
        train_loader: DataLoader yielding `(inputs, ux, uy, p)` batches.

    Returns:
        A 2-tuple `(mean, std)`, each a 3-element list of floats for `(ux, uy, p)`.
    """
    total_sum = torch.zeros(3)
    total_sum_sq = torch.zeros(3)
    total_pixels = 0

    with torch.no_grad():
        for _, batch_ux, batch_uy, batch_p in train_loader:
            targets = torch.cat([batch_ux, batch_uy, batch_p], dim=1)
            total_sum += targets.sum(dim=[0, 2, 3])
            total_sum_sq += (targets ** 2).sum(dim=[0, 2, 3])
            total_pixels += targets.shape[0] * targets.shape[2] * targets.shape[3]

    mean = total_sum / total_pixels
    variance = (total_sum_sq / total_pixels) - (mean ** 2)
    std = torch.sqrt(variance)

    return mean.tolist(), std.tolist()


def build_4ch_input(mask_np:np.ndarray) -> torch.Tensor:
    """Construct the 4-channel model input tensor `(mask, SDF, x_grid, y_grid)`.

    Args:
        mask_np: 2D binary float array of shape `(H, W)`, where 1 = fluid and 0 = solid.

    Returns:
        Float32 tensor of shape `(1, 4, H, W)`.
    """
    H, W = mask_np.shape
    dist_fluid = distance_transform_edt(mask_np)
    dist_solid = distance_transform_edt(1.0 - mask_np)
    sdf = (dist_fluid - dist_solid) / float(H)

    y_grid, x_grid = np.meshgrid(
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing='ij'
    )

    inputs = np.stack([mask_np, sdf, x_grid, y_grid], axis=0).astype(np.float32)
    return torch.from_numpy(inputs).unsqueeze(0)


# =====================================================================
# Model Loading & Benchmarking
# =====================================================================

def load_pinn_model(model_path: str, device: torch.device) -> Net:
    """Load a trained PINN checkpoint onto the target device in evaluation mode.

    Args:
        model_path: Path to the `.pth` checkpoint file containing `'model_state'`.
        device: Target compute device (`cpu` or `cuda`).

    Returns:
        Loaded `Net` instance in `eval()` mode.
    """
    model = Net(target_mean=[0, 0, 0], target_std=[1, 1, 1]).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model


def _warmup_model(model: Net, sample_mask: np.ndarray, device: torch.device, steps: int = 5) -> None:
    """Run dummy forward passes so CUDA/CPU timing is accurate."""
    dummy_input = build_4ch_input(sample_mask).to(device)
    with torch.no_grad():
        for _ in range(steps):
            _ = model.unnormalised_prediction(dummy_input)
    if device.type == 'cuda':
        torch.cuda.synchronize()


def evaluate_single_geometry(model: Net, npz_filepath: str, mask_dir: str, device: torch.device, lbm_iters:int = 4000) -> dict[str, Any]:
    """Benchmark PINN vs LBM on a single geometry and compute error metrics.

    Args:
        model: Trained `Net` instance in eval mode.
        npz_filepath: Path to the ground-truth `.npz` simulation bundle.
        mask_dir: Directory containing the corresponding `.npy` mask file.
        device: Compute device used for PINN inference.
        lbm_iters: Number of iterations for the timed LBM reference solve.

    Returns:
        Dictionary containing geometry name, scalar metrics (`mae`, `mdape`,
        `pinn_ms`, `lbm_s`, `speedup`), and 2D arrays (`pred_mag`, `true_mag`,
        `abs_error`, `pct_error`).
    """
    name = os.path.splitext(os.path.basename(npz_filepath))[0]
    data = np.load(npz_filepath)
    mask_np = data['mask'].astype(np.float32)

    # Timed PINN inference (includes 4-channel SDF preprocessing)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        input_tensor = build_4ch_input(mask_np).to(device)
        mask_tensor = input_tensor[:, 0:1, :, :]
        pred = model.unnormalised_prediction(input_tensor) * mask_tensor

    if device.type == 'cuda':
        torch.cuda.synchronize()
    pinn_ms = (time.perf_counter() - t0) * 1000.0

    # Timed LBM solve
    mask_filepath = os.path.join(mask_dir, f"{name}.npy")
    t_lbm_0 = time.perf_counter()
    LBM_stokes_solver(mask_filepath, max_iters=lbm_iters, save=False)
    lbm_s = time.perf_counter() - t_lbm_0

    speedup = (lbm_s * 1000.0) / pinn_ms

    # Velocity magnitudes & error metrics
    ux = np.transpose(pred[0, 0, :, :].cpu().numpy())
    uy = np.transpose(pred[0, 1, :, :].cpu().numpy())

    true_u = data['velocity']
    true_ux = np.transpose(true_u[0, :, :])
    true_uy = np.transpose(true_u[1, :, :])

    pred_mag = np.sqrt(ux**2 + uy**2)
    true_mag = np.sqrt(true_ux**2 + true_uy**2)
    abs_error = np.abs(pred_mag - true_mag)

    valid_fluid = true_mag > 1e-5
    pct_error = (abs_error[valid_fluid] / true_mag[valid_fluid]) * 100.0

    return {
        'name': name,
        'mae': abs_error.mean(),
        'mdape': np.median(pct_error),
        'pinn_ms': pinn_ms,
        'lbm_s': lbm_s,
        'speedup': speedup,
        'pred_mag': pred_mag,
        'true_mag': true_mag,
        'abs_error': abs_error,
        'pct_error': pct_error
    }


def evaluate_model(
    model_path: str ='./saved_models/final_model.pth',
    data_dir: str ='./velocity_fields',
    mask_dir: str ='./masks',
    output_dir: str ='./eval_plots',
    num_plots: int =3,
    lbm_iters: int =4000,
    split_sizes: tuple[int,int,int] = (80, 10, 10),
    seed: int =123,
    verbose: bool =True
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run the full test-set benchmark, print a summary, save top plots, and return metrics.

    Args:
        model_path: Path to the trained `.pth` model checkpoint.
        data_dir: Directory containing `.npz` simulation bundles.
        mask_dir: Directory containing `.npy` obstacle masks for LBM timing.
        output_dir: Directory where comparison plots are saved.
        num_plots: Number of lowest-MdAPE test geometries to plot (0 to skip).
        lbm_iters: Number of LBM iterations per timed reference solve.
        split_sizes: Number of samples for `(train, validation, test)`.
        seed: Random seed matching the training split to isolate unseen test files.
        verbose: If True, prints per-geometry progress and the summary table.

    Returns:
        A 2-tuple `(results, summary)` where `results` is a list of per-geometry
        result dicts sorted by MdAPE and `summary` holds aggregate metrics.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    all_files = glob.glob(os.path.join(data_dir, '*.npz'))
    seed_generator = torch.Generator().manual_seed(seed)
    _, _, test_files = random_split(all_files, list(split_sizes), generator=seed_generator)

    model = load_pinn_model(model_path, device)
    sample_mask = np.load(test_files[0])['mask'].astype(np.float32)
    _warmup_model(model, sample_mask, device)

    if verbose:
        print(f"Benchmarking PINN ({device}) vs LBM ({lbm_iters} iters) on {len(test_files)} unseen masks...\n")

    results = []
    with torch.no_grad():
        for idx, filepath in enumerate(test_files, 1):
            res = evaluate_single_geometry(model, filepath, mask_dir, device, lbm_iters=lbm_iters)
            results.append(res)

            if verbose:
                print(
                    f"  [{idx:02d}/{len(test_files)}] {res['name']:<10} | "
                    f"PINN: {res['pinn_ms']:6.2f} ms | LBM: {res['lbm_s']:6.2f} s | "
                    f"Speedup: {res['speedup']:,.0f}x"
                )

    overall_mae = np.concatenate([r['abs_error'].ravel() for r in results]).mean()
    overall_mdape = np.median(np.concatenate([r['pct_error'] for r in results]))
    avg_pinn_ms = np.mean([r['pinn_ms'] for r in results])
    avg_lbm_s = np.mean([r['lbm_s'] for r in results])

    summary = {
        'overall_mae': overall_mae,
        'overall_mdape': overall_mdape,
        'avg_pinn_ms': avg_pinn_ms,
        'avg_lbm_s': avg_lbm_s,
        'overall_speedup': (avg_lbm_s * 1000.0) / avg_pinn_ms
    }

    results.sort(key=lambda r: r['mdape'])

    if verbose:
        print_benchmark_summary(results, summary, device)

    if num_plots > 0:
        if verbose:
            print(f"\nSaving top {num_plots} test-set plots to '{output_dir}/':")
        for r in results[:num_plots]:
            saved_path = save_comparison_plot(r, output_dir)
            if verbose:
                print(f"  Saved: {saved_path}")

    return results, summary


# =====================================================================
# Reporting & Visualization
# =====================================================================

def print_benchmark_summary(results: list[dict[str, Any]], summary: dict[str, float], device: torch.device) -> None:
    """Print a formatted table of per-geometry and aggregate benchmark metrics.

    Args:
        results: List of per-geometry result dicts from `evaluate_single_geometry`.
        summary: Aggregate metrics dict (`overall_mae`, `overall_mdape`, etc.).
        device: Compute device used during benchmarking.
    """
    print("\n" + "=" * 82)
    print(f"TEST SET BENCHMARK ({len(results)} unseen geometries | Device: {device})")
    print("=" * 82)
    print(f"  {'Mask':<12} | {'MAE':<8} | {'MdAPE':>7} | {'PINN (ms)':>9} | {'LBM (s)':>8} | {'Speedup':>10}")
    print("-" * 82)
    for r in results:
        print(
            f"  {r['name']:<12} | {r['mae']:.6f} | {r['mdape']:6.2f}% | "
            f"{r['pinn_ms']:9.2f} | {r['lbm_s']:8.2f} | {r['speedup']:9,.0f}x"
        )
    print("-" * 82)
    print(f"  OVERALL MAE            : {summary['overall_mae']:.6f}")
    print(f"  OVERALL MEDIAN APE     : {summary['overall_mdape']:.2f}%")
    print(f"  AVG PINN TIME (E2E)    : {summary['avg_pinn_ms']:.2f} ms / geometry")
    print(f"  AVG LBM SOLVE TIME     : {summary['avg_lbm_s']:.2f} s / geometry")
    print(f"  AVERAGE SPEEDUP        : {summary['overall_speedup']:,.0f}x faster than LBM")
    print("=" * 82)


def save_comparison_plot(result: dict[str,Any], output_dir: str) -> str:
    """Save a 3-panel velocity comparison plot (Prediction, Ground Truth, Absolute Error).

    Args:
        result: Single-geometry result dict from `evaluate_single_geometry`.
        output_dir: Directory where the PNG figure will be saved.

    Returns:
        File path of the saved PNG image.
    """
    fig, axes = plt.subplots(1, 3, figsize=(22, 5))
    name = result['name']

    im1 = axes[0].imshow(result['pred_mag'], cmap='viridis', origin='lower')
    axes[0].set_title(f'Predicted Velocity ({name})')
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    fig.colorbar(im1, ax=axes[0], label='Velocity Magnitude', fraction=0.025, pad=0.04)

    im2 = axes[1].imshow(result['true_mag'], cmap='viridis', origin='lower')
    axes[1].set_title(f'True Velocity ({name})')
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    fig.colorbar(im2, ax=axes[1], label='Velocity Magnitude', fraction=0.025, pad=0.04)

    im3 = axes[2].imshow(result['abs_error'], cmap='inferno', origin='lower')
    axes[2].set_title(f"Absolute Error (MAE: {result['mae']:.6f} | MdAPE: {result['mdape']:.2f}%)")
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    fig.colorbar(im3, ax=axes[2], label='Absolute Error', fraction=0.025, pad=0.04)

    plt.tight_layout(w_pad=4.0)
    save_path = os.path.join(output_dir, f"eval_{name}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return save_path


def plot_flow_and_pressure(
    model_path: str = './saved_models/final_model.pth',
    mask_no: int | None = None,
    data_dir: str = './velocity_fields',
    save_path: str | None = None,
    split_sizes: tuple[int, int, int] = (80, 10, 10),
    seed: int = 123,
    show: bool = True
) -> Figure:
    """Plot a 2x3 comparison of ground truth, PINN prediction, and error for velocity & pressure.

    Args:
        model_path: Path to the trained `.pth` model checkpoint.
        mask_no: Specific mask index to plot; if None, picks a random unseen test mask.
        data_dir: Directory containing `.npz` simulation bundles.
        save_path: Optional file path to save the figure as an image.
        split_sizes: Number of samples for `(train, validation, test)`.
        seed: Random seed matching the training split when sampling an unseen test mask.
        show: If True, displays the figure interactively; otherwise closes it after creation.

    Returns:
        The generated Matplotlib `Figure` object.
    """
    device = torch.device('cpu')
    model = load_pinn_model(model_path, device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Select either a specific mask or a random unseen test geometry
    if mask_no is None:
        all_files = glob.glob(os.path.join(data_dir, '*.npz'))
        seed_generator = torch.Generator().manual_seed(seed)
        _, _, test_files = random_split(all_files, list(split_sizes), generator=seed_generator)

        mask_filepath = test_files[random.randint(0, len(test_files) - 1)]
        mask_label = os.path.splitext(os.path.basename(mask_filepath))[0] + " (Test)"
    else:
        mask_filepath = os.path.join(data_dir, f"mask_{mask_no:03d}.npz")
        mask_label = f"Mask {mask_no:03d}"

    true_data = np.load(mask_filepath)
    mask_np = true_data['mask'].astype(np.float32)

    input_tensor = build_4ch_input(mask_np).to(device)
    mask_tensor = input_tensor[:, 0:1, :, :]

    with torch.no_grad():
        prediction = model.unnormalised_prediction(input_tensor) * mask_tensor

    # Extract velocity and pressure channels (transposed for plotting)
    fluid_mask = np.transpose(mask_np) > 0.5

    pred_ux = np.transpose(prediction[0, 0, :, :].numpy())
    pred_uy = np.transpose(prediction[0, 1, :, :].numpy())
    pred_p = np.transpose(prediction[0, 2, :, :].numpy())

    true_u = true_data['velocity']
    true_ux = np.transpose(true_u[0, :, :])
    true_uy = np.transpose(true_u[1, :, :])
    true_p = np.transpose(true_data['pressure'].squeeze()) * fluid_mask

    # Magnitudes & errors
    pred_vel = np.sqrt(pred_ux**2 + pred_uy**2)
    true_vel = np.sqrt(true_ux**2 + true_uy**2)
    vel_err = np.abs(pred_vel - true_vel)
    p_err = np.abs(pred_p - true_p) * fluid_mask

    valid_fluid = true_vel > 1e-5
    vel_mdape = np.median((vel_err[valid_fluid] / true_vel[valid_fluid]) * 100.0)
    vel_mae = vel_err.mean()
    p_mae = p_err[fluid_mask].mean()

    print(f"{mask_label} | Vel MAE: {vel_mae:.6f} (MdAPE: {vel_mdape:.2f}%) | Pressure MAE: {p_mae:.6f}")

    # Mask solid region as NaN for clean pressure visualization
    true_p_plot = np.where(fluid_mask, true_p, np.nan)
    pred_p_plot = np.where(fluid_mask, pred_p, np.nan)
    p_err_plot = np.where(fluid_mask, p_err, np.nan)

    cmap_p = plt.cm.coolwarm.copy()
    cmap_p.set_bad(color='#1a1a1a')
    cmap_err = plt.cm.inferno.copy()
    cmap_err.set_bad(color='#000000')

    vel_vmin, vel_vmax = 0.0, max(true_vel.max(), pred_vel.max())
    p_vmin = min(np.nanmin(true_p_plot), np.nanmin(pred_p_plot))
    p_vmax = max(np.nanmax(true_p_plot), np.nanmax(pred_p_plot))

    fig, axes = plt.subplots(2, 3, figsize=(15, 6), constrained_layout=True)
    fig.suptitle(f"2D Stokes Flow Surrogate Comparison — {mask_label}", fontsize=14, fontweight='bold')

    # Row 0: Velocity Magnitude
    im_v0 = axes[0, 0].imshow(true_vel, cmap='viridis', origin='lower', vmin=vel_vmin, vmax=vel_vmax)
    im_v1 = axes[0, 1].imshow(pred_vel, cmap='viridis', origin='lower', vmin=vel_vmin, vmax=vel_vmax)
    im_v2 = axes[0, 2].imshow(vel_err, cmap='inferno', origin='lower')

    axes[0, 0].set_title("Ground Truth (LBM)", fontsize=12)
    axes[0, 1].set_title("PINN U-Net Prediction", fontsize=12)
    axes[0, 2].set_title(f"Absolute Error (MAE: {vel_mae:.6f} | MdAPE: {vel_mdape:.2f}%)", fontsize=11)
    axes[0, 0].set_ylabel(r"Velocity Magnitude $|\mathbf{u}|$", fontsize=11, fontweight='bold')

    fig.colorbar(im_v1, ax=axes[0, :2], location='right', fraction=0.025, pad=0.02, label=r"$|\mathbf{u}|$")
    fig.colorbar(im_v2, ax=axes[0, 2], location='right', fraction=0.046, pad=0.04, label="Abs. Error")

    # Row 1: Pressure
    im_p0 = axes[1, 0].imshow(true_p_plot, cmap=cmap_p, origin='lower', vmin=p_vmin, vmax=p_vmax)
    im_p1 = axes[1, 1].imshow(pred_p_plot, cmap=cmap_p, origin='lower', vmin=p_vmin, vmax=p_vmax)
    im_p2 = axes[1, 2].imshow(p_err_plot, cmap=cmap_err, origin='lower')

    axes[1, 2].set_title(f"Absolute Error (Fluid MAE: {p_mae:.6f})", fontsize=11)
    axes[1, 0].set_ylabel("Pressure $p$", fontsize=11, fontweight='bold')

    fig.colorbar(im_p1, ax=axes[1, :2], location='right', fraction=0.025, pad=0.02, label="$p$")
    fig.colorbar(im_p2, ax=axes[1, 2], location='right', fraction=0.046, pad=0.04, label="Abs. Error")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig