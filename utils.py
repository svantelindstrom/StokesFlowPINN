import os
import json
import gc
import platform
import glob
import time
import random
import torch
from torch.utils.data import random_split, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt,binary_erosion
from loss import stokes_loss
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

import gc
import platform


def _median_and_iqr(samples: list[float]) -> tuple[float, float]:
    """Return `(median, IQR)` for a list of timing measurements."""
    arr = np.asarray(samples, dtype=np.float64)
    median = float(np.median(arr))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    return median, iqr


def evaluate_single_geometry(
    model: Net,
    npz_filepath: str,
    mask_dir: str,
    device: torch.device,
    lbm_iters: int = 4000,
    pinn_runs: int = 50,
    lbm_runs: int = 3
) -> dict[str, Any]:
    """Benchmark PINN (E2E & pure inference) vs LBM on a single geometry with repeated runs.

    Args:
        model: Trained `Net` instance in eval mode.
        npz_filepath: Path to the ground-truth `.npz` simulation bundle.
        mask_dir: Directory containing the corresponding `.npy` mask file.
        device: Compute device used for PINN inference (`cpu` or `cuda`).
        lbm_iters: Number of iterations for the timed LBM reference solve.
        pinn_runs: Number of repeated PINN timing passes for median/IQR calculation.
        lbm_runs: Number of repeated LBM timing passes for median/IQR calculation.

    Returns:
        Dictionary containing geometry name, accuracy metrics, median/IQR timings,
        speedups, and 2D arrays for plotting.
    """
    name = os.path.splitext(os.path.basename(npz_filepath))[0]
    data = np.load(npz_filepath)
    mask_np = data['mask'].astype(np.float32)

    gc.collect()

    # 1. Timed Pure Model Inference (forward pass only)
    input_tensor = build_4ch_input(mask_np).to(device)
    mask_tensor = input_tensor[:, 0:1, :, :]
    infer_times_ms: list[float] = []

    with torch.no_grad():
        if device.type == 'cuda':
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            for _ in range(pinn_runs):
                start_event.record()
                pred = model.unnormalised_prediction(input_tensor) * mask_tensor
                end_event.record()
                torch.cuda.synchronize()
                infer_times_ms.append(start_event.elapsed_time(end_event))
        else:
            for _ in range(pinn_runs):
                t0 = time.perf_counter()
                pred = model.unnormalised_prediction(input_tensor) * mask_tensor
                infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Timed End-to-End (E2E) Latency (SDF prep + host->device + forward + device->host)
    e2e_times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(pinn_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            inp = build_4ch_input(mask_np).to(device)
            m_t = inp[:, 0:1, :, :]
            out = model.unnormalised_prediction(inp) * m_t
            _ = out.cpu().numpy()

            if device.type == 'cuda':
                torch.cuda.synchronize()
            e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Timed LBM Reference Solve
    mask_filepath = os.path.join(mask_dir, f"{name}.npy")
    lbm_times_s: list[float] = []
    for _ in range(lbm_runs):
        t0 = time.perf_counter()
        LBM_stokes_solver(mask_filepath, max_iters=lbm_iters, save=False)
        lbm_times_s.append(time.perf_counter() - t0)

    infer_med_ms, infer_iqr_ms = _median_and_iqr(infer_times_ms)
    e2e_med_ms, e2e_iqr_ms = _median_and_iqr(e2e_times_ms)
    lbm_med_s, lbm_iqr_s = _median_and_iqr(lbm_times_s)

    speedup_e2e = (lbm_med_s * 1000.0) / e2e_med_ms
    speedup_infer = (lbm_med_s * 1000.0) / infer_med_ms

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
        'pinn_e2e_med_ms': e2e_med_ms,
        'pinn_e2e_iqr_ms': e2e_iqr_ms,
        'pinn_infer_med_ms': infer_med_ms,
        'pinn_infer_iqr_ms': infer_iqr_ms,
        'lbm_med_s': lbm_med_s,
        'lbm_iqr_s': lbm_iqr_s,
        'speedup_e2e': speedup_e2e,
        'speedup_infer': speedup_infer,
        'e2e_samples_ms': e2e_times_ms,
        'infer_samples_ms': infer_times_ms,
        'lbm_samples_s': lbm_times_s,
        'pred_mag': pred_mag,
        'true_mag': true_mag,
        'abs_error': abs_error,
        'pct_error': pct_error
    }


def evaluate_model(
    model_path: str = './saved_models/final_model.pth',
    data_dir: str = './velocity_fields',
    mask_dir: str = './masks',
    output_dir: str = './eval_plots',
    num_plots: int = 3,
    lbm_iters: int = 4000,
    pinn_runs: int = 50,
    lbm_runs: int = 3,
    split_sizes: tuple[int, int, int] = (80, 10, 10),
    seed: int = 123,
    device: torch.device | None = None,
    verbose: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the full test-set benchmark with repeated timing passes and hardware reporting."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    all_files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
    seed_generator = torch.Generator().manual_seed(seed)
    _, _, test_files = random_split(all_files, list(split_sizes), generator=seed_generator)

    model = load_pinn_model(model_path, device)
    sample_mask = np.load(test_files[0])['mask'].astype(np.float32)
    _warmup_model(model, sample_mask, device, steps=10)

    if verbose:
        print(
            f"Benchmarking PINN ({device}, {pinn_runs} runs/mask) vs "
            f"LBM ({lbm_iters} iters, {lbm_runs} runs/mask) on {len(test_files)} unseen masks...\n"
        )

    results = []
    with torch.no_grad():
        for idx, filepath in enumerate(test_files, 1):
            res = evaluate_single_geometry(
                model, filepath, mask_dir, device,
                lbm_iters=lbm_iters, pinn_runs=pinn_runs, lbm_runs=lbm_runs
            )
            results.append(res)

            if verbose:
                print(
                    f"  [{idx:02d}/{len(test_files)}] {res['name']:<10} | "
                    f"E2E: {res['pinn_e2e_med_ms']:6.2f} ms | "
                    f"Infer: {res['pinn_infer_med_ms']:5.2f} ms | "
                    f"LBM: {res['lbm_med_s']:6.2f} s | "
                    f"Speedup (E2E): {res['speedup_e2e']:,.0f}x"
                )

    overall_mae = float(np.concatenate([r['abs_error'].ravel() for r in results]).mean())
    overall_mdape = float(np.median(np.concatenate([r['pct_error'] for r in results])))

    all_e2e = [t for r in results for t in r['e2e_samples_ms']]
    all_infer = [t for r in results for t in r['infer_samples_ms']]
    all_lbm = [t for r in results for t in r['lbm_samples_s']]

    e2e_med_ms, e2e_iqr_ms = _median_and_iqr(all_e2e)
    infer_med_ms, infer_iqr_ms = _median_and_iqr(all_infer)
    lbm_med_s, lbm_iqr_s = _median_and_iqr(all_lbm)

    hw_name = (
        torch.cuda.get_device_name(0)
        if device.type == 'cuda'
        else (platform.processor() or platform.machine())
    )

    summary = {
        'hardware': hw_name,
        'overall_mae': overall_mae,
        'overall_mdape': overall_mdape,
        'e2e_med_ms': e2e_med_ms,
        'e2e_iqr_ms': e2e_iqr_ms,
        'infer_med_ms': infer_med_ms,
        'infer_iqr_ms': infer_iqr_ms,
        'lbm_med_s': lbm_med_s,
        'lbm_iqr_s': lbm_iqr_s,
        'overall_speedup_e2e': (lbm_med_s * 1000.0) / e2e_med_ms,
        'overall_speedup_infer': (lbm_med_s * 1000.0) / infer_med_ms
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


def print_benchmark_summary(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    device: torch.device
) -> None:
    """Print a formatted table of per-geometry and aggregate benchmark metrics."""
    print("\n" + "=" * 98)
    print(f"TEST SET BENCHMARK ({len(results)} unseen geometries | Device: {device} — {summary['hardware']})")
    print("=" * 98)
    print(
        f"  {'Mask':<10} | {'MAE':<8} | {'MdAPE':>7} | "
        f"{'E2E (ms)':>10} | {'Infer (ms)':>10} | {'LBM (s)':>8} | {'Speedup (E2E)':>13}"
    )
    print("-" * 98)
    for r in results:
        print(
            f"  {r['name']:<10} | {r['mae']:.6f} | {r['mdape']:6.2f}% | "
            f"{r['pinn_e2e_med_ms']:10.2f} | {r['pinn_infer_med_ms']:10.2f} | "
            f"{r['lbm_med_s']:8.2f} | {r['speedup_e2e']:12,.0f}x"
        )
    print("-" * 98)
    print(f"  OVERALL MAE              : {summary['overall_mae']:.6f}")
    print(f"  OVERALL MEDIAN APE       : {summary['overall_mdape']:.2f}%")
    print(f"  PINN E2E (Med ± IQR)     : {summary['e2e_med_ms']:.2f} ms (IQR: {summary['e2e_iqr_ms']:.2f} ms)")
    print(f"  PINN INFER (Med ± IQR)   : {summary['infer_med_ms']:.2f} ms (IQR: {summary['infer_iqr_ms']:.2f} ms)")
    print(f"  LBM SOLVE (Med ± IQR)    : {summary['lbm_med_s']:.2f} s (IQR: {summary['lbm_iqr_s']:.2f} s)")
    print(f"  SPEEDUP (END-TO-END)     : {summary['overall_speedup_e2e']:,.0f}x faster than LBM")
    print(f"  SPEEDUP (PURE INFERENCE) : {summary['overall_speedup_infer']:,.0f}x faster than LBM")
    print("=" * 98)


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
        all_files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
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

def plot_training_history(
    warmup_json_path: str,
    finetune_json_path: str,
    save_path: str | None = None
) -> None:
    """Plot combined Phase 1 (warmup) and Phase 2 (PDE fine-tuning) loss histories on a log scale.

    Args:
        warmup_json_path: Path to the Phase 1 warmup `.json` loss history file.
        finetune_json_path: Path to the Phase 2 PDE fine-tuning `.json` loss history file.
        save_path: Optional file path to save the figure (e.g., `'./loss_history.png'`).
    """
    with open(warmup_json_path, 'r') as f:
        warmup_hist = json.load(f)

    with open(finetune_json_path, 'r') as f:
        finetune_hist = json.load(f)

    keys = ['val_mae', 'train_total', 'train_mae', 'train_pde', 'train_bc']
    combined = {k: warmup_hist[k] + finetune_hist[k] for k in keys}

    warmup_epochs = len(warmup_hist['val_mae'])
    total_epochs = len(combined['val_mae'])
    epochs = range(1, total_epochs + 1)

    fig, ax = plt.subplots(figsize=(11, 6))

    # Plot all 5 loss curves
    ax.plot(epochs, combined['val_mae'], label='Validation MAE', color='#d62728', linewidth=2.0)
    ax.plot(epochs, combined['train_total'], label='Train Total Loss', color='#1f77b4', linewidth=1.6)
    ax.plot(epochs, combined['train_mae'], label='Train MAE', color='#2ca02c', linestyle='--', linewidth=1.5)
    ax.plot(epochs, combined['train_pde'], label='Train PDE Residual', color='#9467bd', linestyle='-.', linewidth=1.5)
    ax.plot(epochs, combined['train_bc'], label='Train BC Loss', color='#ff7f0e', linestyle=':', linewidth=1.5)

    # Mark where PDE loss is activated
    ax.axvline(
        x=warmup_epochs,
        color='black',
        linestyle='--',
        linewidth=1.5,
        label=f'PDE Term Activated (Epoch {warmup_epochs})'
    )

    # Light background shading for Phase 1 vs Phase 2
    ax.axvspan(1, warmup_epochs, color='gray', alpha=0.07)
    ax.axvspan(warmup_epochs, total_epochs, color='purple', alpha=0.05)

    ax.set_yscale('log')
    ax.set_xlim(1, total_epochs)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (Log Scale)', fontsize=12)
    ax.set_title('PINN U-Net Training & Validation Loss History', fontsize=14, fontweight='bold')
    ax.grid(True, which='both', linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', frameon=True)

    plt.tight_layout()

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved loss history plot to: {save_path}")

    plt.show()

def _compute_divergence_map(
ux: np.ndarray,
uy: np.ndarray,
fluid_mask: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute |div(u)| using central differences on (ny, nx) arrays with an eroded fluid mask."""
    dux_dx = (ux[1:-1, 2:] - ux[1:-1, :-2]) * 0.5
    duy_dy = (uy[2:, 1:-1] - uy[:-2, 1:-1]) * 0.5

    div_map = np.full_like(ux, np.nan, dtype=np.float32)
    div_interior = np.abs(dux_dx + duy_dy)

    # Erode by 1 pixel so solid-boundary stencils do not contaminate divergence
    eroded_mask = binary_erosion(fluid_mask, structure=np.ones((3, 3)))
    interior_mask = eroded_mask[1:-1, 1:-1]

    div_map[1:-1, 1:-1] = np.where(interior_mask, div_interior, np.nan)
    mean_div = float(np.nanmean(div_map))
    return div_map, mean_div


def _evaluate_checkpoint_physics(
    model_path: str,
    test_files: list[str],
    device: torch.device
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate accuracy and physical consistency metrics across all unseen test geometries."""
    model = load_pinn_model(model_path, device)
    per_geom: list[dict[str, Any]] = []

    with torch.no_grad():
        for filepath in test_files:
            name = os.path.splitext(os.path.basename(filepath))[0]
            data = np.load(filepath)
            mask_np = data['mask'].astype(np.float32)

            input_tensor = build_4ch_input(mask_np).to(device)
            binary_mask_t = input_tensor[:, 0:1, :, :]

            raw_pred = model.unnormalised_prediction(input_tensor)
            pred_t = torch.cat([
                raw_pred[:, 0:1, :, :] * binary_mask_t,
                raw_pred[:, 1:2, :, :] * binary_mask_t,
                raw_pred[:, 2:3, :, :]
            ], dim=1)

            pde_res = float(stokes_loss(pred_t, binary_mask_t, dx=1.0, dy=1.0).item())

            # Transpose to (ny, nx) for physical diagnostics & plotting
            fluid_mask = np.transpose(mask_np) > 0.5
            pred_ux = np.transpose(pred_t[0, 0, :, :].cpu().numpy())
            pred_uy = np.transpose(pred_t[0, 1, :, :].cpu().numpy())
            pred_p = np.transpose(pred_t[0, 2, :, :].cpu().numpy())

            true_u = data['velocity']
            true_ux = np.transpose(true_u[0, :, :])
            true_uy = np.transpose(true_u[1, :, :])
            true_p = np.transpose(data['pressure'].squeeze())

            pred_mag = np.sqrt(pred_ux**2 + pred_uy**2)
            true_mag = np.sqrt(true_ux**2 + true_uy**2)
            abs_err = np.abs(pred_mag - true_mag)

            vel_err_sq = float(np.sum((pred_ux - true_ux)**2 + (pred_uy - true_uy)**2))
            vel_true_sq = float(np.sum(true_ux**2 + true_uy**2))
            rel_l2 = float((np.sqrt(vel_err_sq) / (np.sqrt(vel_true_sq) + 1e-12)) * 100.0)

            valid_fluid = true_mag > 1e-5
            pct_err = (abs_err[valid_fluid] / true_mag[valid_fluid]) * 100.0
            p_err_fluid = np.abs(pred_p - true_p)[fluid_mask]

            div_map, mean_div = _compute_divergence_map(pred_ux, pred_uy, fluid_mask)

            per_geom.append({
                'name': name,
                'filepath': filepath,
                'mae': float(abs_err.mean()),
                'rel_l2': rel_l2,
                'mdape': float(np.median(pct_err)),
                'p_mae': float(p_err_fluid.mean()),
                'pde_res': pde_res,
                'mean_div': mean_div,
                'vel_err_sq': vel_err_sq,
                'vel_true_sq': vel_true_sq,
                'abs_err': abs_err,
                'pct_err': pct_err,
                'p_err_fluid': p_err_fluid,
                'pred_ux': pred_ux,
                'pred_uy': pred_uy,
                'true_ux': true_ux,
                'true_uy': true_uy,
                'fluid_mask': fluid_mask,
                'div_map': div_map
            })

    summary = {
        'vel_rel_l2': float(
            (np.sqrt(sum(r['vel_err_sq'] for r in per_geom))
            / (np.sqrt(sum(r['vel_true_sq'] for r in per_geom)) + 1e-12)) * 100.0
        ),
        'vel_mae': float(np.concatenate([r['abs_err'].ravel() for r in per_geom]).mean()),
        'vel_mdape': float(np.median(np.concatenate([r['pct_err'] for r in per_geom]))),
        'p_fluid_mae': float(np.concatenate([r['p_err_fluid'] for r in per_geom]).mean()),
        'pde_res': float(np.mean([r['pde_res'] for r in per_geom])),
        'mean_div': float(np.mean([r['mean_div'] for r in per_geom]))
    }

    return summary, per_geom


def generate_ablation_report(
    phase2_model_path: str,
    phase1_model_path: str | None = None,
    data_dir: str = './velocity_fields',
    output_dir: str = './report_plots',
    mask_name: str | None = None,
    split_sizes: tuple[int, int, int] = (80, 10, 10),
    seed: int = 123,
    show: bool = True
) -> dict[str, Any]:
    """Generate a full test-set ablation table and physics diagnostic plots.

    Produces:
    1. Formatted Phase 1 vs. Phase 2 test-set ablation table (or single-model table).
    2. Best / Median / Worst test geometry breakdown by Relative L2 Error.
    3. 1D Volumetric Flow Rate Conservation plot Q(x).
    4. 1D Velocity Profile Slices u_x(y) at 25%, 50%, and 75% channel length.
    5. 2D Divergence Error Map |div(u)|.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    all_files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
    seed_generator = torch.Generator().manual_seed(seed)
    _, _, test_subset = random_split(all_files, list(split_sizes), generator=seed_generator)
    test_files = list(test_subset)

    p2_summary, p2_geoms = _evaluate_checkpoint_physics(phase2_model_path, test_files, device)
    p1_summary, p1_geoms = (
        _evaluate_checkpoint_physics(phase1_model_path, test_files, device)
        if phase1_model_path is not None
        else (None, None)
    )

    # -----------------------------------------------------------------
    # 1. Print Ablation Table
    # -----------------------------------------------------------------
    print("\n" + "=" * 86)
    print(f"UNSEEN TEST SET ABLATION REPORT ({len(test_files)} geometries | Seed: {seed})")
    print("=" * 86)
    if p1_summary is not None:
        print(f"  {'Metric':<30} | {'Phase 1 (Data+BC)':>18} | {'Phase 2 (PINN)':>16} | {'Change':>10}")
        print("-" * 86)
        rows = [
            ("Velocity Relative L2 (%)", 'vel_rel_l2', "{:.2f}%"),
            ("Velocity MAE",             'vel_mae',    "{:.6f}"),
            ("Velocity MdAPE (%)",       'vel_mdape',  "{:.2f}%"),
            ("Pressure Fluid MAE",       'p_fluid_mae',"{:.6f}"),
            ("Test Stokes PDE Residual", 'pde_res',    "{:.2e}"),
            ("Mean Divergence |div(u)|", 'mean_div',   "{:.2e}")
        ]
        for label, key, fmt in rows:
            v1, v2 = p1_summary[key], p2_summary[key]
            pct_diff = ((v2 - v1) / (v1 + 1e-12)) * 100.0
            print(f"  {label:<30} | {fmt.format(v1):>18} | {fmt.format(v2):>16} | {pct_diff:+9.1f}%")
    else:
        print(f"  {'Metric':<30} | {'Model Performance':>18}")
        print("-" * 86)
        print(f"  {'Velocity Relative L2 (%)':<30} | {p2_summary['vel_rel_l2']:>17.2f}%")
        print(f"  {'Velocity MAE':<30} | {p2_summary['vel_mae']:>18.6f}")
        print(f"  {'Velocity MdAPE (%)':<30} | {p2_summary['vel_mdape']:>17.2f}%")
        print(f"  {'Pressure Fluid MAE':<30} | {p2_summary['p_fluid_mae']:>18.6f}")
        print(f"  {'Test Stokes PDE Residual':<30} | {p2_summary['pde_res']:>18.2e}")
        print(f"  {'Mean Divergence |div(u)|':<30} | {p2_summary['mean_div']:>18.2e}")
    print("=" * 86)

    # Best / Median / Worst breakdown (by Phase 2 Relative L2)
    sorted_p2 = sorted(p2_geoms, key=lambda r: r['rel_l2'])
    best_g = sorted_p2[0]
    med_g = sorted_p2[len(sorted_p2) // 2]
    worst_g = sorted_p2[-1]

    print(
        f"  Best   : {best_g['name']} (Rel L2: {best_g['rel_l2']:.2f}%, MdAPE: {best_g['mdape']:.2f}%)\n"
        f"  Median : {med_g['name']} (Rel L2: {med_g['rel_l2']:.2f}%, MdAPE: {med_g['mdape']:.2f}%)\n"
        f"  Worst  : {worst_g['name']} (Rel L2: {worst_g['rel_l2']:.2f}%, MdAPE: {worst_g['mdape']:.2f}%)"
    )
    print("=" * 86 + "\n")

    # Select geometry for diagnostic plots (defaults to median-error test mask)
    target_name = mask_name if mask_name is not None else med_g['name']
    g2 = next((r for r in p2_geoms if r['name'] == target_name), med_g)
    g1 = next((r for r in p1_geoms if r['name'] == g2['name']), None) if p1_geoms is not None else None

    ny, nx = g2['true_ux'].shape
    x_coords = np.arange(nx)
    y_coords = np.arange(ny)

    # -----------------------------------------------------------------
    # 2. Plot 1: 1D Volumetric Flow Rate Conservation Q(x)
    # -----------------------------------------------------------------
    fig_q, ax_q = plt.subplots(figsize=(10, 4.5))
    q_true = np.sum(g2['true_ux'], axis=0)[1:]
    q_p2 = np.sum(g2['pred_ux'], axis=0)[1:]

    ax_q.axhline(1.0, label='Ground Truth (LBM)', color="#000000", linewidth=2.2, alpha=0.6)
    if g1 is not None:
        q_p1 = np.sum(g1['pred_ux'], axis=0)[1:]
        ax_q.plot(x_coords[1:], q_p1 / q_true, label='Phase 1 (Data + BC)', color='#ff7f0e', linestyle='--', linewidth=1.8)
    ax_q.plot(x_coords[1:], q_p2 / q_true, label='Phase 2 (PINN)', color='#1f77b4', linestyle='-.', linewidth=2.0)

    ax_q.margins(x=0, y=0.03)  # Tightens x-axis to exact data bounds and trims y-padding

    ax_q.set_title(f"Relative Volumetric Flow Rate $Q_{{\\mathrm{{pred}}}}(x) / Q_{{\\mathrm{{LBM}}}}(x)$ — {g2['name']}", fontsize=13, fontweight='bold')
    ax_q.set_xlabel("Channel Length $x$ (grid cells)", fontsize=11)
    ax_q.set_ylabel(r"Relative Flow Rate $Q_{\mathrm{pred}}(x) / Q_{\mathrm{LBM}}(x)$", fontsize=11)
    ax_q.grid(True, linestyle='--', alpha=0.4)
    ax_q.legend(frameon=True)
    plt.tight_layout()

    q_path = os.path.join(output_dir, f"flow_rate_Qx_{g2['name']}.png")
    plt.savefig(q_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"Saved: {q_path}")
    if show:
        plt.show()
    else:
        plt.close(fig_q)

    # -----------------------------------------------------------------
    # 3. Plot 2: 1D Velocity Profile Slices u_x(y)
    # -----------------------------------------------------------------
    slice_fracs = [0.25, 0.50, 0.75]
    slice_xs = [int(f * nx) for f in slice_fracs]

    fig_s, axes_s = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    fig_s.suptitle(f"1D Streamwise Velocity Profiles $u_x(y)$ — {g2['name']}", fontsize=13, fontweight='bold')

    for ax, frac, x_idx in zip(axes_s, slice_fracs, slice_xs):
        ax.plot(g2['true_ux'][:, x_idx], y_coords, label='LBM Truth', color='black', linewidth=2.0)
        if g1 is not None:
            ax.plot(g1['pred_ux'][:, x_idx], y_coords, label='Phase 1 (Data+BC)', color='#ff7f0e', linestyle='--', linewidth=1.6)
        ax.plot(g2['pred_ux'][:, x_idx], y_coords, label='Phase 2 (PINN)', color='#1f77b4', linestyle='-.', linewidth=1.8)

        ax.set_title(f"$x / L = {frac:.2f}$ (col {x_idx})", fontsize=11)
        ax.set_xlabel("$u_x$", fontsize=11)
        ax.set_ylim(0, ny - 1)
        ax.grid(True, linestyle='--', alpha=0.4)

    axes_s[0].set_ylabel("Channel Height $y$ (grid cells)", fontsize=11)
    axes_s[-1].legend(loc='best', frameon=True)
    plt.tight_layout()

    s_path = os.path.join(output_dir, f"velocity_slices_{g2['name']}.png")
    plt.savefig(s_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {s_path}")
    if show:
        plt.show()
    else:
        plt.close(fig_s)

    # -----------------------------------------------------------------
    # 4. Plot 3: 2D Divergence Error Map |div(u)|
    # -----------------------------------------------------------------
    cmap_div = plt.cm.inferno.copy()
    cmap_div.set_bad(color='#1a1a1a')

    if g1 is not None:
        vmax = float(np.nanpercentile(np.concatenate([
            g1['div_map'][~np.isnan(g1['div_map'])],
            g2['div_map'][~np.isnan(g2['div_map'])]
        ]), 99))
        fig_d, axes_d = plt.subplots(1, 2, figsize=(14, 4.2), constrained_layout=True)
        fig_d.suptitle(f"Mass Conservation Error $|\\nabla \\cdot \\mathbf{{u}}|$ — {g2['name']}", fontsize=13, fontweight='bold')

        im0 = axes_d[0].imshow(g1['div_map'], cmap=cmap_div, origin='lower', vmin=0.0, vmax=vmax)
        axes_d[0].set_title(f"Phase 1 (Data+BC) | Mean: {g1['mean_div']:.2e}", fontsize=11)

        im1 = axes_d[1].imshow(g2['div_map'], cmap=cmap_div, origin='lower', vmin=0.0, vmax=vmax)
        axes_d[1].set_title(f"Phase 2 (PINN) | Mean: {g2['mean_div']:.2e}", fontsize=11)

        for ax in axes_d:
            ax.set_xticks([])
            ax.set_yticks([])

        fig_d.colorbar(im1, ax=axes_d, location='right', fraction=0.025, pad=0.02, label=r"$|\nabla \cdot \mathbf{u}|$")
    else:
        vmax = float(np.nanpercentile(g2['div_map'][~np.isnan(g2['div_map'])], 99))
        fig_d, ax_d = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
        im = ax_d.imshow(g2['div_map'], cmap=cmap_div, origin='lower', vmin=0.0, vmax=vmax)
        ax_d.set_title(f"Mass Conservation Error $|\\nabla \\cdot \\mathbf{{u}}|$ — {g2['name']} (Mean: {g2['mean_div']:.2e})", fontsize=12, fontweight='bold')
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        fig_d.colorbar(im, ax=ax_d, fraction=0.035, pad=0.02, label=r"$|\nabla \cdot \mathbf{u}|$")

    d_path = os.path.join(output_dir, f"divergence_map_{g2['name']}.png")
    plt.savefig(d_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {d_path}")
    if show:
        plt.show()
    else:
        plt.close(fig_d)

    return {
        'phase1_summary': p1_summary,
        'phase2_summary': p2_summary,
        'best_mask': best_g['name'],
        'median_mask': med_g['name'],
        'worst_mask': worst_g['name']
    }