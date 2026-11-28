import os
import glob
import torch
from torch.utils.data import random_split, DataLoader
import torch.optim as optim
import optuna

from PINN import Net
from loss import stokes_loss, mae_loss, boundary_loss
from dataset import FluidDataset
from utils import get_dataset_stats


# =====================================================================
# Data Setup
# =====================================================================

def prepare_dataloaders(
    data_dir: str='./velocity_fields',
    split_sizes: tuple[int,int,int ]=(80, 10, 10),
    batch_size:int =4,
    seed:int =123
)-> tuple[DataLoader, DataLoader, DataLoader, list[float], list[float]]:
    """Load the dataset, perform a deterministic split, and compute training stats.

    Args:
        data_dir: Directory containing `.npz` simulation bundles.
        split_sizes: Number of samples for `(train, validation, test)`.
        batch_size: Batch size for all DataLoaders.
        seed: Random seed for reproducible dataset splitting.

    Returns:
        A 5-tuple `(train_loader, val_loader, test_loader, target_mean, target_std)`
        where `target_mean` and `target_std` are 3-element lists for `(ux, uy, p)`.
    """
    all_files = glob.glob(os.path.join(data_dir, '*.npz'))
    main_dataset = FluidDataset(all_files)

    seed_generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        main_dataset, list(split_sizes), generator=seed_generator
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    target_mean, target_std = get_dataset_stats(train_loader)
    return train_loader, val_loader, test_loader, target_mean, target_std


# =====================================================================
# Core Training Loop
# =====================================================================

def train_model(
    params: dict[str,float],
    epochs: int,
    save_path: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    target_mean: list[float],
    target_std: list[float],
    device: torch.device,
    trial: optuna.Trial | None = None,
    base_weights_path: str | None = None,
    warmup_epochs: int = 400
) -> float:
    """Train the PINN U-Net and save the best checkpoint by validation MAE.

    Args:
        params: Hyperparameter dictionary containing `'lr'`, `'lambda_data'`,
            `'lambda_bc'`, and `'lambda_pde'`.
        epochs: Total number of training epochs.
        save_path: File path where the best model checkpoint (`.pth`) is saved.
        train_loader: DataLoader for training batches.
        val_loader: DataLoader for validation batches.
        target_mean: Training-set channel means `[ux, uy, p]` for unnormalization.
        target_std: Training-set channel stds `[ux, uy, p]` for unnormalization.
        device: Target compute device (`cpu` or `cuda`).
        trial: Optional Optuna trial for reporting intermediate validation MAE and pruning.
        base_weights_path: Optional path to a pre-trained `.pth` checkpoint for warm-starting.
        warmup_epochs: Number of initial epochs without PDE loss when training from scratch.

    Returns:
        Best validation MAE achieved across all epochs.
    """
    model = Net(target_mean=target_mean, target_std=target_std).to(device)

    if base_weights_path is not None:
        checkpoint = torch.load(base_weights_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])

    optimizer = optim.AdamW(model.parameters(), lr=params['lr'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        for mask, true_ux, true_uy, true_p in train_loader:
            mask = mask.to(device, non_blocking=True)
            true_ux = true_ux.to(device, non_blocking=True)
            true_uy = true_uy.to(device, non_blocking=True)
            true_p = true_p.to(device, non_blocking=True)

            # Random vertical flip augmentation (flip mask & SDF only; negate uy)
            if torch.rand(1).item() < 0.5:
                mask = mask.clone()
                mask[:, 0:2, :, :] = torch.flip(mask[:, 0:2, :, :], dims=[3])
                true_ux = torch.flip(true_ux, dims=[3])
                true_uy = -torch.flip(true_uy, dims=[3])
                true_p = torch.flip(true_p, dims=[3])

            optimizer.zero_grad()

            # Hard no-slip boundary constraint on velocities
            raw_pred = model.unnormalised_prediction(mask)
            binary_mask = mask[:, 0:1, :, :]
            prediction = torch.cat([
                raw_pred[:, 0:1, :, :] * binary_mask,
                raw_pred[:, 1:2, :, :] * binary_mask,
                raw_pred[:, 2:3, :, :]
            ], dim=1)

            pde_loss = stokes_loss(prediction, binary_mask, dx=1.0, dy=1.0)
            bc_loss = boundary_loss(prediction, true_ux, true_uy, true_p)
            data_loss = mae_loss(prediction, true_ux, true_uy, true_p)

            # Phase 1 warmup (skip if warm-starting from base weights)
            if base_weights_path is None and epoch < warmup_epochs:
                loss = (params['lambda_data'] * data_loss) + (params['lambda_bc'] * bc_loss)
            else:
                loss = (
                    (params['lambda_pde'] * pde_loss)
                    + (params['lambda_data'] * data_loss)
                    + (params['lambda_bc'] * bc_loss)
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

        scheduler.step()

        # Validation (pure unweighted MAE)
        model.eval()
        val_epoch_loss = 0.0
        with torch.no_grad():
            for val_mask, val_ux, val_uy, val_p in val_loader:
                val_mask = val_mask.to(device, non_blocking=True)
                val_binary_mask = val_mask[:, 0:1, :, :]
                val_ux = val_ux.to(device, non_blocking=True)
                val_uy = val_uy.to(device, non_blocking=True)
                val_p = val_p.to(device, non_blocking=True)

                val_raw = model.unnormalised_prediction(val_mask)
                val_pred = torch.cat([
                    val_raw[:, 0:1, :, :] * val_binary_mask,
                    val_raw[:, 1:2, :, :] * val_binary_mask,
                    val_raw[:, 2:3, :, :]
                ], dim=1)

                val_epoch_loss += mae_loss(val_pred, val_ux, val_uy, val_p).item()

        avg_val_loss = val_epoch_loss / len(val_loader)

        if trial is None and (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}/{epochs} | Val MAE: {avg_val_loss:.5f} | "
                f"PDE: {pde_loss.item():.5f} | Data: {data_loss.item():.5f}"
            )

        if trial is not None:
            trial.report(avg_val_loss, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'params': params
            }, save_path)

    return best_val_loss


# =====================================================================
# Public Training Drivers
# =====================================================================

def run_manual_training(
    params: dict[str, float],
    epochs: int = 600,
    save_path: str = './saved_models/final_model.pth',
    base_weights_path: str | None = None,
    data_dir: str = './velocity_fields',
    batch_size: int = 4,
    split_sizes: tuple[int, int, int] = (80, 10, 10),
    seed: int = 123
) -> float:
    """Run a single manual training session with fixed hyperparameters.

    Args:
        params: Hyperparameter dictionary (`lr`, `lambda_data`, `lambda_bc`, `lambda_pde`).
        epochs: Number of training epochs.
        save_path: Destination path for the best model checkpoint.
        base_weights_path: Optional pre-trained checkpoint path for warm-starting.
        data_dir: Directory containing `.npz` simulation bundles.
        batch_size: DataLoader batch size.
        split_sizes: Number of samples for `(train, validation, test)`.
        seed: Random seed for dataset splitting.

    Returns:
        Best validation MAE achieved during the run.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, _, target_mean, target_std = prepare_dataloaders(
        data_dir=data_dir, split_sizes=split_sizes, batch_size=batch_size, seed=seed
    )

    print(f"Starting manual training on {device} (base weights: {base_weights_path})...")
    best_val_loss = train_model(
        params=params,
        epochs=epochs,
        save_path=save_path,
        train_loader=train_loader,
        val_loader=val_loader,
        target_mean=target_mean,
        target_std=target_std,
        device=device,
        trial=None,
        base_weights_path=base_weights_path
    )
    print(f"Manual run complete. Best Validation Loss: {best_val_loss:.5f}")
    return best_val_loss


def run_optuna_sweep(
    n_trials: int = 30,
    epochs: int = 500,
    save_dir: str = './saved_models/optuna_trials',
    base_weights_path: str | None = None,
    data_dir: str = './velocity_fields',
    batch_size: int = 4,
    split_sizes: tuple[int, int, int] = (80, 10, 10),
    seed: int = 123
) -> optuna.Study:
    """Run an Optuna Hyperband hyperparameter sweep over `lambda_pde` and `lr`.

    Args:
        n_trials: Number of Optuna trials to execute.
        epochs: Maximum epochs per trial.
        save_dir: Directory where per-trial best checkpoints are saved.
        base_weights_path: Optional pre-trained checkpoint path for warm-starting.
        data_dir: Directory containing `.npz` simulation bundles.
        batch_size: DataLoader batch size.
        split_sizes: Number of samples for `(train, validation, test)`.
        seed: Random seed for dataset splitting.

    Returns:
        Completed `optuna.Study` object containing all trials and best parameters.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, _, target_mean, target_std = prepare_dataloaders(
        data_dir=data_dir, split_sizes=split_sizes, batch_size=batch_size, seed=seed
    )

    def objective(trial:optuna.Trial) -> float:
        params = {
            'lambda_data': 1.0,
            'lambda_bc': 2.2168238847779143,
            'lambda_pde': trial.suggest_float('lambda_pde', 1e-2, 1.0, log=True),
            'lr': trial.suggest_float('lr', 1e-5, 2e-3, log=True)
        }
        save_path = os.path.join(save_dir, f'best_unet_model_trial_{trial.number}.pth')

        return train_model(
            params=params,
            epochs=epochs,
            save_path=save_path,
            train_loader=train_loader,
            val_loader=val_loader,
            target_mean=target_mean,
            target_std=target_std,
            device=device,
            trial=trial,
            base_weights_path=base_weights_path
        )

    print(f"Starting Optuna sweep ({n_trials} trials) on {device}...")
    pruner = optuna.pruners.HyperbandPruner(
        min_resource=50,
        max_resource=epochs,
        reduction_factor=3
    )
    study = optuna.create_study(direction="minimize", pruner=pruner)
    study.optimize(objective, n_trials=n_trials)

    print(f"\nBest Validation Loss: {study.best_value:.5f}")
    print("Best Params:", study.best_params)
    return study


if __name__ == "__main__":
    # Example: Manual run
    best_params = {
        'lambda_pde': 2.0,
        'lambda_bc': 2.2168238847779143,
        'lambda_data': 1.0,
        'lr': 1.0e-4
    }
    run_manual_training(
        params=best_params,
        epochs=600,
        save_path='drive/MyDrive/PINN_Project/final_model_4ch_extra.pth',
        base_weights_path='drive/MyDrive/PINN_Project/base_model_4ch_extra.pth'
    )
