# Physics-Informed U-Net Surrogate for 2D Steady-State Stokes Flow

A Physics-Informed Neural Network (PINN) U-Net surrogate model designed to rapidly predict 2D steady-state Stokes fluid flow (velocity fields $u_x, u_y$ and pressure field $p$) around varying obstacle geometries. Engineered specifically for a **low-data regime**, this model achieves a **$4.59\%$ overall Median APE** ($0.000420$ MAE) across 10 unseen test geometries using only 80 training simulations—delivering an average **$1{,}376\times$ speedup** ($45.34\text{ ms}$ on CPU vs. $62.39\text{ s}$ for a Lattice Boltzmann Method solver) for rapid design screening.

![CFD vs PINN U-Net Flow Field Comparison](eval_plots/comparison_plot.png)

*Figure 1: Comparison of LBM CFD ground truth, PINN U-Net predictions, and absolute error fields ( $|\mathbf{u}|$ and $p$ on unseen test geometry.*

## Problem Setup & Model Specifications

* **Grid & Domain:** $256 \times 128$ uniform 2D Cartesian grid representing steady-state 2D channel flow past arbitrary solid obstacles.
* **Ground-Truth Solver:** Lattice Boltzmann Method (LBM) solved in the low-Reynolds-number laminar regime ($Re \approx 10$), using the linear steady-state Stokes equations as a tractable physics-informed regularization prior.
* **Model Architecture:** 2D U-Net (~536K parameters) mapping 4 geometric/spatial input channels to 3 physical field channels $(u_x, u_y, p)$.
* **PDE Discretization:** Spatial derivatives ($\nabla \cdot \mathbf{u}$, $\nabla p$, $\nabla^2 \mathbf{u}$) in `stokes_loss` are computed directly on the output grid using central finite-difference stencils.

## Architecture & Physics Integration

To maximize accuracy and physical fidelity with limited CFD data, geometric priors and governing physics are embedded directly into the network inputs, outputs, and objective function:

* **4-Channel Spatial Input:** Rather than feeding a raw binary mask, the U-Net takes a 4-channel spatial tensor:

$$
[\text{Binary Mask},\ \text{Signed Distance Function (SDF)},\ X\text{-grid},\ Y\text{-grid}]
$$

The SDF provides smooth, continuous distance-to-wall geometry awareness, while the normalized coordinate grids anchor spatial positioning across the domain.

* **Hard Boundary Constraints:** The no-slip boundary condition ($\mathbf{u} = 0$ on solid walls) is strictly enforced by architecture rather than soft penalties alone. Before any loss is computed, the raw predicted velocity channels $(u_x, u_y)$ are multiplied element-wise by the binary fluid mask.
* **Physics-Informed Loss:** The total objective combines a Mean Absolute Error (MAE) data loss, boundary condition loss, and the 2D steady-state Stokes PDE residual loss (`stokes_loss`) to enforce physically consistent, divergence-free flow ($\nabla \cdot \mathbf{u} = 0$).

## Training Strategy & Optimization

### Two-Phase Training Curriculum

Training directly with PDE residuals from random initialization can cause severe gradient instability. To prevent this, the model uses a decoupled two-phase schedule:

| Phase | Objective | Losses Active | Learning Rate | Scheduler |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Data Warmup** | Learn bulk flow structures from scratch without early PDE-gradient instability | Data (MAE) + Boundary | `9.7e-4` | None |
| **Phase 2: Physics Fine-Tuning** | Warm-start from Phase 1 checkpoint to refine physical consistency and curb overfitting | Data (MAE) + Boundary + Stokes PDE ($\lambda_{\text{pde}} = 2.0$) | `1e-4` | `CosineAnnealingLR` |

### Optimizer & Regularization Choices

* **AdamW & Gradient Clipping:** Optimized with `AdamW` (`weight_decay = 1e-4`) and gradient clipping (`max_norm = 0.5`) to stabilize physics-informed gradients.
* **Why not L-BFGS?** Second-order optimizers like L-BFGS were intentionally avoided due to mini-batch stochastic noise, memory overhead on 2D U-Net grids, and the non-smooth nature of the $L_1$ (MAE) data loss.

### Dataset & Symmetry Data Augmentation

* **Data Split:** 100 total LBM CFD simulations split into **80 training**, **10 validation**, and **10 unseen test** obstacle masks.
* **Physics-Consistent Vertical Flips:** Random vertical flips along the $Y$-axis are applied on the fly during training:
  * **Flipped spatially:** Binary Mask, SDF, $u_x$, and $p$
  * **Flipped spatially & negated:** $u_y \rightarrow -u_y$

  This strictly preserves the physical symmetry of 2D channel flow, effectively doubling the training set to **160 geometries** and eliminating top-vs-bottom predictive bias.

## Key Results

### Unseen Test Set Benchmark (10 Geometries | CPU)

Evaluated end-to-end on CPU against the ground-truth Lattice Boltzmann Method (LBM) solver across 10 held-out obstacle geometries:

| Metric | Result |
| :--- | :--- |
| **Overall MAE** | `0.000420` |
| **Overall Median APE (MdAPE)** | `4.59%` |
| **Avg. PINN Inference Time (E2E, CPU)** | `45.34 ms / geometry` |
| **Avg. LBM Solve Time** | `62.39 s / geometry` |
| **Average Speedup** | **`1,376x faster than LBM`** |

<details>
<summary><strong>View Full Per-Geometry Breakdown (10 Unseen Test Masks)</strong></summary>

| Mask | MAE | MdAPE | PINN (ms) | LBM (s) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mask_047` | `0.000307` | `3.27%` | `56.16` | `61.29` | `1,092x` |
| `mask_088` | `0.000341` | `3.43%` | `38.82` | `60.82` | `1,567x` |
| `mask_022` | `0.000279` | `3.55%` | `39.85` | `53.33` | `1,338x` |
| `mask_067` | `0.000286` | `3.57%` | `43.42` | `62.50` | `1,439x` |
| `mask_030` | `0.000402` | `3.95%` | `41.87` | `49.15` | `1,174x` |
| `mask_069` | `0.000393` | `4.29%` | `41.34` | `57.16` | `1,383x` |
| `mask_097` | `0.000341` | `4.47%` | `48.08` | `103.09` | `2,144x` |
| `mask_042` | `0.000459` | `4.87%` | `58.21` | `61.08` | `1,049x` |
| `mask_051` | `0.000664` | `9.51%` | `40.89` | `60.74` | `1,486x` |
| `mask_059` | `0.000723` | `11.79%` | `44.73` | `54.70` | `1,223x` |

</details>

> **Distribution & Failure-Mode Analysis:** 8 out of 10 unseen geometries achieve $< 5\%$ MdAPE (with 5 below $4\%$), while maintaining consistent $\sim 39\text{--}58\text{ ms}$ inference times even when LBM convergence exceeds $100\text{ s}$ (`mask_097`, yielding a $2{,}144\times$ speedup). On the two outliers, the global flow topology is still accurately captured (both remain $< 3\%$ of peak velocity in MAE), with errors driven by two distinct, interpretable effects:
> * **`mask_059` (`11.79%` MdAPE, `0.000723` MAE):** Peak error is localized to steep velocity gradients between the inlet and a large, nearby bluff obstacle, and is amplified in MdAPE by near-zero velocities in the stagnation and wall regions.
> * **`mask_051` (`9.51%` MdAPE, `0.000664` MAE):** The dense porous array and top/bottom bypass jets are well-resolved, with error concentrated far downstream near the outlet ($X > 180$)—reflecting the classic receptive-field challenge of capturing long-range wake recovery behind high-blockage obstacles in a standard U-Net.

### Ablation & Physics Consistency Impact

* **Symmetry Augmentation (Benchmark Mask 050):** Adding vertical-flip augmentation reduced MAE by $\approx 18\%$ (`0.000419` $\rightarrow$ `0.000342`) and cut peak boundary errors in half.
* **Physics Regularization ($\lambda_{\text{pde}} = 2.0$):** Introducing the Stokes PDE residual loss in Phase 2 reduced the PDE residual by $40\%$ (`0.005` $\rightarrow$ `0.003`) without degrading validation MAE.

## Key Takeaway

Combining **geometric priors (SDF)**, **hard boundary constraints**, **two-phase physics regularization**, and **symmetry-preserving augmentation** enables a U-Net surrogate trained on just 80 CFD simulations to generalize to unseen flow geometries with **$4.59\%$ overall Median APE** and an average **$1{,}376\times$ CPU speedup** over LBM—demonstrating a practical low-data surrogate methodology for rapid microfluidic, porous-media, and creeping-flow design screening.
