# Physics-Informed U-Net Surrogate for 2D Stokes Flow

A 4-channel Physics-Informed Neural Network (PINN) surrogate model that predicts steady-state 2D Stokes velocity and pressure fields around arbitrary obstacle geometries—achieving **12.79% Relative $L_2$ error** (**6.71% MdAPE**) on unseen geometries while delivering a **4,988x end-to-end speedup** on GPU (487x on CPU) over a Lattice Boltzmann Method (LBM) solver.

![2D Stokes Flow Surrogate Comparison](./eval_plots/final_comparison_plot.png)
***Figure 1:** Ground truth (LBM) vs. PINN U-Net prediction and absolute error for velocity magnitude $\vert{}\mathbf{u}\vert{}$ and pressure $p$ on an unseen test geometry.*

---

## Quantitative Results

### 1. Phase 1 (Data + BC) vs. Phase 2 (PINN) Ablation
Both models were trained on the exact same deterministic 80/10/10 split and evaluated on **10 unseen test geometries**:

| Metric | Phase 1 (Data + BC) | Phase 2 (Data + BC + Stokes PDE) | Change |
| :--- | :---: | :---: | :---: |
| **Velocity Relative $L_2$ (%)** | `13.23%` | `12.79%` | `-3.3%` |
| **Velocity MAE** | `0.000704` | `0.000680` | `-3.4%` |
| **Velocity MdAPE (%)** | `7.20%` | `6.71%` | `-6.8%` |
| **Pressure Fluid MAE** | `0.000357` | `0.000313` | `-12.4%` |
| **Test Stokes PDE Residual** | `3.99e-04` | `3.54e-04` | `-11.1%` |
| **Mean Divergence $\vert{}\nabla \cdot \mathbf{u}\vert{}$** | `5.80e-05` | `5.17e-05` | `-10.8%` |

**Takeaway:** Because dense full-field LBM ground truth already drives bulk velocity accuracy in Phase 1, the Stokes PDE term acts as a **physics-based regularizer**—cutting unseen mass-conservation error ($\vert{}\nabla \cdot \mathbf{u}\vert{}$) by 10.8% and PDE residuals by 11.1%, while simultaneously improving both velocity (-3.3% Rel $L_2$) and pressure (-12.4% MAE) accuracy.

---

### 2. Computational Speedup Benchmark
Single-geometry latency (`batch_size = 1`) measured across all 10 unseen test geometries with warmup passes, `torch.cuda.Event` GPU timing, and repeated runs (50 PINN runs / 3 LBM runs per geometry). Both **practical** (GPU vs. CPU) and **algorithmic** (CPU vs. CPU) speedups are reported:

| Configuration | Hardware | End-to-End (Med ± IQR) | Pure Inference (Med ± IQR) | LBM Solve (4,000 iters) | Speedup (E2E) | Speedup (Infer) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PINN (GPU) vs. LBM (CPU)** | `NVIDIA T4` | `6.32 ms ± 1.26` | `3.16 ms ± 0.06` | `31.53 s ± 0.99` | **`4,988x`** | **`9,994x`** |
| **PINN (CPU) vs. LBM (CPU)** | `Intel Core i5-1345U` | `65.08 ms ± 23.15` | `60.85 ms ± 7.29` | `31.67 s ± 1.18` | **`487x`** | **`520x`** |

*End-to-End (E2E) latency includes CPU-side Signed Distance Field (SDF) computation, host-to-device transfer, forward pass, and device-to-host transfer.*

---

## Physical Consistency & Error Analysis

### Mass Conservation Diagnostics
Evaluating physical fidelity on unseen geometries confirms that PDE fine-tuning suppresses unphysical mass sources/sinks across the channel interior and wake:

![2D Divergence Error Map](./eval_plots/divergence_map_mask_047.png)
***Figure 2:** Spatial mass-conservation error $\vert{}\nabla \cdot \mathbf{u}\vert{}$ on unseen test geometry `mask_047`, showing a ~10% reduction in mean divergence from Phase 1 to Phase 2.*

![Relative Volumetric Flow Rate](./eval_plots/flow_rate_Qx_mask_047.png)
***Figure 3:** Relative volumetric flow rate $Q_{\mathrm{pred}}(x) / Q_{\mathrm{LBM}}(x)$ along the channel length for `mask_047`. Deviations from `1.0` correspond directly to local flow-rate error.*

### 1D Streamwise Velocity Profiles
Vertical slices $u_x(y)$ at $x/L = 0.25, 0.50, 0.75$ verify no-slip boundary enforcement at channel walls and obstacle surfaces, as well as parabolic profile recovery downstream:

![1D Velocity Profile Slices](./eval_plots/velocity_slices_mask_047.png)
***Figure 4:** 1D streamwise velocity profiles $u_x(y)$ across the channel height at $x/L = 0.25, 0.50, 0.75$ for `mask_047`, comparing LBM ground truth against Phase 1 and Phase 2 models.*

### Failure Mode Transparency (Worst-Case Unseen Geometry)
<details>
<summary><strong>Click to view worst-case test geometry (<code>mask_051</code> — Rel L2: 19.19%)</strong></summary>

![Worst-Case Geometry Comparison](./eval_plots/worst_case_plot.png)
**Figure 5:** Worst-case unseen test geometry (`mask_051`) showing LBM ground truth, PINN prediction, and absolute error for velocity magnitude $\vert{}\mathbf{u}\vert{}$ and pressure $p$.*

**Analysis:** The primary error occurs in the downstream redeveloping flow ($x/L \sim 0.9, y/H \sim 0.5$), alongside localized hotspots in the narrow top and bottom bypass jets. Because this dense array of obstacles creates high hydraulic resistance, the U-Net slightly underpredicts the total pressure drop across the array and overpredicts the downstream bulk velocity. Architecturally, this highlights a known limitation of standard CNNs on elliptic PDEs: far from the obstacles, a finite receptive field struggles to propagate exact global mass-flow and pressure coupling all the way to the outlet.
</details>

---

## Methodology & Training Dynamics

### Governing Equations
The surrogate models steady-state, incompressible 2D creeping flow governed by the Stokes equations over the fluid domain $\Omega_f$:

$$
\nabla \cdot \mathbf{u} = 0, \qquad -\nabla p + \mu \nabla^2 \mathbf{u} = \mathbf{0}
$$

where $\mathbf{u} = (u_x, u_y)$ is the velocity field, $p$ is pressure, and $\mu$ is dynamic viscosity, subject to no-slip boundary conditions ($\mathbf{u} = \mathbf{0}$) on channel walls and solid obstacle surfaces $\partial \Omega_s$.

### Architecture & Input Representation
* **4-Channel Input (`4 × 256 × 128`):** Each geometry is encoded as `(Binary Fluid Mask, Signed Distance Field, x-grid, y-grid)`. Supplying the normalized Euclidean Signed Distance Field (SDF) gives the convolutional encoder smooth global distance context relative to solid boundaries, improving zero-shot generalization to unseen obstacle placements.
* **U-Net Surrogate (`3 × 256 × 128`):** A symmetric encoder-decoder U-Net with skip connections maps the 4-channel geometry tensor directly to normalized `(u_x, u_y, p)` fields. Predictions are unnormalized back into physical lattice units before computing PDE residuals and hard-masked by the binary fluid mask so solid-interior velocities are strictly zero.

### Two-Phase Physics-Informed Training
The model is trained with a composite loss combining supervised data fidelity, boundary enforcement, and finite-difference physics residuals:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{MAE}} + \lambda_{\mathrm{BC}}\mathcal{L}_{\mathrm{BC}} + \lambda_{\mathrm{PDE}}\mathcal{L}_{\mathrm{PDE}}
$$

* **MAE over MSE:** Using L1 (MAE) rather than L2 (MSE) prevents localized high-gradient spikes around sharp obstacle corners from dominating gradients across the rest of the channel.
* * **Finite-Difference PDE Loss:** Momentum and continuity residuals are discretized via second-order central differences across the fluid domain mask.
* **Training Schedule:**
  1. **Phase 1 (Epochs 1–400):** Supervised warmup ($\lambda_{\mathrm{PDE}} = 0$) using MAE data loss + boundary condition loss to establish stable velocity and pressure fields.
  2. **Phase 2 (Epochs 400–1000):** Physics fine-tuning activating the Stokes PDE residual ($\lambda_{\mathrm{PDE}} > 0$) to enforce mass conservation and momentum balance on unseen geometries.

### Ground-Truth Data Generation
Reference fields were generated with a custom 2D Lattice Boltzmann Method (LBM) Stokes solver (`D2Q9` lattice, 4,000 iterations per geometry) across 100 unique obstacle configurations on a `256 × 128` grid, partitioned via a deterministic `sorted()` 80/10/10 train/validation/test split (`seed = 123`).

<details>
<summary><strong>Click to view full architecture & training hyperparameters</strong></summary>

| Category | Parameter | Value |
| :--- | :--- | :--- |
| **Architecture** | Model / Parameter Count | 4-ch U-Net (`536K` params) |
| | Channels / Depth | `16 -> 32 -> 64 -> 128` (4 levels, 3 pooling stages) |
| | Activation / Padding | `SiLU / Replicate` |
| **Optimization** | Optimizer / Batch Size | `AdamW / 4` |
| | Phase 1 Learning Rate (Ep. 1–400) | `9.7e-4` |
| | Phase 2 Learning Rate (Ep. 400–1000) | `1e-4` |
| **Loss Weights** | $\lambda_{\mathrm{BC}}$ / $\lambda_{\mathrm{PDE}}$ | `2.217 / 2.0` |
| **LBM Solver** | Lattice / Relaxation Time ($\tau$) | `D2Q9` / `1.0` |
| | Boundary Conditions | Dirichlet velocity inlet, Dirichlet pressure outlet, no-slip walls/obstacles |

</details>

![Training and Validation Loss History](./eval_plots/combined_loss_history.png)
**Figure 6:** Combined Phase 1 (Epochs 1–400) and Phase 2 (Epochs 400–1000) log-scale training and validation loss history, illustrating the immediate reduction in PDE residual after physics activation at Epoch 400 without degrading validation MAE.

---

## Limitations & Next Steps

- **Tight-Gap Constrictions:** High-gradient jets in narrow wall-obstacle gaps remain the largest contributor to localized error and divergence hotspots. Increasing training dataset diversity (beyond 80 geometries) or weighting loss near high-SDF-gradient boundaries would directly address this.
- **LBM Convergence Tolerance:** Reference simulations were run for 4,000 iterations (~2% volumetric flow-rate drift from inlet to outlet). Running ground-truth solves to a stricter residual stopping criterion would tighten the physical ceiling of the surrogate.
- **Flow Regime & Architecture:** Extending from linear creeping Stokes flow to nonlinear Navier-Stokes (higher $\text{Re}$).

---

## Repository Structure

```text
├── PINN.py            # 4-channel U-Net architecture
├── data.py            # Generation of binary obstacle masks
├── dataset.py         # Definition of dataloader class for training
├── LBM_solver.py      # 2D Lattice Boltzmann Stokes flow reference solver
├── loss.py            # MAE, boundary condition, and Stokes PDE loss
├── utils.py           # Dataset stats, CUDA/CPU benchmarking, and physics plotting
├── model_training.py  # Two-phase training loop (warmup -> PDE fine-tuning)
└── eval_plots/        # Generated evaluation and diagnostic figures
```