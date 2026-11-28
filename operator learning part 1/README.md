# Operator learning — Part 1

Core numerical reproduction of **`main-5_integrated_SISC_v2.pdf`** (the SISC revision dated 2026-10-30): learning dispersive multipliers and testing long-time dynamics of **KdV, Benjamin–Ono, ILW and Whitham**.

本目录整理了这份论文第 5、6 节和附录 A 的核心数值代码。训练数据与初值均由代码重新生成，无需原电脑上的任何目录。这里只提供源码、必要参数和说明，没有附带旧图片、视频、论文 PDF、预计算结果或历史审计文件。

This is scalar Fourier-multiplier identification with a known quadratic flux, **not an FNO/DeepONet implementation**. CH, Euler, FPUT and experimental-data learning discussed earlier in the manuscript are prospective directions; the manuscript does not report completed numerical experiments for them. Table 1 is a theoretical summary.

## Installation

Use a **separate environment**, rather than the parent repository's 1974/JCAM environment. The original numerical environment was CPython **3.12.11**, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8 and pyFFTW 0.14.0. The pinned versions are in `requirements.txt`.

```bash
cd "operator learning part 1"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Native solvers require a C99 compiler and double-precision FFTW3. On macOS, use Command Line Tools (`xcode-select --install` if absent); the builder can use FFTW bundled with the pyFFTW wheel. On Linux, install a C compiler and the distribution's `libfftw3-dev` package. If discovery fails, set `FFTW3_LIBRARY` to an absolute path to the appropriate `libfftw3.dylib`/`libfftw3.so`. Python, FFTW and the compiler target must have matching architectures. Windows is not supported directly; use WSL/Linux.

The build helper compiles into the chosen output directory, never into the source tree. No compiler downloads or system modifications are performed by these scripts. Numerical cores retain the original compiler optimization flags, without `-ffast-math`.

## Run

Start with the short end-to-end check:

```bash
python reproduce.py smoke
```

This regenerates the **full original training set** and all four initial states, then runs the 48 displayed cases only to **T = 0.5**, including all noise levels and Galerkin/WENO/Godunov branches. It checks diagnostics and writes `smoke_outputs/`. These short results are **not** the paper's T = 1000 results.

Reproduce Figures 1–8, Tables 2–6 and the zero-tail profiles:

```bash
python reproduce.py all --suite paper --output outputs
```

Reproduce **every included numerical part**, including Table 7, Table 8, native-integral refinement and the additional ETD–WENO CSV experiments:

```bash
python reproduce.py all --suite all --output outputs
```

The complete manifest contains **402 distinct solver jobs**, including the coarser/finer controls and shorter-horizon checks. Most run to T = 1000 with small steps. This is substantial computation and disk storage; the short check does not estimate long-time accuracy. Jobs run sequentially by default. Completed jobs are reused; interrupted trajectories resume from their last completed segment. Changes to code/configuration or the numerical Python environment require a **new output directory**, preventing mixtures of incompatible runs. Existing data are not deleted.

Individual stages and subsets:

```bash
python reproduce.py plan --suite all
python reproduce.py prepare
python reproduce.py run --suite ablations
python reproduce.py run --suite convergence
python reproduce.py run --suite additional
python reproduce.py analyze --suite all
python reproduce.py figures
python reproduce.py all --suite paper --models kdv
```

`--case NAME` selects an exact manifest case and can be repeated. Analysis also needs the corresponding model's N = 1024 full-symbol reference. Use `--suite paper` first, or explicitly select that reference as well. `--models` selects one or more models. `--output` defaults to `outputs/`, except `smoke`, which defaults to `smoke_outputs/`. Output paths are relative to the current working directory when explicitly supplied.

Existing compatible trajectories can be analyzed or plotted **read-only** with a separate destination:

```bash
python reproduce.py analyze --suite all --source /path/to/existing/study --output review_outputs
python reproduce.py figures --source /path/to/existing/study --output review_outputs
```

The source must have the original `results/trajectories/<case>/` layout, including `config.json`, `operator.npz`, `segment_*.npz` and `completed.json`. No original absolute paths are embedded in this package. Original source-location labels in `source_provenance.json` are documentation only.

## Paper-to-code map

| Numerical part | Core implementation / configuration | Regenerated outputs |
| --- | --- | --- |
| §5, §6, Appendix A.1: synthetic trajectories, noise, modal estimation and tail selection | `study_learning.py`, `learning.py`, `config/training.json` | `data/<model>/training/`: clean/noisy trajectories, 12 learned coefficients, fitted tails and modal-validation scores |
| §6.1–6.4: two-wave initial states | `initial_conditions.py`, `models.py`, `solver.py` | `data/initial/<model>.npz` |
| Figures 1–4: four noise levels and clean profiles | `run_experiments.py`, `solver.py`, `_fftw_kernel.c` | Moving-frame trajectories; `<model>_main_heatmaps` and `<model>_main_profiles` |
| Tables 2–5: native integral variations | `native_invariants.py`, `paper_analysis.py` | `table2_kdv_invariants_pct.csv` through `table5_whitham_invariants_pct.csv` |
| Table 6: raw/aligned field errors | `study_analysis.py`, `paper_analysis.py` | `table6_field_errors_pct.csv` |
| Table 7 and Appendix A.2: field and integral refinement | Explicit pairs in `config/paper_map.json`; `paper_analysis.py` | `table7_refinement.csv`, `convergence_summary.csv`, `native_invariant_convergence_summary.csv` |
| Figures 5–8: alternative tails, noisy profiles and zero-tail methods | `shock_native.py`, `shock_kernel.c`, `paper_figures.py` | `<model>_appendix_heatmaps`, `<model>_appendix_profiles`, `<model>_zero_profiles` |
| Table 8 / Appendix A.7: band/tail ablations | `study_learning.multiplier`, `config/paper_map.json` | `table8_ablations.csv` |
| Additional CSV: full-symbol controls, ETD–WENO zero-tail ablations and refinement | `etd_shock.py`, `etd_shock_kernel.c`, `zero_solvers.py` | `additional_ablations.csv` and convergence tables |

All `.py` and `.c` files above live in `src/`. Figures are generated on demand; none are shipped. `paper_figures.py` retains the original panel routines and creates the constituent panels rather than rebuilding the manuscript PDF. Tables are numerical CSVs rather than a manuscript typesetting dependency.

`config/cases.json` contains exact saved production settings. `paper_map.json` records the 48 displayed trajectories, 238 refinement comparisons, and the requested-to-source mapping for mathematically identical ablation jobs. The printed Table 8 has five variants; the CSV also includes its full-symbol control. Missing zero-tail oracle-refit entries remain explicitly unavailable. No learned result is silently substituted for an unavailable experiment.

## Numerical protocol

The equation is

```text
u_t + ∂x(3 u² + f(D)u) = 0,     f(-k) = f(k),     f(0) = 0.
```

The reference symbols are `-k²` (KdV), `-|k|` (BO), `-(|k| coth|k| - 1)` (ILW, δ = 1), and `sqrt(tanh|k|/|k|) - 1` (Whitham, h = 1).

- **Training:** L = 40, T = 2, 16 random 12-mode trajectories; seed 20260828. Coefficient standard deviations are `s/m`, with s = 0.35/0.05/0.05/0.01. IFRK4 uses N = 128, dt = 0.002 for KdV and N = 512, dt = 0.001 for the other models. Observations use N = 128, save_dt = 0.01. Noise levels are 0/10/20/40%, with seed `10000 + 100*n`. These are fixed realizations, not an uncertainty ensemble.
- **Estimation:** remove spatial modes above 42; 21-point cubic Savitzky–Golay smoothing/differentiation; discard ten time samples at either end; fit the 12 real coefficients using both ± modes. KdV uses a fitted quadratic baseline plus linear residual interpolation; BO uses linear interpolation in |k|; ILW/Whitham use PCHIP in k².
- **Extrapolation:** zero, anchored linear, and power/coth/saturation families. Choose fitting widths 4/6/8 using the original two modal validation folds; refit and freeze before long-time simulation. No long-time trajectory is used to train the multiplier.
- **Propagation:** Fourier–Galerkin with the original de-aliasing mask and ETDRK4. Displayed reference/nonzero cases use N = 1024 and dt = 0.000625/0.00125/0.00125/0.0025 in model order. Read each exact job from `cases.json`, especially zero-tail/refinement jobs. Zero-tail WENO5 and Godunov use SSPRK3, N = 4096 and CFL = 0.25, retaining the Fourier nonlocal source. Godunov initial data are cell averages; the other methods use point samples. ETD–WENO supplementary jobs exponentiate the Fourier source and retain the original transport discretization.
- **Initial states:** KdV periodizes the line two-soliton formula with κ = (0.8, 0.45), centers (-15, 5), L = 60 and frame speed 1.5. BO/ILW superpose two periodic Petviashvili waves with speeds (1.2, 0.4), centers (-10, 10/3), L = 40 and frame speed 0.8. Whitham uses speeds (0.16, 0.04), centers (-7.5, 2.5), L = 30 and frame speed 0.1. Initial profiles are generated at N = 4096 before resampling.
- **Saved states:** 2005 actual frames for T = 1000: spacing 0.1 through t = 0.5, then 0.5. No state interpolation is used to manufacture snapshots. Integrals use the original 107-checkpoint subset and padding factor 8; H of the actual learned operator is also evaluated at every saved frame.
- **Errors:** percentages are `100*||u-reference||₂/||reference||₂`. Aligned error uses one global periodic translation (8× FFT search plus five Newton refinements), not independent shifts of individual waves. Integral variations are `100*max|I(t)-I(0)|/max(|I(0)|,1e-14)` over the specified checkpoints. Refinement uses the finer grid, retaining its unresolved modes, and a 0.1% field-agreement gate. Native-integral differences are scaled by the absolute initial value of the finer/smaller-step run.

## Fidelity and limitations

**An actual manuscript/code discrepancy is preserved explicitly:** Appendix A.1 states a Petviashvili tolerance of **2e-12**, while the production initial-data generator called it with **2e-11**. This release uses **2e-11**, reproducing the initial states that actually generated the paper's trajectories. It does not silently replace them with new profiles at the printed tolerance. The function's original default remains 2e-12; the production caller supplies 2e-11 explicitly.

The three C kernel bodies and the model, training and native-invariant formulas are carried over from the actual study. Changes concern portable paths, library discovery, a smaller run/analysis interface, and removal of unrelated audits, collision-identity tracking, video generation and obsolete experiments. Hashes of original source files and the target manuscript are recorded in `config/`.

The manuscript's qualifications remain applicable:

- Whitham saturation at 40% noise fails time/spatial refinement (about **119.3% / 123.2%** field differences); a completed finite-grid run is not a converged solution.
- ILW 40% field checks pass, but its higher integrals are more sensitive; BO 40% power has a reported C7 spatial difference of about **104.81%**.
- Long-time zero-tail spatial checks fail the 0.1% gate. Their large derivative-based quantities are finite-grid diagnostics, not evidence of continuum invariant conservation or soliton disappearance.
- Whitham max/min/TV/gradient-energy columns are **not conserved quantities**. Preserving M, P or the learned Hamiltonian does not imply small phase or waveform error.
- Different hardware, FFT libraries and compiler versions can change rounding, particularly in poorly resolved long-time cases. Exact bitwise T = 1000 agreement is not promised.

`analysis_scope.json` records which cases were analyzed. Unselected/unavailable ablations and refinement rows are marked explicitly; `pending.csv` records missing inputs. A partial subset or smoke run must not be presented as a full reproduction.

## Contents and provenance

This standalone folder contains only the CLI, numerical/analysis/plotting source, pinned dependencies, the small run configurations, and this README. All synthetic input data are reproducible; no external experimental dataset or original PDF is needed at runtime. The source study was `FourModels_Integrated_Study_20261024`; publication panels came from the numerical version retained in the 2026-10-29 manuscript and used by the 2026-10-30 v2 revision.

No license or manuscript authorship has been invented by this packaging step. Add the authors' chosen license/citation separately when appropriate.
