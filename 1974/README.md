# 1974 experimental waves / Lee (1980), Figure 6

`1974` names the experimental comparison. The evolution equation and printed difference stencil come from **Lee (1980)**, not a claim to reproduce a separate 1974 computer program.

## Included experiment

Three scenarios (`central`, `upper`, `lower`), with outputs at propagation distances `s=(x-b)/d=0,180,400`:

| Input side | Input source | Tail treatment | Models |
|---|---|---|---|
| `left` | Experimental first-row curve in Figure 6 | All readable positive **and negative** samples retained | Viscous |
| `right` | Author-computed first-row curve in Figure 6 | Positive pulse; negative values/tail excluded as in the previous reconstruction | Viscous and inviscid |

The signed left study deliberately differs from Lee's stated negative-tail cut. Its default inputs and computed curves reproduce the numerical content of the `left_signed_3x3` deliverable. The right inputs reproduce the right-column curves of the earlier `figure6_three_scenarios` deliverable. The code recomputes all nine scenario/model combinations; it does not load saved solutions.

## Commands

From the repository root:

```bash
python 1974/run.py all
python 1974/run.py plot --paper /path/to/PB81211047.pdf

# Rebuild all six frozen UQ inputs from their upstream digitizations.
# The generated copies are compared with the supplied inputs; data/ is not modified.
python 1974/run.py prepare-inputs

# Original nominal grid, and numerical refinement checks in separate outputs.
python 1974/run.py all --grid 240 --output 1974/outputs/paper240
python 1974/run.py solve --grid 1920 --output 1974/outputs/grid1920
python 1974/run.py solve --grid 3840 --half-dt --output 1974/outputs/half_dt
```

Without a PDF, `all` draws clean physical-coordinate comparisons from the bundled numeric traces. With `--paper`, PDF page 56 is rendered at scale 4 and mapped back to the frozen original axes. An existing rendering can instead be supplied with `--background /path/to/page56.png`. **No source image/PDF is bundled.**

Original-scan plotting generates `outputs/figures/left_signed_3x3.png` and a three-page `figure6_three_scenarios.pdf`, among other newly generated files. Its right column uses exactly the preserved right inputs, reference traces and stencil; its left column uses the signed experiment. In the isolated left-panel figure, the original shared-boundary right-column `-20` label is replaced by the left coordinate `50`; no waveform ink is altered. A PDF rendering/font-library version can change raster pixels even when the numerical curves are identical.

## Variables and equation

`q=t*sqrt(g/d)-(x-b)/d`, `s=(x-b)/d`, and `u=eta/d` are the plotting/physical variables. The solver uses

```text
delta = d/L
H = u/epsilon
xi = -delta*q
tau = epsilon*delta*s
H_tau + (3/2) H H_xi + (kappa/6) H_xixixi = -alpha H
```

The printed three-level interior stencil is implemented in `code/lee_stencil.c`. RK4 supplies the first time level; the remote computational boundary is periodic. These startup and boundary choices were not recovered from author code. Internal viscous diffusion is set to zero, as allowed in the report.

The frozen physical parameters in `data/parameters.json` include `d=0.05 m`, `L=1.61 m`, `g=9.81 m/s²`, `nu=9.290304e-7 m²/s`, `epsilon=.046`, and `W=.394 m`. The viscous branch applies `alpha=.5576594663996027`, including the declared sidewall factor; the inviscid branch uses zero damping. The exact coefficient used by the historical Figure 6 program remains unknown.

The nominal paper grid is `N=240`, `dxi=.1`, `dtau=.00025`, domain width 24. The default is the same stencil refined to `N=3840`, `dxi=.00625`, with a smaller stable step. **The refined grid is not the original grid.** Outputs store `q`, `u`, `stations`, `N`, `dxi`, and `dtau`; rows of `u` correspond to `0,180,400d`.

## Core data and UQ

- `data/initial/`: six frozen input CSVs, columns `q,eta_over_d`.
- `data/trace/`: upstream and downstream reference coordinates, original pixel coordinates and reading/occlusion flags. Downstream curves are for comparison only.
- `data/calibration/`: per-panel affine maps and frame measurements, determined from axes rather than fitting waves.
- `code/prepare_inputs.py`: reproduces input processing and 6000-draw conditional digitization percentiles, with fixed seeds.

For the signed left input, 552 readable knots include 166 negative values. Two additional recorded columns overlap the frame and are not uniquely interpretable as wave ink; they remain in the raw trace. The last readable height is held to `q=52`, then connected smoothly to zero at `q=72`. This **unobserved exterior is an assumption**, not additional experimental data. Before the first readable sample, a short PCHIP connection joins the zero exterior. All readable signed knots are retained.

Uncertainty includes a shared uniform ink-location displacement, Gaussian horizontal-axis fit perturbations, zero-line displacement and ordinate-scale perturbation. It excludes instrument error and unmodeled print distortion. Pointwise 2.5/97.5 percentiles are widened where necessary to contain the nominal curve. Upper means numerically higher, including a less-negative tail; it does not imply an upper downstream solution.

## Validation and limits

Every run checks mass balance against the damping law and records input/kernel/parameter hashes. The release was tested by recomputing the six inputs and all nine default numerical runs, then comparing them with the previously validated arrays. This tests packaging integrity; it does not establish agreement with all measured downstream features.

The remaining waveform/arrival-time differences must not be removed by fitting downstream phase shifts. Initial digitization, unknown historical settings, model approximation and numerical error are distinct issues. The supplied CSVs are figure-derived reconstructions, **not official 1974 instrument data**.
