# KdV water waves — experimental profiles and periodic traveling waves

本仓库包含两组水波文献复现，以及一组四模型算子学习实验。要比较给定初始波形在不同传播距离处的变化，请从 `1974/` 开始。要比较 Euler、KdV 和 Whitham 模型的周期行波波形与波速，请从 `jcam/` 开始。四模型算子学习论文的核心数值代码在 `operator learning part 1/`。

| Study and guide | What the code computes | Default output |
|---|---|---|
| [1974 · Hammack–Segur experiments](1974/README.md) | Wave profiles at three stations in Lee (1980), Figure 6, using central, upper and lower reconstructions of each initial profile. | `1974/outputs/` |
| [JCAM · Borluk, Kalisch & Nicholls (2016)](jcam/README.md) | Nine periodic traveling-wave cases and their speed–height branches for the Euler, KdV and Whitham models. | `jcam/outputs/` |
| [Operator learning · Part 1](operator%20learning%20part%201/README.md) | KdV, BO, ILW and Whitham multiplier learning, long-time propagation, integral diagnostics, refinement and ablations for `main-5_integrated_SISC_v2.pdf`. | `operator learning part 1/outputs/` |

The `1974` and `jcam` implementations were reconstructed from the publications. Their reproducibility status is **PARTIALLY_REPRODUCED** because some historical inputs and numerical settings remain uncertain. Each study guide documents the assumptions and validation checks. The operator-learning folder packages the existing study's own core code and configurations; use its separate README and Python 3.12 environment. The setup and commands below apply to `1974` and `jcam`.

## Setup

Python 3.9–3.12 is the intended environment. The numerical code was tested with Python 3.9, NumPy 2.0.0, SciPy 1.13.1, Matplotlib 3.9.1 and Pillow 10.4.0. `1974` additionally requires `clang` or `gcc`; set `CC` to choose the compiler. The original-scan overlay option uses `pypdfium2`.

```bash
git clone https://github.com/andy-zhu-agent/kdv.git
cd kdv
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Commands below run from this repository's root. There are no absolute workstation paths, downloads, external source checkouts, bundled compiled libraries, or precomputed solution arrays required by the solvers.

## Check the installation

```bash
# Validate the supplied digitized inputs.
python 1974/run.py check-data
python jcam/run.py check-data

# Exercise both reduced models and the Euler solver at small amplitude.
python jcam/run.py smoke --output jcam/smoke_outputs
```

## Recompute the studies

```bash
# Recompute all nine Figure 6 scenario/model combinations and draw the profiles.
python 1974/run.py all

# Recompute all nine Euler cases, all 18 reduced-model profiles, and full branches.
python jcam/run.py all --branches
```

After the Figure 6 run, use the following command to overlay the results on a local copy of the Lee report. Printed page 50 corresponds to PDF page 56.

```bash
python 1974/run.py plot --paper /path/to/PB81211047.pdf
```

Generated files are written under the corresponding `outputs/` folder, which is ignored by Git. Use `--output /path/to/new-directory` to place them elsewhere. No solver rewrites the supplied core data or deletes existing files. For changed code/settings, use a fresh output directory.

The Lee runs are relatively small. The full JCAM study is a substantial computation: the strongest Euler case uses TFE order 1536 and approximately **5–6 GB of working memory**; allow **at least 8 GB of free memory** and several to tens of minutes depending on hardware. Families run sequentially. The smaller `smoke` command is for checking the installation. See the per-project READMEs for staged runs and resource details.

## Data and scientific interpretation

- All supplied reference curves are digitized from the published figures or extracted from their PDF vector paths. They are **not official instrument data or original author floating-point arrays**.
- Left-column `1974` inputs retain the readable negative tail. The right-column inputs retain the earlier positive-pulse truncation. These are deliberately different experiments.
- UQ upper/lower curves are conditional **pointwise input** percentiles. They are not experimental statistical confidence intervals, and their evolved solutions are not downstream confidence bounds.
- The JCAM reference is the independently computed **Euler model**, not a laboratory measurement. Mean/gauge conventions and unresolved printed/caption inconsistencies are documented in its README.
- No downstream curve is used to fit an input, phase shift, damping constant or wave speed.

Each project includes `data_manifest.json` with SHA-256 hashes and `data/provenance.json` with source attribution. Data hashes are checked before a run. Generated solutions include numerical residual/mass checks; rejected results are not silently accepted.

## Sources

1. Lee et al. (1980), *Distant and Local Tsunamis in Coastal Regions*, PB81-211047 / NSF/RA-800511, Chapter 3, Figure 6 and computational appendix. [NIST report](https://nehrpsearch.nist.gov/static/files/NSF/PB81211047.pdf).
2. Hammack and Segur (1974), *The Korteweg–de Vries equation and water waves. Part 2. Comparison with experiments*. The numerical inputs here were read from its reproduction in the Lee report.
3. Borluk, Kalisch and Nicholls (2016), *A numerical study of the Whitham equation as a model for steady surface water waves*, JCAM 296, 293–302. [DOI](https://doi.org/10.1016/j.cam.2015.09.018), [author PDF](https://homepages.math.uic.edu/~nicholls/papers/Final/whitkdv.jcam.pdf).
4. Nicholls and Reitich (2006), *Stable, high-order computation of traveling water waves in three dimensions*, European Journal of Mechanics B/Fluids 25, 406–424, including the half-height TFE parameterization.
