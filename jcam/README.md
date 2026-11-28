# JCAM (2016): periodic Euler / Whitham / KdV traveling waves

Reconstruction of Borluk, Kalisch and Nicholls, *A numerical study of the Whitham equation as a model for steady surface water waves*, JCAM 296 (2016), 293–302, DOI [10.1016/j.cam.2015.09.018](https://doi.org/10.1016/j.cam.2015.09.018).

This is a **steady periodic traveling-wave** problem. There is no measured time-dependent initial pulse. Wave number `k`, crest-to-trough height `H`, the branch convention and gauge determine each requested numerical state. Euler is the theoretical reference, not experimental data.

| Paper figure | `k` | Wavelength | Heights `H` |
|---|---:|---|---|
| 1(b–d) | 2 | pi | .131, .266, .400 |
| 2(b–d) | 1 | 2pi | .204, .412, .620 |
| 3(b–d) | .5 | 4pi | .192, .3852, .5799 |

## Commands

From the repository root:

```bash
python jcam/run.py check-data
python jcam/run.py smoke --output jcam/smoke_outputs
python jcam/run.py all --branches
```

The full command computes all nine Euler profiles, 18 reduced-model profiles and the branch curves, then generates comparison metrics and plots under `jcam/outputs/`. **The repository contains no saved numerical solutions or images.** The bundled numeric reference curves are from the published PDF.

For staged runs, keep the same output directory:

```bash
python jcam/run.py reduced --branches
python jcam/run.py euler --family k2 --branches
python jcam/run.py euler --family k1_small
python jcam/run.py euler --family k1_large --branches
python jcam/run.py euler --family k0.5 --branches
python jcam/run.py plot
```

`analyze` recomputes the tables without plotting. Repeating an Euler or reduced stage recalculates that stage; it is not a restart/checkpoint reader. Use a new `--output` directory after changing code or settings. The output identity check prevents mixing implementation versions.

## Numerical methods

**KdV / Whitham.** Cosine midpoint collocation and analytic-Jacobian Newton solve

```text
L u + (3/4) u^2 - c_raw u = 0,
u(0) - u(pi) = H.
```

The KdV cosine multiplier is `1-(m*k)^2/6`; Whitham uses `sqrt(tanh(m*k)/(m*k))`, with its zero-mode limit equal to 1. Continuation starts from a small cosine wave and proceeds in height. After solving the zero-integration-constant raw equation, the reduced wave is shifted to zero mean with `c = c_raw - 1.5*raw_mean`. Both raw and shifted quantities are saved. Independent cnoidal KdV speeds are checks, not substitutes for Newton/collocation.

The default uses 512 cosine points. The steep Whitham branch endpoints increase to 1024/1536/2048 if required by the oversampled residual check. The requested endpoint is the endpoint actually drawn in the published branch, not an asserted mathematical highest wave. Failure is reported rather than drawing an unaccepted continuation.

**Euler.** Transformed Field Expansions (TFE), Fourier horizontal differentiation and three Legendre/GLL spectral elements vertically, with physical depth and gravity equal to 1. The mapped domain is `-1 <= y <= 0`; the physical bed is impermeable. This is the full-depth special case of the transparent lower-boundary formulation. The free-surface equations use the physically consistent signs derived from equations (2.2)–(2.4).

Euler uses the `Q=0` Bernoulli gauge and generally has a nonzero mean surface. Its surface and potential field are solved independently, not supplied from KdV. The linear first harmonic is the TFE seed. Direct half-height parameterization follows the underlying Nicholls–Reitich (2006) method. The long-wave case uses the previously declared analytic amplitude map `H/2 = scale*eps/sqrt(1-eps^2)`.

| Euler family | TFE order | Fourier points | GLL degree per element | Amplitude parameter |
|---|---:|---:|---:|---|
| `k2` | 384 | 1024 | 32 | direct half-height, scale .2 |
| `k1_small` | 256 | 768 | 32 | direct half-height, scale 1 |
| `k1_large` | **1536** | **1152** | **36** | direct half-height, scale .31 |
| `k0.5` | 448 | 1152 | 28 | mapped half-height, scale .16 |

These are **our documented converged reconstruction settings**, not numerical values supplied by the authors. The strongest `k=1,H=.620` case uses the later accepted high-order implementation; the early failed field is not bundled or substituted.

`code/tfe.py` uses algebraically equivalent memory-efficient convolutions/FFT synthesis. Both direct and mapped coefficient recurrences were compared with the earlier implementation before packaging. The full strongest case requires approximately 5–6 GB of working memory; allow at least 8 GB free. Run stages sequentially. Timing depends strongly on hardware and BLAS configuration; one BLAS thread avoids excessive overhead for these sizes.

## Validation

`data/cases.json` defines the cases and acceptance thresholds. Checks include surface kinematic and Bernoulli residuals, bed condition, physical Laplace residual, wave height, weak residual and oversampled checks. The strongest repaired profile also compares TFE orders 1408 and 1536. A result failing acceptance is saved as failed and stops the run.

`smoke` tests both reduced models and both Euler amplitude gauges at small amplitude. It validates installation and basic equations, **not all nine target cases**.

Generated `comparison_metrics.csv` distinguishes:

1. Our model versus our independently computed Euler solution.
2. Our model versus the published curve of the same model.
3. Published model versus published Euler, computed here from extracted vectors.

These relative L2 errors are calculated by this code; they are not author-reported scalar errors. The common comparison interval is stored. To match the paper's coordinate convention, every computed periodic profile is shifted by the same known half-period to put the crest at `lambda/2`; no data-dependent phase optimization is performed.

## Known qualifications

- The original author code, floating-point arrays and exact numerical settings were not recovered.
- The printed (2.6)/(2.7) signs and (5.4) dispersion coefficient are inconsistent with the governing equations elsewhere. The implementation follows the consistent equations; this is not evidence that the authors' programs used the printed inconsistencies.
- Euler's `Q=0` gauge and the reduced models' zero-mean convention are kept explicit. Caption mean/speed ambiguities remain.
- Continuation in height, amplitude gauges, tolerances and resolutions are declared choices; they are not presented as identical author settings.
- The published Figure 2(d) Whitham curve has height approximately .59983, although its caption states .620. The target computation retains .620 and does not fit that discrepancy away.
- The physical reference is finite-depth Euler. No independent conformal solution is substituted for a failed TFE result.

`data/published/` contains only the 36 curve/branch CSVs extracted from the PDF's vector paths. Columns are `(x,y)` for wave profiles and `(c,H)` for branches, with the latter still named `x,y` in the source CSVs. They are figure representations, not author arrays. Source identifiers and hashes are in `data/provenance.json` and `data_manifest.json`.
