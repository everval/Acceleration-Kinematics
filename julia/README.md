# KinematicsReplication.jl

This is the Julia implementation of the replication package for *Conventional trend
models may understate the current rate of global warming* (Bennedsen and Vera-Valdés).
It covers the estimation engines, the rendering of all 13 figures (CairoMakie) and
23 supplementary tables (CSV, HTML, LaTeX), the validation commands and an
independent numerical audit, so the paper can be reproduced without MATLAB. The
MATLAB code in `../matlab/` remains the reference implementation that produced the
published numbers.

## Setup

```sh
cd julia
julia --project -e 'using Pkg; Pkg.instantiate()'
```

Tested with Julia 1.12.

## Reproducing the figures and tables

```julia
using KinematicsReplication
const KR = KinematicsReplication
run_all()                       # all 36 items from outputs/saved -> outputs/reproduced/julia/saved
KR.figure2()                    # one item; same names as the MATLAB entry points
KR.TableS7("reestimate"; run_id="paper_run", workers=Threads.nthreads())
validate_package()              # snapshot checksums, all items, exports, manuscript anchors
validate_package("smoke")       # also fresh estimation with three bootstrap draws
```

The reporting code (`src/reporting/`) only reads numerical results. It never fits a
model, so it renders the same way from `outputs/saved` and from a re-estimation run.
For every supplementary table, the HTML and LaTeX it writes from `outputs/saved` are
identical to MATLAB's, and `test/reporting_test.jl` checks this against stored MATLAB
output. The figures follow the MATLAB layouts, colours and annotations; the
typography is CairoMakie's.

## Independent audit (port of `validation/check_numerics.py`)

```sh
julia --project=julia julia/audit/check_numerics.jl
```

The audit refits the quadratic, changepoint and local-quadratic estimators from
scratch on the frozen monthly data. It checks all saved fit paths, the twelve
crossing dates and the simulation summaries against `outputs/saved`, with the same
tolerances as the Python script. It does not use the engines.

## Re-estimating from the frozen data

```julia
using KinematicsReplication
const KR = KinematicsReplication

KR.reestimate("TableS1"; run_id="paper_run", workers=Threads.nthreads())
KR.reestimate("figure3"; run_id="paper_run")
KR.reestimate_all(; run_id="paper_run")   # the full production workload
```

`KR.reestimate` only fits and exports numbers; `KR.replicate(item; mode="reestimate")`
(or `KR.TableS1("reestimate"; ...)`) also renders the item. Start Julia with `--threads=N` to run bootstrap draws and Monte Carlo replications in
parallel. Results go to `outputs/reestimated/<run_id>/results/` with the same files
and columns as `outputs/saved/`. As with the MATLAB package:

* A run stages its own copy of `data/` under `outputs/reestimated/<run_id>/work`.
* The manifest `SHA256SUMS.tsv` hashes both the staged inputs and the Julia sources.
* Reusing a `run_id` resumes, and reuses fits shared between items.
* A run refuses to resume if the inputs or the code have changed.

Lower-level entry points mirror the MATLAB engines one to one:

| MATLAB | Julia |
|---|---|
| `estimate_monthly_state_space(file, o)` | `KR.EstimateMonthlyStateSpace.estimate_monthly_state_space(file, o)` |
| `estimate_annual_state_space`, `bootstrap_annual_state_space` | `KR.EstimateAnnualStateSpace`, `KR.BootstrapAnnualStateSpace` |
| `estimate_local_quadratic`, `estimate_quadratic_benchmark`, `estimate_broken_trend_benchmark`, `bootstrap_broken_trend_arma11` | modules of the same names in CamelCase |
| `run_empirical(job, B, workers, methods)` | `KR.Pipeline.run_empirical(work, job, B, workers, methods)` |
| `run_sensitivity`, `run_kernel_windows`, `write_parameter_tables` | `KR.Pipeline.*(work, ...)` |
| `run_accuracy` / `collect_accuracy`, `run_smooth_coverage` / `collect_smooth_coverage`, `run_parametric_reference_study` | `KR.Pipeline.*(work, ...)` |

Options and results are `Dict{String,Any}`, with the MATLAB struct field names and
nesting. For example:

```julia
fit = KR.EstimateMonthlyStateSpace.estimate_monthly_state_space("data/Monthly_HadISST.csv", o)
fit["detail"]["NASA"]["pointEstimate"]["smoother"]["alphaSmooth"]   # 3 x T state path
```

Options can come straight from `data/Configuration.mat`:
`KR.Calibration.load_configuration("data/Configuration.mat")["monthly"]["NASA"]["ss"]`.

## How the port relates to the MATLAB results

* **Deterministic estimators match MATLAB.** These are the quadratic and changepoint
  benchmarks with their HAC intervals, the local-quadratic point estimates, the
  simulation designs and their truths. They agree with MATLAB and the archived
  numbers to about 1e-8 or better. `test/` holds the reference checks.
* **Maximum-likelihood fits match up to optimizer tolerance.** These are the monthly
  and annual state-space models and the random-walk velocity model. `fminsearch` is a
  line-by-line port of MATLAB's Nelder–Mead and follows the identical simplex path.
  `fminunc` (quasi-Newton) is replaced by Optim.jl's BFGS. The per-module test files
  record the differences found.
* **Random draws are statistically equivalent, not identical.** Every MATLAB seed
  (`rng(seed,'twister')`, `RandStream('mt19937ar','Seed',s)`) is kept, but it seeds
  Julia's Xoshiro generator instead. Bootstrap intervals and Monte Carlo summaries
  therefore agree with MATLAB only up to Monte Carlo error. Each draw owns its seed,
  so results do not depend on the number of threads.
* **Different file formats.** `.mat` checkpoints and caches become `.jls` files (Julia
  Serialization) with the same base names. CSV outputs keep MATLAB's file names and
  columns.
* **Rendering.** `paper_table` and `emit_table` are literal ports and give identical
  text. `paper_figure` is redrawn in CairoMakie, writing PDF and PNG (no `.fig`). Table
  `.mat` companions and `_provenance.mat` become `_provenance.txt`; the CSV holds the
  unrounded values.

## Verification summary (November 2026, MATLAB R2026b vs Julia 1.12)

| Component | Same parameters | Full refit vs archived `outputs/saved` |
|---|---|---|
| Quadratic / changepoint / kernel, all 6 monthly and 5 annual series | — | ≤ 8e-15. Break dates and HAC intervals are identical |
| ARMA(1,1) / AR(1) bootstrap-noise fits (`fminsearch`) | nll 1e-12 | phi, theta ≤ 5e-8 |
| Monthly state space | loglik 1e-11, paths 1e-12 | ≤ 7.5e-6. Julia's loglik is 5e-8 above MATLAB's own refit |
| Annual state space | loglik 5e-11, states 8e-12 | ≤ 1e-7. A bootstrap refit on the same pseudo-sample agrees to 1e-8 |
| Random-walk velocity model | loglik 2e-12 | ≤ 5e-6 |
| Parameter appendix / residual diagnostics writers | 1e-13, `.tex` byte-identical | — |
| Simulation designs (Table S4 truths, DGP paths) | — | ≤ 1e-14 |

**Where the state-space refits differ.** They differ from MATLAB only where the
likelihood is flat. MATLAB's `fminunc` stops with exit flag 5, slightly short of the
optimum. Julia reports exit flag 2, and the pipeline only requires a flag above 0.

**Speed.** The Julia engines run about 2–8× faster than MATLAB. For example, a
monthly state-space bootstrap refit takes about 5.6 s in Julia against about 43 s in
MATLAB.

## Tests

```sh
julia --project=julia julia/test/runtests.jl
```

The tests compare against reference numbers produced by MATLAB R2026b and against
`outputs/saved`; they do not need MATLAB.
