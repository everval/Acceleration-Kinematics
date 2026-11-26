# Conventional trend models may understate the current rate of global warming

Replication package for manuscript v60 by Mikkel Bennedsen and J. Eduardo Vera-Valdés. The monthly vintage ends in August 2026, with July endpoints for HadCRUT5 and the separately fitted arithmetic-mean series.

The package runs entirely in **Julia**, which is free and open source. No MATLAB licence is needed. The original **MATLAB** implementation, used to produce the published numbers, is kept in [`matlab/`](matlab/) as the reference. Both read the same frozen inputs in `data/` and the same archived estimates in `outputs/saved/`.

## Reproduce the paper in Julia

Install Julia 1.12 or later from [julialang.org](https://julialang.org/downloads/). Then, from the folder containing this README:

```sh
julia --project=julia -e 'using Pkg; Pkg.instantiate()'    # once; installs the pinned dependencies
julia --project=julia -e 'using KinematicsReplication; verify_snapshot(); run_all()'
```

The first command installs the exact package versions recorded in `julia/Manifest.toml`. The first run also precompiles the plotting library, which takes a few minutes. `run_all()` then renders all 13 figures and 23 supplementary tables from the archived estimates in about a minute. Output goes to `outputs/reproduced/julia/saved/`:

* figures as PDF and PNG;
* tables as CSV (unrounded), HTML and LaTeX (`booktabs` + `longtable`).

Individual items can be run from the Julia REPL (`julia --project=julia`):

```julia
using KinematicsReplication
const KR = KinematicsReplication
KR.figure3()              # one item, from outputs/saved
KR.TableS1()              # returns the numerical table as a DataFrame
replicate("FigureS4")     # equivalent generic form
validate_package()        # checksums, all 36 items, exports and manuscript anchors
```

### Re-estimate from the frozen data

```julia
# start Julia with: julia --project=julia --threads=8
using KinematicsReplication
const KR = KinematicsReplication
KR.TableS4("reestimate"; run_id="paper_run")                  # simulation truths
KR.figure3("reestimate"; run_id="paper_run", workers=8)       # four models fitted to the mean record
run_all("reestimate"; run_id="paper_run", workers=8)          # full production workload
validate_package("smoke")                                     # quick end-to-end check of fresh estimation
```

Re-estimation never reads `outputs/saved`. Each run stages its own copy of `data/` and writes fits, checkpoints, results, figures and tables to `outputs/reestimated/<run_id>/`. Reuse a `run_id` to share fits between items and to resume an interrupted run. Use distinct IDs for concurrent sessions. A run refuses to resume if the inputs or the Julia sources have changed.

How Julia re-estimates compare with the published (MATLAB) numbers:

* **Deterministic estimators match.** The quadratic and changepoint benchmarks with their HAC intervals, the local-quadratic estimates and the simulation designs agree to about 1e-8 or better.
* **Maximum-likelihood fits match to optimizer tolerance.** The state-space and random-walk velocity models agree to about 1e-5 or better.
* **Bootstrap intervals and Monte Carlo summaries match only statistically.** Every MATLAB seed is kept, but it seeds Julia's random number generator, so the draws differ. These numbers agree with the paper up to Monte Carlo error. Results do not depend on the number of threads.

Rendering from `outputs/saved` reproduces the published tables exactly: every supplementary table's HTML and LaTeX output is identical to MATLAB's, and the test suite checks this. See [`julia/README.md`](julia/README.md) for the engine-level interface and detailed verification.

Empirical bootstrap intervals use 1,999 draws where specified. Accuracy uses five designs with 1,000 replications each. S7 uses 400 outer records of the same smooth path for all four methods, with 399 inner draws for bootstrap intervals. S8 uses 400 records per matching parametric path and 399 inner draws for the changepoint intervals. The quadratic intervals use HAC inference. These are substantial computations. Allow write access and sufficient disk space for bootstrap checkpoints.

## Reproduce the paper in MATLAB

The published numbers were generated with MATLAB R2025b and reproduced with MATLAB R2026b.

### Requirements and setup

Both the saved and the re-estimation workflows need a Java Virtual Machine (JVM) inside MATLAB. The package uses it to compute SHA-256 checksums of the input files (`matlab/engines/methods/file_sha256.m`).

**Starting with R2026b, MATLAB no longer ships with a Java runtime.** Without one, every entry point stops at the input checksum step with:

```
This feature is attempting to execute Java code, but no runtime environment for Java applications has been found.
```

On R2026b, install OpenJDK once per user:

1. Open MATLAB and go to **Home → Add-Ons → Get Add-Ons**.
2. Search for **MATLAB Support for OpenJDK** and click **Install**. No administrator rights are needed. It installs for the current user only.
3. Restart MATLAB.
4. Check that it worked:

   ```matlab
   usejava('jvm')   % should return 1
   version -java    % shows the active Java runtime
   ```

   From a shell, `matlab -batch "disp(usejava('jvm'))"` should also print `1`.

Use `jenv` in MATLAB to see or switch the active runtime. To use a JDK you have already installed, set the `MATLAB_JAVA` environment variable in the shell that launches MATLAB. It overrides `jenv`. MathWorks lists OpenJDK 8, 11, 17, 21 and 25 as compatible with R2026b. On Linux, 17 or 21 is the safe choice. Earlier MATLAB releases bundle their own Java, so this step is not needed there.

Apart from the JVM, the saved workflow needs only base MATLAB with graphics export support. Re-estimation also needs:

- Optimization Toolbox and Statistics and Machine Learning Toolbox.
- Parallel Computing Toolbox, only if `Workers > 1`.
- `Workers` should match your cores and memory. Each worker is a separate MATLAB process.

Run MATLAB from `matlab/`. In batch mode, for example:
`matlab -batch "TableS4('reestimate',struct('Workers',6,'RunID','paper_run'))"`

### Render from the saved estimates

Open MATLAB in the folder containing this README and run

```matlab
cd matlab
verify_snapshot
figure3('saved')
TableS1('saved')
run_all('saved')
```

Each numbered entry point defaults to saved mode. Find PDF, PNG and editable FIG figures and HTML, CSV, MAT and LaTeX tables under `outputs/reproduced/saved`. To keep a figure open, use, for example, `figure3('saved',struct('Visible','on'))`.

### Re-estimate from the frozen data

```matlab
% From matlab/
runOptions = struct('Workers',1,'RunID','paper_run');
TableS4('reestimate',runOptions)  % Regenerate simulation truths first
figure3('reestimate',runOptions)  % Fit the four models to the arithmetic mean
run_all('reestimate',runOptions)  % Production workload
```

Fresh mode reads `data/` and the bundled engines in `matlab/engines/`. It writes to `outputs/reestimated/<RunID>/`, with the same reuse and resume rules as in Julia. A fresh fit can differ slightly with the optimizer, MATLAB release and worker count. Use different RunIDs for MATLAB and Julia runs.

For S7 and S8 the package includes the replication-level results as well as summaries. S7 uses the fixed integrated NASA path from manuscript DGP 3. S8 uses the quadratic and February 2014 broken-linear paths and the matching benchmark for each. The portable calibration uses a relative output directory. The public inputs preserve all estimation and simulation values. Unused third-party columns are marked missing, as detailed in [DATA_SOURCES.md](DATA_SOURCES.md).

## Package layout

| Location | Contents |
|---|---|
| `julia/` | Julia package `KinematicsReplication`: estimation engines (`src/methods`, `src/empirical`, `src/sensitivity`), orchestration (`src/pipeline`), figures and tables (`src/reporting`), tests and the independent audit |
| `matlab/` | Numbered MATLAB entry points, `run_all` and the validation commands |
| `matlab/engines/methods/` | Shared estimators, bootstrap routines and simulation path generators |
| `matlab/engines/empirical/` and `sensitivity/` | Monthly and annual fits, the no-covariate exercise and sensitivity analyses |
| `matlab/engines/accuracy/`, `smooth_coverage/` and `reference_coverage/` | Experiments for Tables S5–S6, S7 and S8, respectively |
| `data/` | Frozen analysis panels and model settings, including the shared simulation calibration in `Simulation/` |
| `outputs/saved/` | Numerical results used to render the published figures and tables |
| `validation/` | Independent Python audit |

Each re-estimation run verifies its input and source checksums before fitting. To resume, use the same package and RunID.

## Manuscript output map

The entry points have the same names in both languages: `figure1('saved')` in MATLAB is `KinematicsReplication.figure1()` in Julia.

| Entry point | Manuscript output |
|---|---|
| figure1 | Warming level, rate and acceleration for the mean record since 2000 |
| figure2 | Endpoint estimates and intervals by method and record |
| figure3 | Conditional continuations to 2 °C with a 1.5 °C inset |
| FigureS1, FigureS2 | Temperature observations and climate covariates |
| FigureS3–FigureS8 | Full-sample paths for mean, NASA, NOAA, HadCRUT5, Berkeley Earth and ERA5, in order |
| FigureS9 | Continuations including the two flexible constant-rate alternatives |
| FigureS10 | Simulation acceleration paths |
| TableS1 | Monthly endpoint and past-decade estimates |
| TableS2, TableS3 | Conditional 1.5 °C and 2 °C crossing dates |
| TableS4–TableS6 | Simulation truth, RMSE and bias |
| TableS7, TableS8 | Coverage under the smooth NASA path and matching parametric paths |
| TableS9 | Annual-data estimates |
| TableS10, TableS11 | Quadratic and changepoint starting-year sensitivity |
| TableS12, TableS13 | Nonparametric bandwidth and state-space smoothing sensitivity |
| TableS14 | Lower-order spline smoother |
| TableS15 | Alternative starting dates for average acceleration |
| TableS16 | Semiparametric estimates without climate covariates |
| TableS17, TableS18 | Dynamic parameters and covariate basis coefficients |
| TableS19, TableS20 | Monthly variance scales and residual innovation variances |
| TableS21–TableS23 | Lag weights, standardized-innovation diagnostics and changepoint-bootstrap diagnostics |

## Data, citation and verification

The primary inputs are the frozen monthly and annual analysis panels. The mean record is constructed after rebasing each product to a 1991–2020 mean of 0.88 °C. Monthly past-decade acceleration uses exactly 120 lags. The annual exercise ends in 2025. The simulation calibrations and annual smoothing parameters are fixed as in the manuscript. This package starts at the assembled analysis data. Provider downloads and upstream construction are described in [DATA_SOURCES.md](DATA_SOURCES.md).

See [VALIDATION.md](VALIDATION.md) for completed checks and the scope of execution testing. In Julia, `validate_package()` checks file integrity, regenerates all 36 items and verifies exported files and numerical anchors, and `validate_package("smoke")` exercises fresh estimation and simulation design. The MATLAB equivalents are `validate_package('saved')` and `validate_package('smoke')` from `matlab/`. Two independent audits refit the deterministic estimators without using the engines: `julia --project=julia julia/audit/check_numerics.jl` and `python validation/check_numerics.py` (NumPy and pandas). Neither workflow needs network access after installation.

## Licence and citation

The authors’ Julia, MATLAB and Python code and accompanying software documentation are available under the [MIT License](LICENSE). Keep the copyright and permission notices with copies or substantial portions of the software. Third-party observations in the panels and MATLAB calibrations retain the [data providers’ terms](DATA_SOURCES.md).

If you use the methods, code or results in research, please cite the paper. Manuscript v60 is titled *Conventional trend models may understate the current rate of global warming*. Its public preprint is cited under its arXiv title. [CITATION.cff](CITATION.cff) supplies this preferred citation.

Bennedsen, Mikkel, and J. Eduardo Vera-Valdés. 2026. “The kinematics of global warming: Semiparametric analysis of warming level, rate, and acceleration.” arXiv:2608.18298. [https://doi.org/10.48550/arXiv.2608.18298](https://doi.org/10.48550/arXiv.2608.18298)
