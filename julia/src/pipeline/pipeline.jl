"""
    Pipeline

Orchestration ported from `matlab/private/*.m` and the runner scripts under
`matlab/engines/{empirical,sensitivity,accuracy,smooth_coverage,reference_coverage}`.

MATLAB derives every path from the location of the staged engine files. Here each
runner takes the staged workspace folder `work` explicitly (created by
[`stage_workspace`](@ref)); the folder structure below `work` is the same as MATLAB's:

    work/data/...                       frozen inputs (copied once per run)
    work/SHA256SUMS.tsv                 manifest of inputs and Julia sources
    work/empirical/results/<kind>/<name>/<method>_B<B>/...
    work/sensitivity/results_robustness/<name>/...
    work/accuracy/accuracy_R1000/job_00001.jls ...
    work/smooth_coverage/dgp3_coverage_R400_B399/rep_0001/...
    work/reference_coverage/<design>/results/rep_0001/...

`.mat` files become `.jls` (Julia Serialization) with the same base names.
"""
module Pipeline

using ..Compat
using ..Calibration
using ..KinematicPathValues: kinematic_path_values
using ..EstimateMonthlyStateSpace: estimate_monthly_state_space
using ..EstimateAnnualStateSpace: estimate_annual_state_space
using ..BootstrapAnnualStateSpace: bootstrap_annual_state_space
using ..EstimateLocalQuadratic: estimate_local_quadratic
using ..EstimateQuadraticBenchmark: estimate_quadratic_benchmark
using ..EstimateBrokenTrendBenchmark: estimate_broken_trend_benchmark
using ..BootstrapBrokenTrendArma11: bootstrap_broken_trend_arma11
using ..SimulateTemperatureRecord: simulate_temperature_record
using ..SimulateIntegratedPath: SimulateIntegratedPath
using ..EstimateVelocityRwRobustness: estimate_velocity_rw_robustness
using ..WriteDiagnostics: write_diagnostics
using ..WriteSsParameterAppendixTables: write_ss_parameter_appendix_tables

using DataFrames, Dates, LinearAlgebra, Printf, Statistics

export stage_workspace, verify_engine_inputs, verify_snapshot, item_catalog,
       run_empirical, run_no_covariates, run_sensitivity, run_kernel_windows,
       write_parameter_tables, run_accuracy, collect_accuracy, make_design,
       run_smooth_coverage, run_smooth_coverage_ids, collect_smooth_coverage,
       validate_smooth_design, run_parametric_reference_study,
       collect_reference_coverage, estimate_item, reestimate, reestimate_all

include("workspace.jl")
include("empirical.jl")
include("sensitivity.jl")
include("accuracy.jl")
include("smooth_coverage.jl")
include("reference_coverage.jl")
include("collect.jl")
include("reestimate.jl")

end # module Pipeline
