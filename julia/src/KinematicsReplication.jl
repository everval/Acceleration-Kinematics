"""
    KinematicsReplication

Julia port of the estimation engines of the replication package for
"Conventional trend models may understate the current rate of global warming"
(Bennedsen and Vera-Valdés). See `julia/README.md`.
"""
module KinematicsReplication

include("compat.jl")
using .Compat

# --- shared methods (leaf helpers first) -----------------------------------
include("methods/kinematic_path_values.jl")
include("methods/bootstrap_path_intervals.jl")
include("methods/arma11_profile_nll.jl")
include("methods/fit_arma11_bootstrap_noise.jl")
include("methods/fit_ar1_bootstrap_noise.jl")
include("methods/simulate_arma11_stationary.jl")
include("methods/fit_broken_trend_grid.jl")
include("methods/estimate_quadratic_benchmark.jl")
include("methods/estimate_broken_trend_benchmark.jl")
include("methods/bootstrap_broken_trend_arma11.jl")
include("methods/estimate_local_quadratic.jl")
include("methods/estimate_monthly_state_space.jl")
include("methods/calibration.jl")
include("methods/simulate_integrated_path.jl")
include("methods/simulate_temperature_record.jl")

# --- empirical ---------------------------------------------------------------
include("empirical/estimate_annual_state_space.jl")
include("empirical/bootstrap_annual_state_space.jl")

# --- sensitivity ---------------------------------------------------------------
include("sensitivity/estimate_velocity_rw_robustness.jl")
include("sensitivity/write_diagnostics.jl")
include("sensitivity/write_ss_parameter_appendix_tables.jl")

# --- pipeline (staging, runners, collectors, simulation studies) --------------
include("pipeline/pipeline.jl")

# --- reporting (figures, tables, entry points) --------------------------------
include("reporting/reporting.jl")

using .Pipeline: item_catalog, verify_snapshot, reestimate, reestimate_all
using .Reporting: replicate, run_all, validate_package
export replicate, run_all, validate_package, verify_snapshot, item_catalog,
       reestimate, reestimate_all

# One function per manuscript item, as in the MATLAB package:
# `TableS1()` renders from outputs/saved, `TableS1("reestimate"; run_id, workers)`
# re-estimates first. Call them qualified, e.g. `KinematicsReplication.figure3()`.
for item in first(item_catalog())
    @eval $(Symbol(item))(mode::AbstractString="saved"; kw...) = replicate($item; mode=mode, kw...)
end

end # module
