# Fresh re-estimation of manuscript items (matlab/private/{item_catalog,
# estimate_item}.m and the 'reestimate' branch of replicate_item.m). The numerical
# results are written under outputs/reestimated/<RunID>/results with the same layout
# as outputs/saved; `Reporting.replicate(item; mode="reestimate")` then renders the
# figures and tables from them.

"Numbering of the compiled v60 main paper and supplement: `(items, titles)`."
function item_catalog()
    catalog = [
        "figure1" => "Mean-series recent paths",
        "figure2" => "Endpoint estimates by record and estimator",
        "figure3" => "Conditional continuations of the fitted warming paths",
        "FigureS1" => "Temperature records",
        "FigureS2" => "Climate covariates",
        "FigureS3" => "Mean full-sample paths",
        "FigureS4" => "NASA full-sample paths",
        "FigureS5" => "NOAA full-sample paths",
        "FigureS6" => "HadCRUT5 full-sample paths",
        "FigureS7" => "Berkeley Earth full-sample paths",
        "FigureS8" => "ERA5 full-sample paths",
        "FigureS9" => "Constant-rate and constant-acceleration continuations",
        "FigureS10" => "Simulation acceleration designs",
        "TableS1" => "Endpoint estimates and past-decade average acceleration",
        "TableS2" => "Conditional continuations to 1.5 degrees C",
        "TableS3" => "Conditional continuations to 2 degrees C",
        "TableS4" => "True estimand values in the simulation designs",
        "TableS5" => "Simulation root mean squared errors",
        "TableS6" => "Simulation biases and Monte Carlo standard errors",
        "TableS7" => "Coverage under the common NASA-smoothed path",
        "TableS8" => "Coverage under matching parametric warming paths",
        "TableS9" => "Annual-data robustness",
        "TableS10" => "Quadratic estimation-window sensitivity",
        "TableS11" => "Changepoint estimation-window sensitivity",
        "TableS12" => "Kernel bandwidth sensitivity",
        "TableS13" => "State-space smoothing sensitivity",
        "TableS14" => "State-space trend-order sensitivity",
        "TableS15" => "Alternative averaging intervals",
        "TableS16" => "Estimates without climate covariates",
        "TableS17" => "State-space dynamic parameters",
        "TableS18" => "Distributed-lag basis coefficients",
        "TableS19" => "Monthly residual variance scales",
        "TableS20" => "Monthly residual innovation variances",
        "TableS21" => "Implied distributed-lag weights",
        "TableS22" => "Standardized-innovation diagnostics",
        "TableS23" => "Changepoint bootstrap diagnostics",
    ]
    return first.(catalog), last.(catalog)
end

"""
    estimate_item(root, run, item; workers=1)

Stage the inputs once per run and fit every model the item needs, then export the
results to `run/results` (MATLAB `estimate_item`). Fits are cached per run, so items
that share models reuse them.
"""
function estimate_item(root::AbstractString, run::AbstractString, item::AbstractString; workers::Integer=1)
    work = stage_workspace(run; root=root)
    dest = mkpath_if(joinpath(run, "results"))
    emp = engine_dir(work, "empirical")
    methods = copy(ALL_METHODS)
    monthly = Int[]
    annual = robust = windows = params = noCov = accuracy = coverage = reference = false
    if item in ("figure1", "figure3", "FigureS9")
        monthly = [6]
    elseif item == "figure2"
        monthly = collect(1:6)
    elseif startswith(item, "FigureS")
        n = parse(Int, item[8:end])
        3 <= n <= 8 && (monthly = [[6, 1, 2, 3, 4, 5][n-2]])
    else
        n = parse(Int, item[7:end])
        if n == 1
            monthly = collect(1:6)
        elseif n in (2, 3)
            monthly = [6]
        elseif n in (5, 6)
            accuracy = true
        elseif n == 9
            annual = true
        elseif n in 10:14
            monthly = collect(1:5); methods = ["ss"]; robust = true
        elseif n == 15
            monthly = collect(1:5); windows = true
        elseif n == 16
            noCov = true
        elseif n == 7
            coverage = true
        elseif n == 8
            reference = true
        elseif n in 17:22
            monthly = collect(1:5); methods = ["ss"]; params = true
        elseif n == 23
            monthly = collect(1:6); methods = ["changepoint"]; annual = true
        end
    end
    # Data-only illustrations and design truth have no fitted estimator to rerun.
    item in ("FigureS10", "TableS4") && make_design(work, dest)
    for d in monthly
        run_empirical(work, d, 1999, workers, methods)
        collect_empirical(work, dest, "monthly", RECORD_NAMES[d], methods)
    end
    if annual
        am = item == "TableS9" ? copy(ALL_METHODS) : methods
        for d in 1:5
            run_empirical(work, d + 6, 1999, workers, am)
            collect_empirical(work, dest, "annual", RECORD_NAMES[d], am)
        end
    end
    if robust
        foreach(d -> run_sensitivity(work, d), 1:5)
        collect_robustness(work, dest)
    end
    if windows
        foreach(d -> run_kernel_windows(work, d), 1:5)
        collect_windows(work, dest)
    end
    if params
        write_parameter_tables(work)
        target = mkpath_if(joinpath(dest, "empirical", "validated_monthly", "parameters"))
        src = joinpath(engine_dir(work, "sensitivity"), "validated_monthly", "parameters")
        for f in readdir(src)
            endswith(f, ".csv") && cp(joinpath(src, f), joinpath(target, f); force=true)
        end
    end
    if noCov
        T = reduce(vcat_tables, [run_no_covariates(work, d, 1999, workers) for d in 1:6]; init=DataFrame())
        writetable(T, joinpath(mkpath_if(joinpath(dest, "no_covariates")), "Endpoint_Summary.csv"))
    end
    if accuracy
        run_accuracy(work, 1, 1, workers)
        status = collect_accuracy(work)
        status["accuracyComplete"] || error("Incomplete accuracy experiment.")
        target = mkpath_if(joinpath(dest, "simulations", "accuracy"))
        cp(joinpath(engine_dir(work, "accuracy"), "summary", "AccuracySummary.csv"), joinpath(target, "AccuracySummary.csv"); force=true)
    end
    if coverage
        run_smooth_coverage(work, 1, 1, workers)
        status = collect_smooth_coverage(work, 1)
        status["coverageComplete"] || error("Incomplete smooth-path experiment.")
        target = mkpath_if(joinpath(dest, "simulations", "smooth_coverage"))
        cp(joinpath(engine_dir(work, "smooth_coverage"), "summary", "CoverageSummary.csv"), joinpath(target, "CoverageSummary.csv"); force=true)
    end
    if reference
        study = engine_dir(work, "reference_coverage")
        for design in ("quadratic_truth", "changepoint_truth")
            run_parametric_reference_study(work, design, 1:400, workers)
        end
        target = mkpath_if(joinpath(dest, "simulations", "reference_coverage"))
        writetable(collect_reference_coverage(study, 1:400), joinpath(target, "Summary.csv"))
    end
    return dest
end

"""
    reestimate(item; run_id=nothing, workers=1, root=PACKAGE_ROOT) -> results folder

Re-estimate one manuscript item (e.g. `"TableS1"`, `"figure2"`) from the frozen data.
Results go to `outputs/reestimated/<run_id>/results`. Reuse a `run_id` to share fits
between items and to resume; give concurrent sessions distinct IDs. Start Julia with
`--threads=N` and pass `workers=N` to parallelise bootstrap draws and replications.
"""
function reestimate(item::AbstractString; run_id=nothing, workers::Integer=1, root::AbstractString=PACKAGE_ROOT)
    items, _ = item_catalog()
    item in items || error("Unknown item $item. See item_catalog().")
    run_id === nothing && (run_id = "run_" * Dates.format(now(), "yyyymmdd_HHMMSS_sss"))
    occursin(r"^[A-Za-z0-9_-]+$", run_id) || error("RunID may contain letters, numbers, underscores and hyphens only.")
    run = joinpath(root, "outputs", "reestimated", run_id)
    println("Re-estimation run: $run")
    dest = estimate_item(root, run, item; workers=workers)
    println("$item re-estimated: $dest")
    return dest
end

"`reestimate_all(; run_id, workers)` re-estimates every item in one shared run."
function reestimate_all(; run_id=nothing, workers::Integer=1, root::AbstractString=PACKAGE_ROOT)
    run_id === nothing && (run_id = "all_" * Dates.format(now(), "yyyymmdd_HHMMSS_sss"))
    items, _ = item_catalog()
    for item in items
        reestimate(item; run_id=run_id, workers=workers, root=root)
    end
end
