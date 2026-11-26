# Sensitivity runners: engines/sensitivity/{run_sensitivity, run_kernel_windows,
# write_parameter_tables}.m

"Load the saved baseline fit of a monthly method (`<method>_B1999/CompletedFit.jls`)."
load_baseline_fit(work, name, method) =
    load_checkpoint(joinpath(work, "empirical", "results", "monthly", name, "$(method)_B1999", "CompletedFit.jls"))["fit"]

"""
    run_sensitivity(work, d)

Tables S10–S14 robustness fits for record `d` (1:5): state-space smoothing multiples,
kernel bandwidths, quadratic and changepoint estimation windows, the random-walk
velocity model, and point contrasts for alternative averaging windows.
"""
function run_sensitivity(work::AbstractString, d::Integer)
    base = engine_dir(work, "sensitivity")
    snapshot = verify_engine_inputs(work)
    name = RECORD_NAMES[d]
    input = joinpath(data_dir(work), "Monthly_HadISST.csv")
    L = load_baseline_fit(work, name, "ss")
    E = L["detail"][name]
    ref = L["options"]
    t = vec(E["sampleData"]["t"])
    T0 = t[end-120]
    @assert abs(t[end] - T0 - 10) < 1e-8
    R = DataFrame()
    out = joinpath(base, "results_robustness", name)
    for mult in (0.5, 0.75, 1, 1.5, 2)
        o = merge_opts(ref, nothing)
        setopt!(o, 0, "bootstrap", "B"); setopt!(o, false, "bootstrap", "useParallel")
        setopt!(o, 1, "bootstrap", "nWorkers"); setopt!(o, false, "bootstrap", "pathBands")
        setopt!(o, E["pointEstimate"]["paramsHat"]["q"] * mult^2, "stateSpace", "fixedQ")
        o["outputDir"] = joinpath(out, "ss_sigma_" * gstr(mult))
        fit = cached_empirical_fit(estimate_monthly_state_space, input, o, snapshot)
        G = fit["detail"][name]
        @assert G["pointEstimate"]["exitflag"] > 0
        row = empirical_summary_rows(name, "ss", G, 0)
        row.Variant = fill("sigma_" * gstr(mult), 4)
        R = vcat_tables(R, row)
    end
    for h in 15:5:35
        o = opts("datasets" => [name], "seed" => 550000 + d, "rebaseData" => true,
                 "outputDir" => joinpath(out, "kernel_h$h"),
                 "kernel" => opts("bandwidthYears" => h, "averageStartYear" => T0, "trailingMonths" => 60),
                 "bootstrap" => opts("B" => 0, "ciAlpha" => 0.1, "useParallel" => false, "verboseEvery" => 0))
        fit = cached_empirical_fit(estimate_local_quadratic, input, o, snapshot)
        row = empirical_summary_rows(name, "kernel", fit["detail"][name], 0)
        row.Variant = fill("bandwidth_$h", 4)
        R = vcat_tables(R, row)
    end
    for year in (1950, 1960, 1970, 1980, 1990), method in ("quadratic", "changepoint")
        o = opts("datasets" => [name], "rebaseData" => true, "inference" => opts("ciLevel" => 0.9),
                 "outputDir" => joinpath(out, "$(method)_start$year"))
        if method == "quadratic"
            o["quadratic"] = opts("windowStartYear" => year, "hacLagMonths" => 24)
            fun = estimate_quadratic_benchmark
        else
            o["broken"] = opts("windowStartYear" => year, "hacLagMonths" => 24, "minSegmentMonths" => 60,
                               "candidateStepMonths" => 1)
            fun = estimate_broken_trend_benchmark
        end
        fit = cached_empirical_fit(fun, input, o, snapshot)
        row = empirical_summary_rows(name, method, fit["detail"][name], 0)
        row.Variant = fill("start_$year", 4)
        R = vcat_tables(R, row)
    end
    writetable(R, joinpath(out, "Summary.csv"))
    o = opts("datasets" => [name], "rebaseData" => true, "outputDir" => joinpath(out, "velocity_rw"),
             "covariates" => ref["covariates"], "figure" => opts("visible" => "off"))
    cached_empirical_fit(estimate_velocity_rw_robustness, input, o, snapshot)
    # Alternative windows: point contrasts from the same corrected fitted path.
    z = E["pointEstimate"]["smoother"]["alphaSmooth"]
    A = DataFrame()
    for year in (2010, 2012, 2014, 2015, 2016, 2018, 2020)
        i = findfirst(>=(year), t)
        a = 100 * (z[2, end] - z[2, i]) / (t[end] - t[i])
        A = vcat_tables(A, DataFrame(Dataset=name, RequestedT0=year, ActualT0=t[i], EndTime=t[end], Estimate=a))
    end
    writetable(A, joinpath(out, "AlternativeWindows_SS_Points.csv"))
    return R
end

"""
    run_kernel_windows(work, d)

Table S15 kernel intervals for alternative averaging start years, reusing the
baseline kernel bootstrap draws (only the contrast changes).
"""
function run_kernel_windows(work::AbstractString, d::Integer)
    base = engine_dir(work, "sensitivity")
    snapshot = verify_engine_inputs(work)
    input = joinpath(data_dir(work), "Monthly_HadISST.csv")
    name = RECORD_NAMES[d]
    L = load_baseline_fit(work, name, "kernel")
    rows = DataFrame()
    for year in (2010, 2012, 2014, 2015, 2016, 2018, 2020)
        o = merge_opts(L["options"], nothing)
        setopt!(o, year, "kernel", "averageStartYear")
        o["outputDir"] = joinpath(base, "results_kernel_windows", name, "since_$year")
        fit = cached_empirical_fit(estimate_local_quadratic, input, o, snapshot)
        E = fit["detail"][name]
        Rf = L["detail"][name]
        maximum(abs.(E["bootstrapStats"] .- Rf["bootstrapStats"])) < 1e-10 ||
            error("Endpoint draws changed when only the contrast changed.")
        A = E["averageAcceleration"]
        rows = vcat_tables(rows, DataFrame(Dataset=name, RequestedT0=year, ActualT0=E["actualT0"],
                                           EndTime=E["sample"]["t"][end], Estimate=A["estimate"],
                                           CILow=A["ci_low"], CIHigh=A["ci_high"]))
    end
    writetable(rows, joinpath(base, "AlternativeWindows_Kernel_$name.csv"))
    return rows
end

"""
    write_parameter_tables(work)

Tables S17–S22: combine the five baseline monthly state-space point fits and write the
parameter appendix and residual-diagnostic CSVs.
"""
function write_parameter_tables(work::AbstractString)
    base = engine_dir(work, "sensitivity")
    names = RECORD_NAMES[1:5]
    detail = Opts()
    local options
    for name in names
        L = load_baseline_fit(work, name, "ss")
        E = merge_opts(L["detail"][name], nothing)
        delete!(E, "bootstrap")
        detail[name] = E
        options = merge_opts(L["options"], nothing)
    end
    options["datasets"] = names
    folder = mkpath_if(joinpath(base, "validated_monthly", "parameters"))
    input = joinpath(folder, "Combined_Monthly_Point_Fits.jls")
    save_checkpoint(input, Opts("detail" => detail, "opts" => options))
    write_ss_parameter_appendix_tables(input, Opts("outputDir" => folder))
    write_diagnostics(input, joinpath(folder, "ResidualDiagnostics.csv"))
    println("Updated all baseline SS parameter and residual-diagnostic tables.")
end
