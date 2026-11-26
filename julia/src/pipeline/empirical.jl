# Empirical runners: engines/empirical/{prepare_empirical, cached_empirical_fit,
# compare_fit_settings, run_empirical, run_no_covariates, velocity_window_intervals,
# empirical_summary_rows}.m

const RECORD_NAMES = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5", "Mean"]
const ALL_METHODS = ["ss", "kernel", "quadratic", "changepoint"]

"Read-only preflight of the staged empirical inputs. Returns `(snapshot, C)`."
function prepare_empirical(work::AbstractString)
    snapshot = verify_engine_inputs(work)
    data = data_dir(work)
    C = load_configuration(joinpath(data, "Configuration.mat"))
    M = readtable(joinpath(data, "Monthly_HadISST.csv"))
    A = readtable(joinpath(data, "Annual_HadISST.csv"))
    @assert maximum(abs.(diff(M.t) .- 1 / 12)) < 1e-8 && all(diff(A.year) .== 1) && A.year[end] == 2025
    for j in 1:5
        name = C["names"][j]
        sel = (A.year .>= 1991) .& (A.year .<= 2020)
        @assert abs(mean(A[sel, name]) - 0.88) < 1e-12
        @assert !Bool(C["annual"][name]["ss"]["rebaseData"])
        @assert C["annual"][name]["ss"]["stateSpace"]["fixedQ"] == C["monthly"][name]["fixedQReference"]
    end
    @assert occursin("Ordinary HadISST", C["indexConvention"])
    println("PASS: verified empirical inputs; 6 monthly and 5 annual records.")
    return snapshot, C
end

# --- cached fits --------------------------------------------------------------------

"Julia source file that defines `fun` (hashed into the cache key, like `which(func2str(fun))`)."
source_file(fun) = String(first(methods(fun)).file)

"""
    cached_empirical_fit(fun, input, o, snapshot) -> fit

Reuse `o["outputDir"]/CompletedFit.jls` when its key (input hash, options, estimator
source hash, run snapshot) matches; otherwise fit and save atomically.
"""
function cached_empirical_fit(fun, input::AbstractString, o::AbstractDict, snapshot::AbstractString)
    mkpath_if(o["outputDir"])
    file = joinpath(o["outputDir"], "CompletedFit.jls")
    key = Opts("inputSHA" => file_sha256(input), "options" => o,
               "sourceSHA" => file_sha256(source_file(fun)), "packageSHA" => snapshot)
    if isfile(file)
        L = load_checkpoint(file)
        ok, d = compare_fit_settings(key, L["key"])
        ok || error("Cached inputs/options differ. Preserve output; use a new package/folder.\n" * join(d, "\n"))
        println("Reusing completed fit: $file")
        return L["fit"]
    end
    started = time()
    fit = fun(input, o)
    save_checkpoint(file, Opts("key" => key, "fit" => fit, "seconds" => time() - started))
    return fit
end

"""
    compare_fit_settings(requested, saved) -> (compatible, differences)

Only compares completed whole-fit caches. Output folder and worker settings do not
change a stored result and are ignored.
"""
function compare_fit_settings(requested, saved)
    d = compare_fields(scientific_key(requested), scientific_key(saved), "key")
    return isempty(d), d
end

function scientific_key(key)
    (key isa AbstractDict && haskey(key, "options")) || return key
    key = merge_opts(key, nothing)
    o = key["options"]
    delete!(o, "outputDir")
    if haskey(o, "bootstrap") && o["bootstrap"] isa AbstractDict
        delete!(o["bootstrap"], "useParallel")
        delete!(o["bootstrap"], "nWorkers")
    end
    return key
end

function compare_fields(a, b, path)
    out = String[]
    if a isa AbstractDict && b isa AbstractDict
        for f in sort(collect(union(keys(a), keys(b))))
            p = path * "." * f
            if !haskey(a, f)
                push!(out, "$p: present only in saved key")
            elseif !haskey(b, f)
                push!(out, "$p: present only in requested key")
            else
                append!(out, compare_fields(a[f], b[f], p))
            end
        end
    elseif !isequaln_opts(a, b)
        brief(v) = (s = repr(v); length(s) > 180 ? s[1:177] * "..." : s)
        push!(out, "$path: saved=$(brief(b)); requested=$(brief(a))")
    end
    return out
end

# --- shared row builders ----------------------------------------------------------------

"""
    velocity_window_intervals(E, name, folder) -> DataFrame

Average-acceleration windows from paired errors of the same bootstrap paths (no
refitting). Writes `AverageAcceleration_Windows.csv`.
"""
function velocity_window_intervals(E::AbstractDict, name::AbstractString, folder::AbstractString)
    t = vec(E["sampleData"]["t"])
    v = 10 .* vec(E["pointEstimate"]["smoother"]["alphaSmooth"][2, :])
    Bd = E["bootstrap"]["pathBands"]
    e = Bd["velocityErrors"]
    valid = Bool.(vec(Bd["validPathDraws"]))
    starts = [t[end-120], 2010, 2012, 2014, 2015, 2016, 2018, 2020]
    rows = DataFrame()
    for (j, s0) in enumerate(starts)
        i = findfirst(>=(s0 - 1e-9), t)
        elapsed = (t[end] - t[i]) / 10
        point = (v[end] - v[i]) / elapsed
        errors = (e[end, valid] .- e[i, valid]) ./ elapsed
        ci = point .- prctile(errors, [95, 5])
        if j == 1
            label = "past_decade"
            @assert abs(elapsed - 1) < 1e-8
            @assert maximum(abs.(ci .- [Bd["low"][end, 4], Bd["high"][end, 4]])) < 1e-10
        else
            label = "since_" * gstr(s0)
        end
        rows = vcat_tables(rows, DataFrame(Dataset=String(name), Window=label, ActualT0=t[i], EndTime=t[end],
                                           Estimate=point, CILow=ci[1], CIHigh=ci[2], ValidDraws=sum(valid)))
    end
    writetable(rows, joinpath(folder, "AverageAcceleration_Windows.csv"))
    return rows
end

"Four summary rows (x, v, a, average_a) for one fitted method (empirical_summary_rows.m)."
function empirical_summary_rows(name, method, E, B)
    lo = fill(NaN, 4); hi = fill(NaN, 4)
    breakDate = NaN; exitflag = NaN; validB = NaN
    if method == "ss"
        t = vec(E["sampleData"]["t"])
        z = kinematic_path_values(E["pointEstimate"]["smoother"]["alphaSmooth"])
        p = collect(z[end, :])
        exitflag = Float64(E["pointEstimate"]["exitflag"])
        if B > 0
            for (j, F) in enumerate(("position", "velocity", "acceleration"))
                lo[j] = E["bootstrap"][F]["endpoint_ci_low"]
                hi[j] = E["bootstrap"][F]["endpoint_ci_high"]
            end
            pb = E["bootstrap"]["pathBands"]
            lo[4] = pb["low"][end, 4]; hi[4] = pb["high"][end, 4]; validB = pb["validDraws"]
        end
        inference = "Bootstrap error"
    else
        t = vec(E["sample"]["t"])
        p = [E["position"]["endpoint"], E["velocity"]["endpoint"], NaN, NaN]
        lo[1:2] = [E["position"]["endpoint_ci_low"], E["velocity"]["endpoint_ci_low"]]
        hi[1:2] = [E["position"]["endpoint_ci_high"], E["velocity"]["endpoint_ci_high"]]
        if method == "changepoint"
            breakDate = E["breakDate"]
            coeff = vec(E["coeff"])
            g = zeros(length(coeff))
            g[3] = 10 * (Float64(t[end] > breakDate) - Float64(t[end-120] > breakDate))
            p[4] = dot(g, coeff)
            se = sqrt(max(0, g' * E["Vhac"] * g))
            if any(!=(0), g)
                lo[4] = p[4] - 1.64485362695147 * se
                hi[4] = p[4] + 1.64485362695147 * se
            end
            abs(t[end] - breakDate) > 1e-9 && (p[3] = 0)
            inference = "HAC conditional on selected break"
            B = 0
        else
            p[3] = E["acceleration"]["endpoint"]
            lo[3] = E["acceleration"]["endpoint_ci_low"]; hi[3] = E["acceleration"]["endpoint_ci_high"]
            if method == "quadratic"
                p[4] = p[3]; lo[4] = lo[3]; hi[4] = hi[3]; B = 0
                inference = "Newey-West HAC"
            else
                @assert abs(E["actualT0"] - t[end-120]) < 1e-8
                A = E["averageAcceleration"]
                p[4] = A["estimate"]; lo[4] = A["ci_low"]; hi[4] = A["ci_high"]
                validB = count(isfinite, A["bootstrap"])
                inference = "Moving-block bootstrap percentile"
            end
        end
    end
    @assert length(t) > 120 && abs(t[end] - t[end-120] - 10) < 1e-8 && all(isfinite, p)
    return DataFrame(Dataset=fill(String(name), 4), Method=fill(String(method), 4),
                     Object=["x", "v", "a", "average_a"], Estimate=p, CILow=lo, CIHigh=hi,
                     StartTime=fill(t[1], 4), EndTime=fill(t[end], 4), ActualT0=fill(t[end-120], 4),
                     BootstrapB=fill(Float64(B), 4), ValidDraws=fill(Float64(validB), 4),
                     BreakDate=fill(Float64(breakDate), 4), OptimizerExitFlag=fill(exitflag, 4),
                     Inference=fill(inference, 4))
end

# --- run_empirical -------------------------------------------------------------------

"""
    run_empirical(work, jobIndex, B=1999, nWorkers=1, methods=ALL_METHODS) -> DataFrame

Jobs 1:6 are monthly NASA/NOAA/HadCRU/Berk/ERA5/Mean; 7:11 annual for the first five.
Whole-record jobs, all requested methods. Writes `Summary.csv` per method folder.
"""
function run_empirical(work::AbstractString, jobIndex::Integer, B::Integer=1999, nWorkers::Integer=1,
                       methods::AbstractVector{<:AbstractString}=["quadratic", "changepoint", "kernel", "ss"])
    1 <= jobIndex <= 11 || error("jobIndex must be in 1:11")
    B >= 1 || error("B must be >= 1")
    nWorkers >= 1 || error("nWorkers must be >= 1")
    all(in(ALL_METHODS), methods) || error("Unknown method")
    ("changepoint" in methods && B < 19) && error("Changepoint smoke tests require B >= 19.")
    snapshot, C = prepare_empirical(work)
    root = engine_dir(work, "empirical")
    annual = jobIndex > 6
    d = jobIndex - 6 * annual
    name = C["names"][d]
    kind, dataName, lag = annual ? ("annual", "Annual_HadISST.csv", 10) : ("monthly", "Monthly_HadISST.csv", 120)
    input = joinpath(data_dir(work), dataName)
    inputSHA = file_sha256(input)
    raw = readtable(input)
    last = findlast(isfinite, raw[!, name])
    T0 = raw.t[last-lag]
    @assert abs(raw.t[last] - T0 - 10) < 1e-8
    jobFolder = mkpath_if(joinpath(root, "results", kind, name))
    summary = DataFrame()
    for method in methods
        folder = mkpath_if(joinpath(jobFolder, @sprintf("%s_B%d", method, B)))
        o = merge_opts(C[kind][name][method], nothing)
        o["datasets"] = [name]
        o["outputDir"] = folder
        @printf("\nJOB %d: %s / %s / %s / B=%d / workers=%d\n", jobIndex, kind, name, method, B, nWorkers)
        local p, lo, hi, valid, t, flag, br, inference
        if method == "ss" && annual
            o["outputDir"] = joinpath(folder, "point")
            setopt!(o, 0, "bootstrap", "B")
            setopt!(o, false, "bootstrap", "useParallel")
            fit = cached_empirical_fit(estimate_annual_state_space, input, o, snapshot)
            E = fit["detail"][name]
            E["pointEstimate"]["exitflag"] > 0 || error("Annual point optimization failed.")
            record = bootstrap_annual_state_space("record", input, o, E["pointEstimate"], name, 20261008 + 100000 * d, inputSHA)
            nw = nWorkers == 1 ? 0 : nWorkers
            z = bootstrap_annual_state_space("run", record, B, nw, folder, 100)
            idx = [1, 2, 3, 7]
            S = z["summary"]
            p = S.Estimate[idx]; lo = S.CI_Low[idx]; hi = S.CI_High[idx]
            valid = Float64(S.SuccessfulDraws[1])
            t = vec(record["sample"]["t"])
            flag = Float64(E["pointEstimate"]["exitflag"]); br = NaN
            inference = "Bootstrap error, conditional on corrected monthly sigma"
        elseif method == "ss"
            setopt!(o, B, "bootstrap", "B")
            setopt!(o, nWorkers > 1, "bootstrap", "useParallel")
            setopt!(o, nWorkers, "bootstrap", "nWorkers")
            setopt!(o, T0, "averageAcceleration", "T0")
            fit = cached_empirical_fit(estimate_monthly_state_space, input, o, snapshot)
            E = fit["detail"][name]
            E["pointEstimate"]["exitflag"] > 0 || error("Monthly point optimization failed.")
            t = vec(E["sampleData"]["t"])
            P = kinematic_path_values(E["pointEstimate"]["smoother"]["alphaSmooth"])
            p = collect(P[end, :])
            bands = E["bootstrap"]["pathBands"]
            lo = collect(bands["low"][end, :]); hi = collect(bands["high"][end, :])
            valid = Float64(bands["validDraws"])
            for (kk, f) in enumerate(("position", "velocity", "acceleration"))
                lo[kk] = E["bootstrap"][f]["endpoint_ci_low"]
                hi[kk] = E["bootstrap"][f]["endpoint_ci_high"]
            end
            valid >= ceil(0.95 * B) || error("Fewer than 95% valid paired bootstrap paths. Inspect saved fit.")
            flag = Float64(E["pointEstimate"]["exitflag"]); br = NaN
            inference = "Bootstrap error"
            velocity_window_intervals(E, name, folder)
            @assert abs(p[4] - E["pointAverageAcceleration"]["estimate"]) < 1e-8
        else
            if method == "kernel"
                setopt!(o, B, "bootstrap", "B")
                setopt!(o, false, "bootstrap", "useParallel")
                setopt!(o, T0, "kernel", "averageStartYear")
                fun = estimate_local_quadratic
            elseif method == "quadratic"
                fun = estimate_quadratic_benchmark
            else
                fun = estimate_broken_trend_benchmark
                o["outputDir"] = joinpath(folder, "point")
            end
            fit = cached_empirical_fit(fun, input, o, snapshot)
            E = fit["detail"][name]
            t = vec(E["sample"]["t"])
            flag = NaN; br = NaN
            if method == "changepoint"
                noise = annual ? "AR1" : "ARMA11"
                starts = [T0]; labels = ["past_decade"]
                for yr in (2010, 2012, 2014, 2015, 2016, 2018, 2020)
                    push!(starts, t[findfirst(>=(yr), t)])
                    push!(labels, "since_$yr")
                end
                opt = Opts("noiseModel" => noise, "B" => B, "alpha" => 0.1,
                           "seed" => 558000 + 10000 * (1 + 2 * annual) + 3000 * d,
                           "windowT0" => starts, "windowNames" => labels)
                key = Opts("inputSHA" => inputSHA, "options" => opt, "packageSHA" => snapshot)
                file = joinpath(folder, "Bootstrap.jls")
                if isfile(file)
                    L = load_checkpoint(file)
                    isequaln_opts(key, L["key"]) || error("Changepoint inputs/options changed.")
                    z = L["result"]
                else
                    z = bootstrap_broken_trend_arma11(E, opt)
                    save_checkpoint(file, Opts("key" => key, "result" => z))
                end
                p = collect(vec(z["estimates"]))
                lo = collect(z["intervals"][:, 1]); hi = collect(z["intervals"][:, 2])
                valid = Float64(z["validDraws"]); br = E["breakDate"]
                inference = noise * " full-search bootstrap percentile"
                writetable(z["windows"], joinpath(folder, "AverageAcceleration_Windows.csv"))
                dr = z["draws"]
                writetable(DataFrame(Replication=1:B, Seed=vec(z["seeds"]), BreakDate=vec(z["breakDates"]),
                                     x=dr[:, 1], v=dr[:, 2], a=dr[:, 3], average_a=dr[:, 4],
                                     SlopeChange=vec(z["slopeChangeDraws"])),
                           joinpath(folder, "Draws.csv"))
            else
                p = [E["position"]["endpoint"], E["velocity"]["endpoint"], E["acceleration"]["endpoint"], NaN]
                lo = [E["position"]["endpoint_ci_low"], E["velocity"]["endpoint_ci_low"], E["acceleration"]["endpoint_ci_low"], NaN]
                hi = [E["position"]["endpoint_ci_high"], E["velocity"]["endpoint_ci_high"], E["acceleration"]["endpoint_ci_high"], NaN]
                if method == "quadratic"
                    p[4] = p[3]; lo[4] = lo[3]; hi[4] = hi[3]; valid = NaN
                    inference = "Newey-West HAC"
                else
                    A = E["averageAcceleration"]
                    p[4] = A["estimate"]; lo[4] = A["ci_low"]; hi[4] = A["ci_high"]
                    valid = Float64(count(isfinite, A["bootstrap"]))
                    inference = "Moving-block bootstrap percentile"
                    valid >= ceil(0.95 * B) || error("Fewer than 95% valid kernel draws.")
                end
            end
        end
        @assert all(isfinite, p) && abs(t[end] - T0 - 10) < 1e-8
        keep = 1:4
        if method == "changepoint"
            keep = [1, 2, 4]
            @assert p[3] == 0 && isnan(lo[3]) && isnan(hi[3])
        end
        @assert all(isfinite, vcat(lo[keep], hi[keep])) && all(lo[keep] .<= hi[keep])
        draws = method == "quadratic" ? 0 : B
        R = DataFrame(Dataset=fill(name, 4), Method=fill(method, 4), Object=["x", "v", "a", "average_a"],
                      Estimate=p, CILow=lo, CIHigh=hi, StartTime=fill(t[1], 4), EndTime=fill(t[end], 4),
                      ActualT0=fill(T0, 4), BootstrapB=fill(draws, 4), ValidDraws=fill(valid, 4),
                      BreakDate=fill(br, 4), OptimizerExitFlag=fill(flag, 4), Inference=fill(inference, 4),
                      Specification=fill(kind, 4))
        writetable(R, joinpath(folder, "Summary.csv"))
        summary = vcat_tables(summary, R)
        println("PASS $kind/$name/$method: updated intervals saved.")
    end
    files = [joinpath(jobFolder, @sprintf("%s_B%d", m, B), "Summary.csv") for m in ALL_METHODS]
    if all(isfile, files)
        save_checkpoint(joinpath(jobFolder, @sprintf("JobComplete_B%d.jls", B)),
                        Opts("jobIndex" => jobIndex, "B" => B, "snapshot" => snapshot,
                             "allMethods" => ALL_METHODS, "hashes" => file_sha256.(files)))
        @printf("COMPLETE: job %d, all four methods, B=%d.\n", jobIndex, B)
    end
    return summary
end

"""
    run_no_covariates(work, d, B, nWorkers) -> DataFrame

Table S16: monthly state-space fit with the adjusted fits' observation mask and no
climate controls.
"""
function run_no_covariates(work::AbstractString, d::Integer, B::Integer, nWorkers::Integer)
    root = engine_dir(work, "empirical")
    snapshot = verify_engine_inputs(work)
    name = RECORD_NAMES[d]
    input = joinpath(data_dir(work), "Monthly_NoCovariates.csv")
    folder = joinpath(root, "results", "no_covariates", name, @sprintf("ss_B%d", B))
    o = Opts("datasets" => [name], "seed" => 550000 + 6 + d, "rebaseData" => true, "outputDir" => folder)
    o["covariates"] = Opts("names" => String[], "maxLags" => Float64[], "almonDegrees" => Float64[],
                           "standardize" => false, "includeMonthlyDummies" => false)
    o["averageAcceleration"] = Opts("enabled" => true, "T0" => 2015)
    o["bootstrap"] = Opts("B" => B, "ciAlpha" => 0.1, "useParallel" => nWorkers > 1, "nWorkers" => nWorkers,
                          "pathBands" => true, "method" => "posteriorResidual", "inferenceMode" => "bootstrapError",
                          "includeParameterUncertainty" => true, "startAtOriginalTheta" => true, "maxRefitTries" => 2)
    fit = cached_empirical_fit(estimate_monthly_state_space, input, o, snapshot)
    E = fit["detail"][name]
    @assert E["pointEstimate"]["exitflag"] > 0 && isemptyopt(E["pointEstimate"]["paramsHat"]["beta"])
    velocity_window_intervals(E, name, folder)
    row = empirical_summary_rows(name, "ss", E, B)
    row.Specification = fill("no_covariates", nrow(row))
    writetable(row, joinpath(folder, "Summary.csv"))
    return row
end
