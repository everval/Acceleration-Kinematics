# Coverage under the common NASA-smoothed path (Table S7):
# engines/smooth_coverage/*.m

"""
    prepare_smooth_coverage(work, mode="production") -> (root, C, S)

Read-only verification. Production: 400 outer records, 399 inner draws; smoke: 1 and 19.
"""
function prepare_smooth_coverage(work::AbstractString, mode::AbstractString="production")
    mode in ("production", "smoke") || error("Use production or smoke.")
    root = engine_dir(work, "smooth_coverage")
    snapshot = verify_engine_inputs(work)
    C = load_calibration(joinpath(data_dir(work), "Simulation", "Calibration.mat"))
    @assert C["schemaVersion"] == 57 && C["sample"]["T"] == 1748 && C["endTime"] == 2026.625 && C["actualT0"] == 2016.625
    @assert length(C["selected"]) == 5 && C["selected"][3] == 4 && C["scenarios"][C["selected"][3]] == "NASA_smoothed"
    cov = C["fitOptions"]["covariates"]
    @assert numvec(cov["maxLags"]) == [12, 12, 12] && numvec(cov["almonDegrees"]) == [2, 1, 1]
    s = C["fitOptions"]["stateSpace"]
    @assert s["arOrder"] == 1 && s["maOrder"] == 1 && Bool(s["useMonthlyVariance"]) &&
            isemptyopt(s["varianceBreakYears"]) && isemptyopt(s["fixedQ"])
    o = C["empiricalOptions"]["ss"]
    @assert o["bootstrap"]["ciAlpha"] == 0.1 && lowercase(o["bootstrap"]["inferenceMode"]) == "bootstraperror" &&
            lowercase(o["bootstrap"]["method"]) == "posteriorresidual"
    E = C["empiricalOptions"]
    @assert E["kernel"]["bootstrap"]["ciAlpha"] == 0.1 && E["quadratic"]["inference"]["ciLevel"] == 0.9
    @assert E["quadratic"]["quadratic"]["windowStartYear"] == 1970 && E["changepoint"]["broken"]["windowStartYear"] == 1970
    S = Opts("mode" => String(mode), "coverageR" => 400, "B" => 399, "snapshot" => snapshot,
             "manuscriptDGP" => 3, "calibrationIndex" => C["selected"][3], "rebaseData" => false)
    prefix = root
    if mode == "smoke"
        S["coverageR"] = 1; S["B"] = 19
        prefix = joinpath(root, "validation")
    end
    S["coverageDir"] = joinpath(prefix, @sprintf("dgp3_coverage_R%d_B%d", S["coverageR"], S["B"]))
    S["summaryDir"] = joinpath(prefix, "summary")
    @printf("PASS: manuscript DGP 3, %s R=%d B=%d, no individual rebasing.\n", mode, S["coverageR"], S["B"])
    return root, C, S
end

"Outer record `rep` of the smoothed-NASA design (reuses the accuracy generator)."
function simulate_smooth_record(C, rep::Integer)
    d = C["selected"][3]
    @assert d == 4 && C["scenarios"][d] == "NASA_smoothed"
    sim = simulate_temperature_record(C, d, rep)
    raw = simulated_raw(C, sim["y"])
    info = Opts("alpha" => sim["alpha"], "noise" => sim["noise"], "rebaseShift" => 0,
                "seed" => C["cfg"]["seed"] + 1_000_000 + rep, "manuscriptDGP" => 3, "calibrationIndex" => d,
                "dgpMode" => "fixedIntegratedNASA_DGP3", "averageStart" => C["actualT0"], "endTime" => C["endTime"])
    return raw, sim["truth"], info
end

"Inner state-space bootstrap checkpoint written by the monthly estimator."
draw_file(folder, b) = joinpath(folder, @sprintf("draw_%05d.jls", b))

"Move unsuccessful restart draws aside so a retry recomputes them."
function retry_failed_draws(folder, key, B)
    for b in 1:B
        file = draw_file(folder, b)
        isfile(file) || continue
        L = load_checkpoint(file)
        L["key"] == key || error("Bootstrap checkpoint mismatch.")
        values = [L["xRow"][1], L["vRow"][1], L["aRow"][1], L["averageAccelerationRow"][1]]
        if !all(isfinite, values)
            archive = mkpath_if(joinpath(folder, "failed_draws"))
            mv(file, tempname(archive; cleanup=false) * "_" * basename(file))
        end
    end
end

"""
    smooth_coverage_replication(C, S, rep, nWorkers)

One outer record: simulate (or reload) the sample, then fit all four estimators with
their inner bootstrap intervals. Resumable per method.
"""
function smooth_coverage_replication(C, S, rep::Integer, nWorkers::Integer)
    folder = mkpath_if(joinpath(S["coverageDir"], @sprintf("rep_%04d", rep)))
    file = joinpath(folder, "Results.jls")
    sampleFile = joinpath(folder, "OuterSample.csv")
    outerFile = joinpath(folder, "OuterTruth.jls")
    key = "$(S["snapshot"]):$(S["mode"]):$rep"
    if isfile(outerFile)
        O = load_checkpoint(outerFile)
        O["key"] == key || error("Outer key mismatch.")
        O["inputSHA"] == file_sha256(sampleFile) || error("Outer sample changed.")
    else
        raw, truth, info = simulate_smooth_record(C, rep)
        writetable(raw, sampleFile)
        O = Opts("key" => key, "truth" => truth, "info" => info, "seed" => info["seed"], "inputSHA" => file_sha256(sampleFile))
        save_checkpoint(outerFile, O)
    end
    R = Opts("snapshot" => S["snapshot"], "mode" => S["mode"], "rep" => rep, "B" => S["B"], "inputSHA" => O["inputSHA"],
             "truth" => O["truth"], "manuscriptDGP" => 3, "calibrationIndex" => C["selected"][3], "rebaseData" => false,
             "point" => fill(NaN, 4, 4), "low" => fill(NaN, 4, 4), "high" => fill(NaN, 4, 4), "success" => falses(4),
             "validDraws" => fill(NaN, 4, 4), "draws" => Any[nothing, nothing, nothing, nothing],
             "seconds" => fill(NaN, 4), "message" => fill("", 4))
    if isfile(file)
        R = load_checkpoint(file)
        @assert R["snapshot"] == S["snapshot"] && R["mode"] == S["mode"] && R["B"] == S["B"] && R["inputSHA"] == O["inputSHA"]
        all(R["success"]) && return R
    end
    B = S["B"]
    quiet = nWorkers == 1
    for (m, method) in enumerate(ALL_METHODS)
        R["success"][m] && continue
        tick = time()
        work = mktempdir(folder)
        try
            o = merge_opts(C["empiricalOptions"][method], nothing)
            o["datasets"] = ["NASA"]; o["rebaseData"] = false; o["outputDir"] = work
            o["seed"] = 59260820 + 100000 * rep + 1000 * m
            local point, lo, hi, valid, draws, E
            if m == 1
                inner = mkpath_if(joinpath(folder, "ss_inner"))
                o["averageAcceleration"] = Opts("enabled" => true, "T0" => C["actualT0"])
                setopt!(o, B, "bootstrap", "B"); setopt!(o, nWorkers > 1, "bootstrap", "useParallel")
                setopt!(o, nWorkers, "bootstrap", "nWorkers"); setopt!(o, false, "bootstrap", "pathBands")
                setopt!(o, inner, "bootstrap", "checkpointDir")
                ckey = key * ":" * O["inputSHA"]
                setopt!(o, ckey, "bootstrap", "checkpointKey")
                retry_failed_draws(inner, ckey, B)
                fit = quietly(() -> estimate_monthly_state_space(sampleFile, o), quiet)
                E = fit["detail"]["NASA"]
                @assert E["pointEstimate"]["exitflag"] > 0
                @assert maximum(abs.(vec(E["sampleData"]["t"]) .- C["sample"]["t"])) < 1e-8
                z = E["pointEstimate"]["smoother"]["alphaSmooth"]
                point = [z[1, end], 10 * z[2, end], 100 * z[3, end], E["pointAverageAcceleration"]["estimate"]]
                lo = zeros(4); hi = zeros(4)
                for (k, f) in enumerate(("position", "velocity", "acceleration", "averageAcceleration"))
                    b = E["bootstrap"][f]
                    lo[k] = b["endpoint_ci_low"]; hi[k] = b["endpoint_ci_high"]
                end
                # Read paired, unfiltered errors from restart files, preserving failed draws.
                draws = fill(NaN, B, 4)
                for b in 1:B
                    dd = load_checkpoint(draw_file(inner, b))
                    dd["key"] == ckey || error("Bootstrap checkpoint mismatch.")
                    draws[b, :] = [dd["xRow"][1], dd["vRow"][1], dd["aRow"][1], dd["averageAccelerationRow"][1]]
                end
                valid = Float64.(vec(sum(isfinite.(draws); dims=1)))
                R["ssTheta"] = E["pointEstimate"]["thetaHat"]; R["ssLogLik"] = E["pointEstimate"]["logLik"]
                R["ssExitflag"] = E["pointEstimate"]["exitflag"]; R["ssPath"] = z[1:3, :]
                R["pathTimes"] = vec(E["sampleData"]["t"])
            elseif m == 2
                setopt!(o, C["actualT0"], "kernel", "averageStartYear")
                setopt!(o, B, "bootstrap", "B"); setopt!(o, false, "bootstrap", "useParallel")
                fit = quietly(() -> estimate_local_quadratic(sampleFile, o), quiet)
                E = fit["detail"]["NASA"]
                @assert abs(E["actualT0"] - C["actualT0"]) < 1e-8 && maximum(abs.(vec(E["sample"]["t"]) .- C["sample"]["t"])) < 1e-8
                point = zeros(4); lo = zeros(4); hi = zeros(4)
                for (k, f) in enumerate(("position", "velocity", "acceleration"))
                    b = E[f]
                    point[k] = b["endpoint"]; lo[k] = b["endpoint_ci_low"]; hi[k] = b["endpoint_ci_high"]
                end
                A = E["averageAcceleration"]
                point[4] = A["estimate"]; lo[4] = A["ci_low"]; hi[4] = A["ci_high"]
                draws = hcat(E["bootstrapStats"][:, [1, 3, 5]], vec(A["bootstrap"]))
                valid = Float64.(vec(sum(isfinite.(draws); dims=1)))
            elseif m == 3
                fit = quietly(() -> estimate_quadratic_benchmark(sampleFile, o), quiet)
                E = fit["detail"]["NASA"]
                point = zeros(4); lo = zeros(4); hi = zeros(4)
                for (k, f) in enumerate(("position", "velocity", "acceleration"))
                    b = E[f]
                    point[k] = b["endpoint"]; lo[k] = b["endpoint_ci_low"]; hi[k] = b["endpoint_ci_high"]
                end
                point[4] = point[3]; lo[4] = lo[3]; hi[4] = hi[3]
                draws = zeros(0, 4); valid = fill(NaN, 4)
            else
                fit = quietly(() -> estimate_broken_trend_benchmark(sampleFile, o), quiet)
                E = fit["detail"]["NASA"]
                opt = Opts("noiseModel" => "ARMA11", "B" => B, "alpha" => 0.1, "seed" => o["seed"],
                           "windowT0" => [C["actualT0"]], "windowNames" => ["past_decade"])
                b = bootstrap_broken_trend_arma11(E, opt)
                point = collect(vec(b["estimates"])); lo = collect(b["intervals"][:, 1]); hi = collect(b["intervals"][:, 2])
                draws = b["draws"]
                valid = Float64.(vec(sum(isfinite.(draws); dims=1))); valid[3] = NaN
                R["breakDate"] = E["breakDate"]; R["breakDates"] = b["breakDates"]; R["cpNoise"] = b["noise"]
                R["cpCoefficients"] = b["coefficients"]; R["referenceSearchChecks"] = b["referenceSearchChecks"]
            end
            m > 1 && @assert abs(E["sample"]["t"][end] - C["endTime"]) < 1e-8
            keep = 1:4
            if m == 4
                keep = [1, 2, 4]
                @assert point[3] == 0 && isnan(lo[3]) && isnan(hi[3])
            end
            @assert all(isfinite, vcat(point, lo[keep], hi[keep])) && all(lo[keep] .<= hi[keep])
            m != 3 && (all(valid[keep] .>= ceil(0.95 * B)) || error("Fewer than 95% valid inner draws."))
            R["point"][m, :] = point; R["low"][m, :] = lo; R["high"][m, :] = hi
            R["draws"][m] = draws; R["validDraws"][m, :] = valid
            R["success"][m] = true; R["message"][m] = ""
        catch e
            R["message"][m] = report(e, catch_backtrace())
        finally
            rm(work; recursive=true, force=true)
        end
        R["seconds"][m] = time() - tick
        R["juliaVersion"] = string(VERSION)
        save_checkpoint(file, R)
        @printf("DGP3 COVERAGE rep %d/%d, %s: success=%d, %.1f min.\n", rep, S["coverageR"], method, R["success"][m], R["seconds"][m] / 60)
    end
    return R
end

"Explicit-ID recovery; IDs and seeds do not depend on the worker count."
function run_smooth_coverage_ids(work::AbstractString, ids, nWorkers::Integer=1, mode::AbstractString="production")
    _, C, S = prepare_smooth_coverage(work, mode)
    isempty(ids) && (println("No requested replications."); return)
    all(1 .<= ids .<= S["coverageR"]) && allunique(ids) || error("Invalid replication IDs.")
    mkpath_if(S["coverageDir"])
    for id in ids
        smooth_coverage_replication(C, S, id, nWorkers)
    end
end

"`run_smooth_coverage(work, arrayIndex=1, nArrays=12, nWorkers=1, mode)` runs IDs arrayIndex:nArrays:R."
function run_smooth_coverage(work::AbstractString, arrayIndex::Integer=1, nArrays::Integer=12,
                             nWorkers::Integer=1, mode::AbstractString="production")
    _, _, S = prepare_smooth_coverage(work, mode)
    run_smooth_coverage_ids(work, collect(arrayIndex:nArrays:S["coverageR"]), nWorkers, mode)
end

"Reconstruct every saved interval from its stored inner draws."
function check_smooth_intervals(R, S)
    for m in 1:4
        R["success"][m] || continue
        keep = 1:4
        if m == 4
            keep = [1, 2, 4]
            @assert R["point"][m, 3] == 0 && isnan(R["low"][m, 3]) && isnan(R["high"][m, 3])
        end
        @assert all(isfinite, vcat(R["point"][m, :], R["low"][m, keep], R["high"][m, keep]))
        @assert all(R["low"][m, keep] .<= R["high"][m, keep])
        m == 3 && continue
        d = R["draws"][m]
        @assert size(d) == (S["B"], 4)
        for k in keep
            good = filter(isfinite, d[:, k])
            @assert length(good) == R["validDraws"][m, k] && length(good) >= ceil(0.95 * S["B"])
            if m == 2
                values = sort(good)
                pos = 1 .+ (length(values) - 1) .* [0.05, 0.95]
                lo = floor.(Int, pos); hi = ceil.(Int, pos)
                q = values[lo] .+ (pos .- lo) .* (values[hi] .- values[lo])
            else
                q = prctile(good, [5, 95])
            end
            expected = m == 1 ? R["point"][m, k] .- q[[2, 1]] : q
            maximum(abs.(expected .- [R["low"][m, k], R["high"][m, k]])) < 1e-9 || error("Interval reconstruction failed.")
        end
    end
end

function wilson_local(k, n)
    z = 1.95996398454005
    p = k ./ n
    den = 1 + z^2 / n
    c = (p .+ z^2 / (2n)) ./ den
    h = z .* sqrt.(p .* (1 .- p) ./ n .+ z^2 / (4n^2)) ./ den
    return c .- h, c .+ h
end

"""
    collect_smooth_coverage(work, nArrays=12, mode="production") -> Opts

Coverage, Monte Carlo errors, Wilson intervals and completeness accounting; writes
`CoverageSummary.csv`, `CoverageReplications.csv` and `ArrayProgress.csv`.
"""
function collect_smooth_coverage(work::AbstractString, nArrays::Integer=12, mode::AbstractString="production")
    _, C, S = prepare_smooth_coverage(work, mode)
    objects = ["x_T", "v_T", "a_T", "average_a_past_decade"]
    _, fixedTruth, fixedInfo = simulate_smooth_record(C, 1)
    T = DataFrame()
    missingC = Int[]; retryC = Int[]
    Cok = falses(S["coverageR"]); Cpresent = falses(S["coverageR"])
    for r in 1:S["coverageR"]
        f = joinpath(S["coverageDir"], @sprintf("rep_%04d", r), "Results.jls")
        isfile(f) || (push!(missingC, r); continue)
        R = load_checkpoint(f)
        @assert R["snapshot"] == S["snapshot"] && R["mode"] == S["mode"] && R["rep"] == r && R["B"] == S["B"]
        @assert R["manuscriptDGP"] == 3 && R["calibrationIndex"] == C["selected"][3] && !R["rebaseData"]
        @assert maximum(abs.(R["truth"] .- fixedTruth)) < 1e-10
        @assert R["inputSHA"] == file_sha256(joinpath(dirname(f), "OuterSample.csv"))
        L = load_checkpoint(joinpath(dirname(f), "OuterTruth.jls"))
        @assert isequal(R["truth"], L["truth"])
        @assert L["info"]["rebaseShift"] == 0 && isequal(L["info"]["alpha"], fixedInfo["alpha"])
        check_smooth_intervals(R, S)
        Cpresent[r] = true
        Cok[r] = all(R["success"])
        Cok[r] || push!(retryC, r)
        for m in 1:4, k in 1:4
            structural = m == 4 && k == 3
            ok = R["success"][m] && !structural
            cov = lm = um = len = NaN
            if ok
                lo, hi, tr = R["low"][m, k], R["high"][m, k], R["truth"][k]
                cov = Float64(lo <= tr <= hi); lm = Float64(lo > tr); um = Float64(hi < tr); len = hi - lo
            end
            T = vcat_tables(T, DataFrame(Replication=r, Method=ALL_METHODS[m], Estimand=objects[k], Success=R["success"][m],
                                         StructuralZero=structural, Truth=R["truth"][k], Point=R["point"][m, k],
                                         Low=R["low"][m, k], High=R["high"][m, k], Coverage=cov, LowerMiss=lm,
                                         UpperMiss=um, IntervalLength=len, ValidInnerDraws=R["validDraws"][m, k],
                                         ErrorMessage=R["message"][m]))
        end
    end
    cs = DataFrame()
    for m in 1:4, k in 1:4
        structural = m == 4 && k == 3
        z = nrow(T) == 0 ? T : T[(T.Method .== ALL_METHODS[m]) .& (T.Estimand .== objects[k]), :]
        n = 0; np = 0; bias = NaN; len = NaN; minB = NaN; maxB = NaN
        est = fill(NaN, 3); se = fill(NaN, 3); wl = fill(NaN, 3); wh = fill(NaN, 3)
        if nrow(z) > 0
            good = Bool.(z.Success)
            np = count(good)
            bias = mean(z.Point[good] .- z.Truth[good])
            q = z[good .& .!Bool.(z.StructuralZero), :]
            n = nrow(q)
            if n > 0
                val = hcat(q.Coverage, q.LowerMiss, q.UpperMiss)
                est = vec(mean(val; dims=1)); se = sqrt.(est .* (1 .- est) ./ n)
                wl, wh = wilson_local(vec(sum(val; dims=1)), n)
                len = mean(q.IntervalLength); minB = minimum(q.ValidInnerDraws); maxB = maximum(q.ValidInnerDraws)
            end
        end
        cs = vcat_tables(cs, DataFrame(Method=ALL_METHODS[m], Estimand=objects[k], Planned=S["coverageR"], Returned=nrow(z),
            ValidPoints=np, Failed=nrow(z) - np, ValidIntervals=n, StructuralZero=structural, Coverage=est[1],
            CoverageMCSE=se[1], CoverageWilsonLow=wl[1], CoverageWilsonHigh=wh[1], LowerMiss=est[2],
            LowerMissMCSE=se[2], LowerMissWilsonLow=wl[2], LowerMissWilsonHigh=wh[2], UpperMiss=est[3],
            UpperMissMCSE=se[3], UpperMissWilsonLow=wl[3], UpperMissWilsonHigh=wh[3], Bias=bias, MeanLength=len,
            B=S["B"], MinValidInner=minB, MaxValidInner=maxB))
    end
    summary = mkpath_if(S["summaryDir"])
    writetable(cs, joinpath(summary, "CoverageSummary.csv"))
    nrow(T) > 0 && writetable(T, joinpath(summary, "CoverageReplications.csv"))
    out = Opts("missingCoverage" => missingC, "retryCoverage" => retryC, "coverageComplete" => all(Cok),
               "snapshot" => S["snapshot"], "mode" => mode, "manuscriptDGP" => 3, "planned" => S["coverageR"],
               "returned" => count(Cpresent), "complete" => count(Cok), "B" => S["B"])
    for label in ("missingCoverage", "retryCoverage")
        writetable(DataFrame(Replication=out[label]), joinpath(summary, label * ".csv"))
    end
    P = DataFrame(ArrayIndex=1:nArrays, Assigned=0, Missing=0, Retry=0)
    for a in 1:nArrays
        ic = a:nArrays:S["coverageR"]
        P.Assigned[a] = length(ic); P.Missing[a] = count(.!Cpresent[ic]); P.Retry[a] = count(Cpresent[ic] .& .!Cok[ic])
    end
    writetable(P, joinpath(summary, "ArrayProgress.csv"))
    save_checkpoint(joinpath(summary, "Collection.jls"), Opts("out" => out, "S" => S))
    @printf("DGP3 COVERAGE: %d/%d complete; %d missing; %d need retry; B=%d.\n", count(Cok), S["coverageR"],
            length(missingC), length(retryC), S["B"])
    println(all(Cok) ? "COMPLETE: all four methods and interval checks passed." :
            "INCOMPLETE: do not treat partial summaries as final.")
    return out
end

"""
    validate_smooth_design(work)

Checks that the smooth-path design reproduces accuracy DGP 3 exactly: fixed latent
path, independent noise per record, paired average and gap-free allocation.
"""
function validate_smooth_design(work::AbstractString)
    root, C, S = prepare_smooth_coverage(work, "smoke")
    for na in (1, 12, 20, 32)
        ids = reduce(vcat, [collect(a:na:400) for a in 1:na])
        sort(ids) == 1:400 || error("Allocation has gaps or overlaps.")
    end
    a, t, i = simulate_smooth_record(C, 1)
    b, u, j = simulate_smooth_record(C, 1)
    _, v, k = simulate_smooth_record(C, 400)
    @assert isequal(a, b) && isequal(t, u) && isequal(i, j)
    @assert isequal(t, v) && isequal(i["alpha"], k["alpha"]) && !isequal(i["noise"], k["noise"])
    x = simulate_temperature_record(C, C["selected"][3], 1)
    @assert isequal(i["alpha"], x["alpha"]) && isequal(a.NASA[C["sampleIndex"]], x["y"]) && isequal(t, x["truth"])
    p = C["est"]["paramsHat"]
    @assert i["rebaseShift"] == 0 &&
            maximum(abs.(a.NASA[C["sampleIndex"]] .- i["alpha"][1, :] .- C["sample"]["W"] * p["beta"] .- i["noise"])) < 1e-12
    truthTable = readtable(joinpath(data_dir(work), "Simulation", "DGPTruth.csv"))
    row = truthTable.DGP .== "NASA_smoothed"
    @assert count(row) == 1 && maximum(abs.(Vector(truthTable[row, 2:5][1, :]) .- t)) < 1e-10
    dt = 1 / 12
    z = i["alpha"]
    da = diff(z[3, :])
    @assert maximum(abs.(diff(z[2, :]) .- dt .* (z[3, 1:end-1] .+ da ./ 2))) < 1e-14
    @assert maximum(abs.(diff(z[1, :]) .- dt .* z[2, 1:end-1] .- dt^2 .* (z[3, 1:end-1] ./ 2 .+ da ./ 6))) < 1e-14
    @assert abs(t[4] - 100 * (z[2, end] - z[2, C["index0"]]) / (C["endTime"] - C["actualT0"])) < 1e-12
    out = mkpath_if(joinpath(root, "validation"))
    writetable(DataFrame(t=C["sample"]["t"], x=z[1, :], v=10 .* z[2, :], a=100 .* z[3, :]), joinpath(out, "FixedDGP3Path.csv"))
    writetable(DataFrame(x_T=t[1], v_T=t[2], a_T=t[3], average_a_past_decade=t[4]), joinpath(out, "FixedDGP3Truth.csv"))
    println("PASS: exact accuracy DGP 3, fixed integrated path, no rebasing, independent noise, paired average, and gap-free worker-independent allocation.")
    @printf("Truth: x=%.12f v=%.12f a=%.12f average a=%.12f.\n", t...)
end
