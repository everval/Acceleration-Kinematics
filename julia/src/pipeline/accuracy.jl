# Accuracy study (Tables S5–S6): engines/accuracy/{prepare_accuracy,
# accuracy_replication, run_accuracy, collect_accuracy}.m

"""
    prepare_accuracy(work, mode="production") -> (root, snapshot, C, S)

Read-only verification of the frozen calibration. `S` holds the run settings
(1,000 replications per design; 1 in "smoke" mode).
"""
function prepare_accuracy(work::AbstractString, mode::AbstractString="production")
    mode in ("production", "smoke") || error("Use production or smoke.")
    root = engine_dir(work, "accuracy")
    snapshot = verify_engine_inputs(work)
    C = load_calibration(joinpath(data_dir(work), "Simulation", "Calibration.mat"))
    @assert C["schemaVersion"] == 57 && C["sample"]["T"] == 1748 && abs(C["endTime"] - C["actualT0"] - 10) < 1e-8
    cov = C["fitOptions"]["covariates"]
    @assert numvec(cov["maxLags"]) == [12, 12, 12] && numvec(cov["almonDegrees"]) == [2, 1, 1]
    s = C["fitOptions"]["stateSpace"]
    @assert s["arOrder"] == 1 && s["maOrder"] == 1 && Bool(s["useMonthlyVariance"]) &&
            isemptyopt(s["varianceBreakYears"]) && isemptyopt(s["fixedQ"])
    S = Opts("mode" => String(mode), "accuracyR" => 1000, "snapshot" => snapshot)
    prefix = root
    if mode == "smoke"
        S["accuracyR"] = 1
        prefix = joinpath(root, "validation")
    end
    S["accuracyDir"] = joinpath(prefix, @sprintf("accuracy_R%d", S["accuracyR"]))
    return root, snapshot, C, S
end

"Simulated panel: the calibration's raw table with NASA replaced by `y` on the sample."
function simulated_raw(C, y)
    raw = copy(C["raw"])
    raw.NASA = fill(NaN, nrow(raw))
    raw.NASA[C["sampleIndex"]] = y
    return raw
end

"One accuracy job: simulate a record and fit the four estimators (point estimates only)."
function accuracy_replication(C, S, job::Integer; quiet::Bool=true)
    R_ = S["accuracyR"]
    d = C["selected"][fld(job - 1, R_)+1]
    rep = mod(job - 1, R_) + 1
    file = joinpath(S["accuracyDir"], @sprintf("job_%05d.jls", job))
    R = Opts("snapshot" => S["snapshot"], "mode" => S["mode"], "job" => job, "dgp" => d, "rep" => rep,
             "truth" => fill(NaN, 4), "estimates" => fill(NaN, 4, 4), "success" => falses(4),
             "seconds" => fill(NaN, 4), "message" => fill("", 4), "ssExitflag" => NaN, "breakDate" => NaN)
    if isfile(file)
        R = load_checkpoint(file)
        @assert R["snapshot"] == S["snapshot"] && R["mode"] == S["mode"] && R["job"] == job
        all(R["success"]) && return R
    end
    sim = simulate_temperature_record(C, d, rep)
    any(R["success"]) && @assert maximum(abs.(R["truth"] .- sim["truth"])) < 1e-10
    R["truth"] = sim["truth"]
    work = mktempdir(S["accuracyDir"])
    try
        input = joinpath(work, "Sample.csv")
        writetable(simulated_raw(C, sim["y"]), input)
        R["inputSHA"] = file_sha256(input)
        for (m, method) in enumerate(ALL_METHODS)
            R["success"][m] && continue
            tick = time()
            try
                o = merge_opts(C["empiricalOptions"][method], nothing)
                o["datasets"] = ["NASA"]; o["rebaseData"] = false
                o["outputDir"] = joinpath(work, method)
                o["seed"] = C["cfg"]["seed"] + 3_000_000 + 10_000 * m + rep
                local values, E
                if m == 1
                    setopt!(o, 0, "bootstrap", "B"); setopt!(o, false, "bootstrap", "useParallel")
                    setopt!(o, false, "bootstrap", "pathBands")
                    o["averageAcceleration"] = Opts("enabled" => true, "T0" => C["actualT0"])
                    fit = quietly(() -> estimate_monthly_state_space(input, o), quiet)
                    E = fit["detail"]["NASA"]; P = E["pointEstimate"]
                    P["exitflag"] > 0 || error("SS point optimizer did not converge.")
                    tE = vec(E["sampleData"]["t"])
                    @assert length(tE) == C["sample"]["T"] && maximum(abs.(tE .- C["sample"]["t"])) < 1e-8
                    z = P["smoother"]["alphaSmooth"]
                    values = [z[1, end], 10 * z[2, end], 100 * z[3, end], 100 * (z[2, end] - z[2, C["index0"]]) / 10]
                    R["ssExitflag"] = P["exitflag"]; R["ssTheta"] = P["thetaHat"]; R["ssLogLik"] = P["logLik"]
                    R["ssPath"] = z[1:3, :]; R["pathTimes"] = tE
                elseif m == 2
                    setopt!(o, C["actualT0"], "kernel", "averageStartYear")
                    setopt!(o, 0, "bootstrap", "B"); setopt!(o, false, "bootstrap", "useParallel")
                    fit = quietly(() -> estimate_local_quadratic(input, o), quiet)
                    E = fit["detail"]["NASA"]
                    values = [E["position"]["endpoint"], E["velocity"]["endpoint"], E["acceleration"]["endpoint"],
                              E["averageAcceleration"]["estimate"]]
                    @assert abs(E["actualT0"] - C["actualT0"]) < 1e-8
                elseif m == 3
                    fit = quietly(() -> estimate_quadratic_benchmark(input, o), quiet)
                    E = fit["detail"]["NASA"]
                    values = [E["position"]["endpoint"], E["velocity"]["endpoint"], E["acceleration"]["endpoint"],
                              E["acceleration"]["endpoint"]]
                else
                    fit = quietly(() -> estimate_broken_trend_benchmark(input, o), quiet)
                    E = fit["detail"]["NASA"]; R["breakDate"] = E["breakDate"]
                    # Match the empirical bootstrap's right-hand slope convention at T0.
                    c3 = vec(E["coeff"])[3]
                    av = 100 * c3 * (Float64(C["endTime"] >= E["breakDate"]) - Float64(C["actualT0"] >= E["breakDate"])) / 10
                    values = [E["position"]["endpoint"], E["velocity"]["endpoint"], 0.0, av]
                end
                m > 1 && @assert abs(E["sample"]["t"][end] - C["endTime"]) < 1e-8
                @assert all(isfinite, values)
                R["estimates"][m, :] = values
                R["success"][m] = true
                R["message"][m] = ""
            catch e
                R["message"][m] = report(e, catch_backtrace())
            end
            R["seconds"][m] = time() - tick
            R["juliaVersion"] = string(VERSION)
            save_checkpoint(file, R)
        end
    finally
        rm(work; recursive=true, force=true)
    end
    @printf("ACCURACY job %d: %s rep %d, %d/4 methods successful.\n", job, C["scenarios"][d], rep, count(R["success"]))
    return R
end

"""
    run_accuracy(work, arrayIndex=1, nArrays=12, nWorkers=1, mode="production")

Run the accuracy jobs `arrayIndex:nArrays:5R` (resumable; finished jobs are skipped).
"""
function run_accuracy(work::AbstractString, arrayIndex::Integer=1, nArrays::Integer=12,
                      nWorkers::Integer=1, mode::AbstractString="production")
    1 <= arrayIndex <= nArrays || error("arrayIndex must be in 1:nArrays")
    _, _, C, S = prepare_accuracy(work, mode)
    ids = arrayIndex:nArrays:(length(C["selected"])*S["accuracyR"])
    mkpath_if(S["accuracyDir"])
    parallel_map(job -> accuracy_replication(C, S, job; quiet=nWorkers == 1), ids; nworkers=nWorkers)
    return nothing
end

"""
    collect_accuracy(work, mode="production") -> Opts

Summaries (bias, RMSE, Monte Carlo errors) and completeness accounting; writes
`AccuracySummary.csv` and `AccuracyReplications.csv` under `accuracy/summary`.
"""
function collect_accuracy(work::AbstractString, mode::AbstractString="production")
    root, _, C, S = prepare_accuracy(work, mode)
    objects = ["x_T", "v_T", "a_T", "average_a_past_decade"]
    R_ = S["accuracyR"]
    rows = DataFrame(); summ = DataFrame()
    missingA = Int[]; retryA = Int[]
    ok = falses(5 * R_)
    for di in 1:5
        errors = fill(NaN, R_, 4, 4)
        attempted = 0
        scen = C["scenarios"][C["selected"][di]]
        for r in 1:R_
            job = (di - 1) * R_ + r
            f = joinpath(S["accuracyDir"], @sprintf("job_%05d.jls", job))
            if !isfile(f)
                push!(missingA, job); continue
            end
            R = load_checkpoint(f)
            @assert R["snapshot"] == S["snapshot"] && R["mode"] == S["mode"] && R["job"] == job &&
                    R["rep"] == r && R["dgp"] == C["selected"][di]
            attempted += 1
            ok[job] = all(R["success"])
            ok[job] || push!(retryA, job)
            for m in 1:4
                R["success"][m] && (errors[r, m, :] = R["estimates"][m, :] .- R["truth"])
                for k in 1:4
                    rows = vcat_tables(rows, DataFrame(JobID=job, DGP=scen, Replication=r, Method=ALL_METHODS[m],
                                                       Estimand=objects[k], Success=R["success"][m], Truth=R["truth"][k],
                                                       Estimate=R["estimates"][m, k], ErrorMessage=R["message"][m]))
                end
            end
        end
        for m in 1:4, k in 1:4
            e = filter(isfinite, errors[:, m, k])
            n = length(e)
            rmse = sqrt(mean(e .^ 2))
            sd(x) = length(x) > 1 ? std(x) : (length(x) == 1 ? 0.0 : NaN)
            summ = vcat_tables(summ, DataFrame(DGP=scen, Method=ALL_METHODS[m], Estimand=objects[k], Planned=R_,
                                               Returned=attempted, Valid=n, Failed=attempted - n, Bias=mean(e),
                                               BiasMCSE=sd(e) / sqrt(n), RMSE=rmse,
                                               RMSE_MCSE=sd(e .^ 2) / sqrt(n) / (2 * max(rmse, eps()))))
        end
    end
    summary = mkpath_if(mode == "smoke" ? joinpath(root, "validation", "summary") : joinpath(root, "summary"))
    writetable(summ, joinpath(summary, "AccuracySummary.csv"))
    nrow(rows) > 0 && writetable(rows, joinpath(summary, "AccuracyReplications.csv"))
    out = Opts("missingAccuracy" => missingA, "retryAccuracy" => retryA, "accuracyComplete" => all(ok),
               "snapshot" => S["snapshot"], "mode" => mode)
    for label in ("missingAccuracy", "retryAccuracy")
        writetable(DataFrame(JobID=out[label]), joinpath(summary, label * ".csv"))
    end
    @printf("ACCURACY: %d/%d complete; %d missing; %d need retry.\n", count(ok), length(ok), length(missingA), length(retryA))
    return out
end
