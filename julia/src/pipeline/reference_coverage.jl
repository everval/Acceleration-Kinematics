# Coverage under matching parametric paths (Table S8):
# engines/reference_coverage/run_parametric_reference_study.m

const REFERENCE_METHODS = ["quadratic", "changepoint"]

"Fixed parametric latent path (quadratic or broken-linear) of the reference design."
function reference_path(C, referenceMethod::Integer)
    t = C["sample"]["t"]
    alpha = zeros(3, length(t))
    P = C["parametric"][REFERENCE_METHODS[referenceMethod]]
    b = P["coeff"]
    u = t .- P["tRef"]
    if referenceMethod == 1
        alpha[1, :] = b[1] .+ b[2] .* u .+ b[3] .* u .^ 2
        alpha[2, :] = b[2] .+ 2 * b[3] .* u
        alpha[3, :] .= 2 * b[3]
    else
        bd = P["breakDate"]
        alpha[1, :] = b[1] .+ b[2] .* u .+ b[3] .* max.(0, t .- bd)
        alpha[2, :] = b[2] .+ b[3] .* Float64.(t .>= bd)
        alpha[3, abs.(t .- bd) .< 1e-9] .= NaN
        @assert bd < C["actualT0"]
    end
    return alpha
end

"Outer record `rep`: fixed path + covariate contribution + independent ARMA noise, rebased."
function reference_outer(C, referenceMethod::Integer, rep::Integer)
    s = C["sample"]
    alpha = reference_path(C, referenceMethod)
    # Same independent outer noise streams as the two completed fixed-null designs.
    seed = 570110300 + rep
    noise = SimulateIntegratedPath.simulate_observation_noise(C, seed)
    P = C["parametric"][REFERENCE_METHODS[referenceMethod]]
    y = alpha[1, :] .+ P["covariateContribution"] .+ noise
    raw = simulated_raw(C, y)
    ref = (s["t"] .>= 1991) .& (s["t"] .< 2021)
    shift = 0.88 - mean(y[ref])
    truth = [alpha[1, end] + shift, 10 * alpha[2, end], 100 * alpha[3, end],
             100 * (alpha[2, end] - alpha[2, C["index0"]]) / (C["endTime"] - C["actualT0"])]
    info = Opts("seed" => seed, "rebaseShift" => shift, "noise" => noise, "averageStart" => C["actualT0"], "endTime" => C["endTime"])
    return raw, truth, info
end

function reference_one_rep(C, referenceMethod, root, snapshot, rep; quiet::Bool=true)
    folder = mkpath_if(joinpath(root, "results", @sprintf("rep_%04d", rep)))
    file = joinpath(folder, "Results.jls")
    input = joinpath(folder, "OuterSample.csv")
    if isfile(file)
        R = load_checkpoint(file)
        @assert R["snapshot"] == snapshot && R["rep"] == rep && R["B"] == 399
        @assert R["inputSHA"] == file_sha256(input)
        R["success"][referenceMethod] && return R
    else
        raw, truth, info = reference_outer(C, referenceMethod, rep)
        writetable(raw, input)
        R = Opts("snapshot" => snapshot, "rep" => rep, "B" => 399, "inputSHA" => file_sha256(input), "truth" => truth,
                 "outerInfo" => info, "testedMethod" => referenceMethod, "point" => fill(NaN, 2, 4),
                 "low" => fill(NaN, 2, 4), "high" => fill(NaN, 2, 4), "success" => falses(2),
                 "validDraws" => fill(NaN, 2, 4), "seconds" => fill(NaN, 2), "message" => fill("", 2))
    end
    m = referenceMethod
    work = mktempdir(folder)
    tick = time()
    try
        o = merge_opts(C["empiricalOptions"][REFERENCE_METHODS[m]], nothing)
        o["datasets"] = ["NASA"]; o["rebaseData"] = true; o["outputDir"] = work
        o["seed"] = 591000000 + 10000 * rep + 1000 * m
        local point, lo, hi, E
        if m == 1
            E = quietly(() -> estimate_quadratic_benchmark(input, o), quiet)["detail"]["NASA"]
            point = zeros(4); lo = zeros(4); hi = zeros(4)
            for (k, f) in enumerate(("position", "velocity", "acceleration"))
                z = E[f]
                point[k] = z["endpoint"]; lo[k] = z["endpoint_ci_low"]; hi[k] = z["endpoint_ci_high"]
            end
            point[4] = point[3]; lo[4] = lo[3]; hi[4] = hi[3]
            R["quadraticCoefficients"] = E["coeff"]; R["quadraticOptions"] = o
        else
            E = quietly(() -> estimate_broken_trend_benchmark(input, o), quiet)["detail"]["NASA"]
            opt = Opts("noiseModel" => "ARMA11", "B" => 399, "alpha" => 0.1, "seed" => o["seed"],
                       "windowT0" => [C["actualT0"]], "windowNames" => ["past_decade"])
            b = bootstrap_broken_trend_arma11(E, opt)
            point = collect(vec(b["estimates"])); lo = collect(b["intervals"][:, 1]); hi = collect(b["intervals"][:, 2])
            R["draws"] = b["draws"]
            R["validDraws"][m, :] = vec(sum(isfinite.(b["draws"]); dims=1)); R["validDraws"][m, 3] = NaN
            R["breakDate"] = E["breakDate"]; R["breakDates"] = b["breakDates"]; R["cpNoise"] = b["noise"]
            R["cpCoefficients"] = b["coefficients"]; R["candidateBreakDates"] = E["candidateBreakDates"]
            R["referenceSearchChecks"] = b["referenceSearchChecks"]; R["changepointOptions"] = o; R["bootstrapOptions"] = opt
            @assert point[3] == 0 && isnan(lo[3]) && isnan(hi[3])
            @assert all(R["validDraws"][m, [1, 2, 4]] .== 399)
        end
        @assert abs(E["sample"]["t"][end] - C["endTime"]) < 1e-8
        @assert 1970 <= E["sample"]["t"][1] < 1970.1
        keep = m == 2 ? [1, 2, 4] : (1:4)
        @assert all(isfinite, vcat(point, lo[keep], hi[keep])) && all(lo[keep] .<= hi[keep])
        R["point"][m, :] = point; R["low"][m, :] = lo; R["high"][m, :] = hi
        R["success"][m] = true; R["message"][m] = ""
    catch e
        R["message"][m] = report(e, catch_backtrace())
    finally
        rm(work; recursive=true, force=true)
    end
    R["seconds"][m] = time() - tick
    R["juliaVersion"] = string(VERSION)
    save_checkpoint(file, R)
    @printf("rep %d/400 %s success=%d %.2fs\n", rep, REFERENCE_METHODS[m], R["success"][m], R["seconds"][m])
    R["success"][m] || println(R["message"][m])
    return R
end

"""
    run_parametric_reference_study(work, design, ids=1:400, nWorkers=1)

`design` is "quadratic_truth" or "changepoint_truth": the matching benchmark is fitted
to records simulated around the corresponding fixed parametric path.
"""
function run_parametric_reference_study(work::AbstractString, design::AbstractString, ids=1:400, nWorkers::Integer=1)
    design in ("quadratic_truth", "changepoint_truth") || error("Unknown design.")
    base = engine_dir(work, "reference_coverage")
    root = mkpath_if(joinpath(base, design))
    all(1 .<= ids .<= 400) && allunique(ids) || error("Invalid replication IDs.")
    snapshot = verify_engine_inputs(work)
    C = load_calibration(joinpath(data_dir(work), "Simulation", "Calibration.mat"))
    referenceMethod = 1 + (design == "changepoint_truth")
    @assert C["schemaVersion"] == 57 && C["sample"]["T"] == 1748 && abs(C["endTime"] - C["actualT0"] - 10) < 1e-8
    @assert C["empiricalOptions"]["quadratic"]["quadratic"]["windowStartYear"] == 1970
    @assert C["empiricalOptions"]["changepoint"]["broken"]["windowStartYear"] == 1970
    alpha = reference_path(C, referenceMethod)
    truth = [alpha[1, end], 10 * alpha[2, end], 100 * alpha[3, end],
             100 * (alpha[2, end] - alpha[2, C["index0"]]) / (C["endTime"] - C["actualT0"])]
    if referenceMethod == 1
        @assert truth[3] > 0 && abs(truth[3] - truth[4]) < 1e-10
    else
        @assert all(truth[3:4] .== 0)
    end
    writetable(DataFrame(t=C["sample"]["t"], x=alpha[1, :], v=10 .* alpha[2, :], a=100 .* alpha[3, :]),
               joinpath(root, "FixedPath.csv"))
    D = Opts("snapshot" => snapshot, "truth" => truth, "endTime" => C["endTime"], "averageStart" => C["actualT0"],
             "outerR" => 400, "innerB" => 399,
             "definition" => "Fitted parametric trend and covariate component held fixed; matching benchmark fitted",
             "design" => design, "quadraticOptions" => C["empiricalOptions"]["quadratic"],
             "changepointOptions" => C["empiricalOptions"]["changepoint"])
    save_checkpoint(joinpath(root, "Design.jls"), D)
    @printf("Fixed reference path: x=%.9f, v=%.9f, a=%.9f, average a=%.9f; R=400, B=399.\n", truth...)
    parallel_map(rep -> reference_one_rep(C, referenceMethod, root, snapshot, rep; quiet=nWorkers == 1), ids; nworkers=nWorkers)
    println("Requested parametric reference replications finished.")
end
