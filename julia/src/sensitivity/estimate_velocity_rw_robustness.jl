"""
    EstimateVelocityRwRobustness

Port of `matlab/engines/sensitivity/estimate_velocity_rw_robustness.m`.

Robustness check for the kinematic state-space hierarchy without acceleration:

    dx(t) = v(t) dt
    dv(t) = sigma dW(t)

The observation equation and nuisance structure mirror the individual x-v-a
state-space model: Almon-lag covariates plus an ARMA(1,1) irregular component. The
main outputs are endpoint/trailing estimates of x(t) and v(t).
"""
module EstimateVelocityRwRobustness

using ..Compat
using LinearAlgebra, Statistics, DataFrames

export estimate_velocity_rw_robustness

"""
    estimate_velocity_rw_robustness(dataFile, userOpts=Opts()) -> Opts

Returns `Opts("options", "positionTable", "velocityTable", "detail")` with
`detail[name]["estimate"]` holding `thetaHat, logLik, exitflag, optimizerOutput,
filter, pred, smoother (alphaSmooth 4 x T, PSmooth), paramsHat, setup`. Writes
`XVRobustness_Table1_Position.csv`, `XVRobustness_Table2_Velocity.csv` and
`XVRobustness_Output.jls` (MATLAB: `.mat`) to `opts["outputDir"]`.
"""
function estimate_velocity_rw_robustness(dataFile::AbstractString, userOpts=Opts())
    @assert !isempty(dataFile) "Provide the path to the analysis panel."
    opts = default_options_local()
    opts = merge_opts(opts, userOpts)
    opts["datasets"] = cellstr(opts["datasets"])

    if !isfile(dataFile) && isfile(joinpath("Data", dataFile))
        dataFile = joinpath("Data", dataFile)
    end
    isfile(dataFile) || error("Data file not found: $dataFile")
    mkpath_if(opts["outputDir"])
    # figure output omitted in the Julia port (MATLAB also creates outputDir/figures)

    # MATLAB calls rng(opts.seed,'twister') here; the estimator draws no random numbers.
    raw = readtable(dataFile)
    data = prepare_data_local(raw, opts)

    datasets = opts["datasets"]
    nD = length(datasets)
    posTable = DataFrame()
    velTable = DataFrame()
    detail = Opts()

    log_printf("\n============================================================\n")
    log_printf("Velocity-RW robustness state-space model\n")
    log_printf("============================================================\n")
    log_printf("Datasets: %s\n", join(datasets, ", "))
    log_printf("Model: dx = v dt, dv = sigma dW\n")

    for j in 1:nD
        datasetName = datasets[j]
        log_printf("\n------------------------------------------------------------\n")
        log_printf("Dataset: %s\n", datasetName)
        log_printf("------------------------------------------------------------\n")

        sample = build_sample_local(data, datasetName, opts)
        ssOpts = state_space_options_for_dataset_local(opts["stateSpace"], datasetName)
        est = estimate_model_local(sample, ssOpts, nothing)
        states = est["smoother"]["alphaSmooth"][1:2, :]
        statsRaw = make_estimands_local(states, Int(scalar(opts["trailingMonths"])))
        stats = scale_estimands_local(statsRaw)

        posTable = vcat_tables(posTable, make_table_row_local(datasetName, stats["x"]))
        velTable = vcat_tables(velTable, make_table_row_local(datasetName, stats["v"]))

        d = Opts()
        d["sample"] = sample["meta"]
        d["estimate"] = est
        d["estimandsRaw"] = statsRaw
        d["estimandsScaled"] = stats
        d["figure"] = ""   # figure output omitted in the Julia port
        detail[datasetName] = d

        log_printf("  x(T)      = %10.4f\n", stats["x"]["endpoint"])
        log_printf("  xbar(60)  = %10.4f\n", stats["x"]["trailing60"])
        log_printf("  v(T)      = %10.4f degC/decade\n", stats["v"]["endpoint"])
        log_printf("  vbar(60)  = %10.4f degC/decade\n", stats["v"]["trailing60"])
    end

    writetable(posTable, joinpath(opts["outputDir"], "XVRobustness_Table1_Position.csv"))
    writetable(velTable, joinpath(opts["outputDir"], "XVRobustness_Table2_Velocity.csv"))
    save_checkpoint(joinpath(opts["outputDir"], "XVRobustness_Output.jls"),
                    Opts("detail" => detail, "opts" => opts))

    out = Opts()
    out["options"] = opts
    out["positionTable"] = posTable
    out["velocityTable"] = velTable
    out["detail"] = detail
    log_printf("\nSaved velocity-RW robustness outputs to:\n  %s\n", opts["outputDir"])
    return out
end

# ===========================================================================
function default_options_local()
    opts = Opts()
    opts["seed"] = 24680
    opts["outputDir"] = joinpath(pwd(), "results_velocity_rw_robustness")
    opts["datasets"] = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"]
    opts["rebaseData"] = true
    opts["trailingMonths"] = 60

    opts["covariates"] = Opts("names" => ["NINO34", "volc2", "ssn"], "standardize" => true,
                              "maxLags" => [12, 12, 12], "almonDegrees" => [2, 1, 1])

    ss = Opts()
    ss["dt"] = 1 / 12
    ss["rhoBound"] = 0.995
    ss["maBound"] = 0.995
    ss["useMonthlyVariance"] = true
    ss["varianceBreakYears"] = Float64[]
    ss["jitter"] = 1e-8
    ss["minVariance"] = 1e-10
    ss["qLowerBound"] = 0
    ss["fixedQ"] = Float64[]
    ss["fixedQByDataset"] = Opts()
    ss["optimizerMaxIter"] = 600
    ss["optimizerTol"] = 1e-6
    opts["stateSpace"] = ss

    opts["figure"] = Opts("visible" => "off", "format" => "png", "width" => 950,
                          "height" => 680, "plotStart" => -Inf)
    return opts
end

function state_space_options_for_dataset_local(baseOpts, datasetName)
    ssOpts = merge_opts(baseOpts, Opts())
    fq = get(baseOpts, "fixedQByDataset", nothing)
    if fq isa AbstractDict && haskey(fq, datasetName)
        ssOpts["fixedQ"] = fq[datasetName]
    end
    return ssOpts
end

# ===========================================================================
function prepare_data_local(raw::DataFrame, opts)
    covNames = cellstr(opts["covariates"]["names"])
    requiredCols = vcat(["t"], opts["datasets"], covNames)
    for c in requiredCols
        c in names(raw) || error("Missing required column in CSV: $c")
    end

    data = Opts()
    t = coerce_numeric_local(raw[!, "t"])
    n = length(t)
    data["t"] = t
    data["n"] = n
    data["calendarYear"] = floor.(t .+ 1e-9)
    data["month"] = [mod(i, 12) + 1 for i in 0:n-1]

    temp = Opts()
    for nm in opts["datasets"]
        temp[nm] = coerce_numeric_local(raw[!, nm])
    end
    if opts["rebaseData"] == true
        temp = rebase_temperature_local(temp, t)
    end
    data["temp"] = temp

    covs = Opts()
    for nm in covNames
        x = coerce_numeric_local(raw[!, nm])
        if opts["covariates"]["standardize"] == true
            mu = nanmean_local(x)
            sd = nanstd_local(x)
            (isfinite(sd) && sd > 0) || error("Covariate $nm has zero or undefined standard deviation.")
            x = (x .- mu) ./ sd
        end
        covs[nm] = x
    end
    data["covariates"] = covs
    return data
end

function rebase_temperature_local(temp, t)
    targetMean = 0.88
    ref = (t .>= 1991) .& (t .< 2021)
    out = Opts()
    for (nm, x) in temp
        mu = nanmean_local(x[ref])
        isfinite(mu) || error("Cannot rebase $nm: no finite values over 1991--2020.")
        out[nm] = x .+ (targetMean - mu)
    end
    return out
end

# ===========================================================================
function build_sample_local(data, datasetName, opts)
    covNames = cellstr(opts["covariates"]["names"])
    almon = build_almon_basis_local(data["covariates"], covNames,
        Int.(numvec(opts["covariates"]["maxLags"])), Int.(numvec(opts["covariates"]["almonDegrees"])))

    yFull = data["temp"][datasetName]
    W = almon["W"]
    validW = vec(all(isfinite.(W); dims=2))
    obsY = .!isnan.(yFull)
    idx = findall(validW .& obsY)
    isempty(idx) && error("No valid observations for $datasetName after building lag basis.")

    use = falses(length(yFull))
    use[idx[1]:idx[end]] = validW[idx[1]:idx[end]]

    sample = Opts()
    sample["name"] = datasetName
    sample["y"] = yFull[use]
    sample["W"] = W[use, :]
    sample["WNames"] = almon["WNames"]
    sample["t"] = data["t"][use]
    sample["month"] = data["month"][use]
    sample["era"] = make_era_index_local(data["calendarYear"][use],
                                         numvec(opts["stateSpace"]["varianceBreakYears"]))
    sample["yObserved"] = .!isnan.(sample["y"])
    sample["T"] = length(sample["y"])

    meta = Opts()
    meta["dataset"] = datasetName
    meta["startDate"] = sample["t"][1]
    meta["endDate"] = sample["t"][end]
    meta["T"] = sample["T"]
    meta["observedY"] = sum(sample["yObserved"])
    meta["internalMissingY"] = sum(.!sample["yObserved"])
    meta["WNames"] = sample["WNames"]
    sample["meta"] = meta
    return sample
end

function build_almon_basis_local(covStruct, covNames, maxLags, degrees)
    nCov = length(covNames)
    n = length(covStruct[covNames[1]])
    K = sum(degrees .+ 1)
    W = fill(NaN, n, K)
    WNames = Vector{String}(undef, K)
    k = 0
    for i in 1:nCov
        x = covStruct[covNames[i]]
        L = maxLags[i]
        deg = degrees[i]
        lagGrid = collect(0.0:L)
        lagScaled = maximum(lagGrid) > 0 ? lagGrid ./ maximum(lagGrid) : lagGrid
        for p in 0:deg
            w = lagScaled .^ p
            col = fill(NaN, n)
            for t in (L+1):n
                ok = true
                for l in 0:L
                    isfinite(x[t-l]) || (ok = false; break)
                end
                if ok
                    s = 0.0
                    for l in 0:L      # sequential sum as MATLAB sum() over 13 terms
                        s += w[l+1] * x[t-l]
                    end
                    col[t] = s
                end
            end
            k += 1
            W[:, k] = col
            WNames[k] = "$(covNames[i])_polydeg$(p)"
        end
    end
    return Opts("W" => W, "WNames" => WNames)
end

function make_era_index_local(calendarYear, breakYears)
    era = ones(Int, length(calendarYear))
    isempty(breakYears) && return era
    breaks = sort(unique(round.(breakYears)))
    for i in eachindex(breaks)
        era[calendarYear .>= breaks[i]] .= i + 1
    end
    return era
end

# ===========================================================================
function estimate_model_local(sample, opts, thetaStart)
    setup = build_setup_local(sample, opts)
    if thetaStart === nothing || isempty(thetaStart)
        thetaStart = initial_theta_local(sample, setup)
    end
    thetaHat, logLik, exitflag, optOut = optimize_local(thetaStart, sample, setup, opts)
    _, filt, pred, params = negloglik_local(thetaHat, sample, setup, opts, false)
    F = state_transition_local(params, setup)
    sm = rts_smoother_local(filt, pred, F)

    est = Opts()
    est["thetaHat"] = thetaHat
    est["logLik"] = logLik
    est["exitflag"] = exitflag
    est["optimizerOutput"] = optOut
    est["filter"] = filt
    est["pred"] = pred
    est["smoother"] = sm
    est["paramsHat"] = params
    est["setup"] = setup
    return est
end

function build_setup_local(sample, opts)
    setup = Opts()
    dt = Float64(scalar(opts["dt"]))
    setup["dt"] = dt
    setup["T"] = sample["T"]
    setup["K"] = size(sample["W"], 2)
    setup["month"] = collect(sample["month"])
    setup["era"] = collect(sample["era"])
    setup["nEra"] = maximum(sample["era"])
    setup["rhoBound"] = Float64(scalar(opts["rhoBound"]))
    setup["maBound"] = Float64(scalar(opts["maBound"]))
    setup["useMonthlyVariance"] = opts["useMonthlyVariance"] == true
    setup["jitter"] = Float64(scalar(opts["jitter"]))
    setup["minVariance"] = Float64(scalar(opts["minVariance"]))
    setup["qLowerBound"] = Float64(scalar(opts["qLowerBound"]))
    fq = get(opts, "fixedQ", nothing)
    setup["fixedQ"] = isemptyopt(fq) ? Float64[] : Float64(scalar(fq))
    setup["SigmaXV"] = [dt^3/3 dt^2/2; dt^2/2 dt]
    setup["numGammaFree"] = setup["useMonthlyVariance"] ? 11 : 0
    setup["numDeltaFree"] = max(setup["nEra"] - 1, 0)
    setup["stateDim"] = 4
    setup["H"] = [1.0, 0.0, 1.0, 0.0]
    return setup
end

function initial_theta_local(sample, setup)
    obs = sample["yObserved"]
    y = sample["y"][obs]
    W = sample["W"][obs, :]
    beta0 = W \ y
    u = y - W * beta0

    rho0 = 0.5
    if length(u) > 2
        c = cor(u[2:end], u[1:end-1])
        if isfinite(c)
            rho0 = max(min(c, 0.9), -0.9)
        end
    end

    theta = vcat(beta0, atanh(rho0 / setup["rhoBound"]), atanh(0.1 / setup["maBound"]))
    if isemptyopt(setup["fixedQ"])
        q0 = max(1e-8, 1e-4 * nanvar_local(u))
        push!(theta, log(max(q0, 1e-10)))
    end
    sig2u0 = max(1e-6, 0.25 * nanvar_local(u))
    return vcat(theta, log(max(sig2u0, 1e-10)), zeros(setup["numGammaFree"]), zeros(setup["numDeltaFree"]))
end

function optimize_local(theta0, sample, setup, opts)
    obj = th -> negloglik_local(th, sample, setup, opts, true)[1]
    # MATLAB: fminunc quasi-newton, MaxIterations=optimizerMaxIter,
    # MaxFunctionEvaluations=50000, OptimalityTolerance=optimizerTol, StepTolerance=1e-10.
    thetaHat, fval, exitflag, out, _, _ = fminunc(obj, theta0;
        MaxIterations=Int(scalar(opts["optimizerMaxIter"])), MaxFunctionEvaluations=50000,
        OptimalityTolerance=Float64(scalar(opts["optimizerTol"])), StepTolerance=1e-10)
    return thetaHat, -fval, exitflag, out
end

# Typed model pieces pulled out of the Opts before the Kalman loop.
struct KalmanInputs
    y::Vector{Float64}
    Wbeta::Vector{Float64}
    obs::Vector{Bool}
    month::Vector{Int}
    era::Vector{Int}
    F::Matrix{Float64}
    Qxv::Matrix{Float64}
    gamma::Vector{Float64}
    delta::Vector{Float64}
    sig2u::Float64
    useMonthly::Bool
    minVariance::Float64
    jitter::Float64
end

function negloglik_local(thetaRaw, sample, setup, opts, onlyNll::Bool=false)
    params = unpack_params_local(thetaRaw, setup)
    F = state_transition_local(params, setup)
    T = Int(sample["T"])
    y = sample["y"]::Vector{Float64}
    W = sample["W"]::Matrix{Float64}
    obs = collect(Bool, sample["yObserved"])
    firstObs = findfirst(obs)
    firstObs === nothing && error("Sample contains no observed y values.")
    beta = params["beta"]::Vector{Float64}
    Wbeta = W * beta
    delta = params["delta"] isa Number ? [Float64(params["delta"])] : params["delta"]::Vector{Float64}
    ki = KalmanInputs(y, Wbeta, obs, setup["month"], setup["era"], F,
                      params["q"] * setup["SigmaXV"], params["gamma"], delta, params["sig2u"],
                      setup["useMonthlyVariance"], setup["minVariance"], setup["jitter"])

    m = 4
    aPrev = zeros(m)
    aPrev[1] = y[firstObs] - dot(W[firstObs, :], beta)
    PPrev = 100.0 * Matrix{Float64}(I, m, m)
    PPrev[3, 3] = 10.0
    PPrev[4, 4] = 10.0

    if onlyNll
        nll = kalman_filter_local!(nothing, ki, aPrev, PPrev, T)
        return nll, nothing, nothing, params
    end
    filt = Opts("aPred" => fill(NaN, m, T), "PPred" => fill(NaN, m, m, T),
                "aFilt" => fill(NaN, m, T), "PFilt" => fill(NaN, m, m, T),
                "v" => fill(NaN, T), "F" => fill(NaN, T), "vStd" => fill(NaN, T))
    pred = Opts("a0" => copy(aPrev), "P0" => copy(PPrev))
    store = (filt["aPred"]::Matrix{Float64}, filt["PPred"]::Array{Float64,3},
             filt["aFilt"]::Matrix{Float64}, filt["PFilt"]::Array{Float64,3},
             filt["v"]::Vector{Float64}, filt["F"]::Vector{Float64}, filt["vStd"]::Vector{Float64})
    nll = kalman_filter_local!(store, ki, aPrev, PPrev, T)
    return nll, filt, pred, params
end

function kalman_filter_local!(store, ki::KalmanInputs, aPrev::Vector{Float64}, PPrev::Matrix{Float64}, T::Int)
    H = [1.0 0.0 1.0 0.0]
    F = ki.F
    nll = 0.0
    for t in 1:T
        if t == 1
            aPred = aPrev
            PPred = PPrev
        else
            Qt = state_noise_local(ki, t)
            aPred = F * aPrev
            PPred = F * PPrev * F' + Qt
        end
        # Julia-only guard: MATLAB eig() throws on Inf/NaN input. Optim's line search
        # can probe such extreme parameters; treat them as a failed likelihood (1e12,
        # MATLAB's value for a non-finite nll) instead of aborting the optimizer.
        all(isfinite, PPred) || return 1e12
        PPred = regularize_cov_local(PPred)
        muObs = (H*aPred)[1] + ki.Wbeta[t]
        if ki.obs[t]
            vt = ki.y[t] - muObs
            Ft = (H*PPred*H')[1] + ki.jitter
            Ft = max(Ft, ki.jitter)
            Kt = (PPred * H') ./ Ft
            aFilt = aPred + vec(Kt) .* vt
            PFilt = PPred - Kt * Ft * Kt'
            all(isfinite, PFilt) || return 1e12
            PFilt = regularize_cov_local(PFilt)
            nll += 0.5 * (log(2pi) + log(Ft) + vt^2 / Ft)
        else
            vt = NaN
            Ft = NaN
            aFilt = aPred
            PFilt = PPred
        end
        aPrev = aFilt
        PPrev = PFilt
        if store !== nothing
            aPredS, PPredS, aFiltS, PFiltS, vS, FS, vStdS = store
            aPredS[:, t] = aPred
            PPredS[:, :, t] = PPred
            aFiltS[:, t] = aFilt
            PFiltS[:, :, t] = PFilt
            vS[t] = vt
            FS[t] = Ft
            if isfinite(vt) && isfinite(Ft) && Ft > 0
                vStdS[t] = vt / sqrt(Ft)
            end
        end
    end
    isfinite(nll) || (nll = 1e12)
    return nll
end

function unpack_params_local(thetaRaw, setup)
    K = Int(setup["K"])
    params = Opts()
    params["beta"] = Float64.(thetaRaw[1:K])
    k = K
    params["rho"] = setup["rhoBound"] * tanh(thetaRaw[k+1]); k += 1
    params["ma"] = setup["maBound"] * tanh(thetaRaw[k+1]); k += 1
    if !isemptyopt(setup["fixedQ"])
        params["q"] = Float64(scalar(setup["fixedQ"]))
    elseif setup["qLowerBound"] > 0
        params["q"] = setup["qLowerBound"] + exp(thetaRaw[k+1]); k += 1
    else
        params["q"] = exp(thetaRaw[k+1]); k += 1
    end
    params["sig2u"] = exp(thetaRaw[k+1]); k += 1
    nG = Int(setup["numGammaFree"])
    if nG > 0
        gammaFree = Float64.(thetaRaw[k+1:k+nG])
        k += nG
        params["gamma"] = vcat(gammaFree, -sum(gammaFree))
    else
        params["gamma"] = zeros(12)
    end
    nDl = Int(setup["numDeltaFree"])
    if nDl > 0
        params["delta"] = vcat(0.0, Float64.(thetaRaw[k+1:k+nDl]))
    else
        params["delta"] = 0.0
    end
    return params
end

function state_transition_local(params, setup)
    dt = setup["dt"]
    return [1.0 dt 0.0 0.0;
            0.0 1.0 0.0 0.0;
            0.0 0.0 params["rho"] params["ma"];
            0.0 0.0 0.0 0.0]
end

function state_noise_local(ki::KalmanInputs, t::Int)
    scale = 1.0
    if ki.useMonthly
        scale *= exp(ki.gamma[ki.month[t]])
    end
    if length(ki.delta) >= ki.era[t]
        scale *= exp(ki.delta[ki.era[t]])
    end
    Rt = max(ki.sig2u * scale, ki.minVariance)
    Qt = zeros(4, 4)
    Qt[1:2, 1:2] = ki.Qxv
    Qt[3:4, 3:4] .= Rt
    return symmetrize_local(Qt)
end

function rts_smoother_local(filt, pred, F)
    aFilt = filt["aFilt"]::Matrix{Float64}
    PFilt = filt["PFilt"]::Array{Float64,3}
    aPred = filt["aPred"]::Matrix{Float64}
    PPred = filt["PPred"]::Array{Float64,3}
    m, T = size(aFilt)
    alphaSmooth = fill(NaN, m, T)
    PSmooth = fill(NaN, m, m, T)
    alphaSmooth[:, T] = aFilt[:, T]
    PSmooth[:, :, T] = PFilt[:, :, T]
    for t in T-1:-1:1
        Ptt = regularize_cov_local(PFilt[:, :, t])
        Ptpred = regularize_cov_local(PPred[:, :, t+1])
        Jt = (Ptt * F') / Ptpred
        alphaSmooth[:, t] = aFilt[:, t] + Jt * (alphaSmooth[:, t+1] - aPred[:, t+1])
        Ps = Ptt + Jt * (PSmooth[:, :, t+1] - Ptpred) * Jt'
        PSmooth[:, :, t] = regularize_cov_local(Ps)
    end
    return Opts("alphaSmooth" => alphaSmooth, "PSmooth" => PSmooth)
end

# ===========================================================================
function make_estimands_local(alphaPath, trailingMonths::Int)
    x = alphaPath[1, :]
    v = alphaPath[2, :]
    n = size(alphaPath, 2)
    L = min(trailingMonths, n)
    idx = (n - L + 1):n
    return Opts("x_T" => x[end], "x_bar" => mean(x[idx]), "v_T" => v[end], "v_bar" => mean(v[idx]))
end

function scale_estimands_local(raw)
    return Opts("x" => Opts("endpoint" => raw["x_T"], "trailing60" => raw["x_bar"]),
                "v" => Opts("endpoint" => 10 * raw["v_T"], "trailing60" => 10 * raw["v_bar"]))
end

make_table_row_local(datasetName, s) =
    DataFrame("Dataset" => [String(datasetName)], "Endpoint_Est" => [s["endpoint"]],
              "Trailing60_Est" => [s["trailing60"]])

# ===========================================================================
function regularize_cov_local(S::AbstractMatrix{Float64})
    S = symmetrize_local(S)
    E = eigen(Symmetric(S))
    d = E.values
    d[.!isfinite.(d)] .= 0
    d = max.(d, 1e-10)
    S = E.vectors * Diagonal(d) * E.vectors'
    return symmetrize_local(S)
end

symmetrize_local(A) = 0.5 .* (A .+ A')

function coerce_numeric_local(x)
    x isa AbstractVector{<:Real} && return Float64.(collect(x))
    return Float64[v isa Real ? Float64(v) : something(tryparse(Float64, string(v)), NaN) for v in x]
end

nanmean_local(x) = (x = x[isfinite.(x)]; isempty(x) ? NaN : mean(x))
nanstd_local(x) = (x = x[isfinite.(x)]; length(x) < 2 ? NaN : std(x))
nanvar_local(x) = (x = x[isfinite.(x)]; isempty(x) ? 1.0 : var(x))

end # module EstimateVelocityRwRobustness
