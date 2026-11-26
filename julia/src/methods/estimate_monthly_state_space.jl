"""
    EstimateMonthlyStateSpace

Port of `matlab/engines/methods/estimate_monthly_state_space.m`.

Fit the monthly kinematic state-space model with optional covariates. Point estimates
use the Kalman smoother. Bootstrap options govern parameter refits, path intervals and
per-draw checkpoints for the coverage experiment.

Internally the hot code (Kalman filter, likelihood, smoother, simulators) works on
typed structs (`SampleT`, `Setup`, `Params`, `FilterOut`, `Est`); the returned result
is an `Opts` tree with exactly the MATLAB field names (see `est_to_opts`,
`setup_to_opts`, `params_to_opts`).
"""
module EstimateMonthlyStateSpace

using ..Compat
using ..KinematicPathValues: kinematic_path_values
using ..BootstrapPathIntervals: bootstrap_path_intervals
using LinearAlgebra, Statistics, Random, Printf, DataFrames
using SpecialFunctions: erfcinv
using Optim, LineSearches
using ADTypes: AutoFiniteDiff

export estimate_monthly_state_space

# ===========================================================================
# Small option helpers (MAT.jl delivers Float64 for integers, 0x0 for [])
# ===========================================================================
_bool(x::Bool) = x
_bool(x::Number) = x != 0
_bool(x::AbstractArray) = _bool(scalar(x))
_int(x) = Int(scalar(x))
_float(x) = Float64(scalar(x))
_str(x::AbstractString) = String(x)
_str(x::Symbol) = String(x)
_str(x::AbstractArray) = String(only(x))
_optstr(d, key, default) = (hasopt(d, key) && !isemptyopt(d[key])) ? _str(d[key]) : default
_getdef(d, key, default) = (d isa AbstractDict && haskey(d, key)) ? d[key] : default

"MATLAB `std(x,0)`: a single observation has standard deviation 0."
_mstd(x) = length(x) == 1 ? 0.0 : std(x)

# ===========================================================================
# Typed internal representations
# ===========================================================================
struct SampleT
    y::Vector{Float64}
    W::Matrix{Float64}
    yObserved::Vector{Bool}
    T::Int
    t::Vector{Float64}
    month::Vector{Int}
    era::Vector{Int}
end

"bsSample = sample; bsSample.y = y; bsSample.yObserved = obs"
with_y(s::SampleT, y::Vector{Float64}, obs::AbstractVector{Bool}) = SampleT(y, s.W, Vector{Bool}(obs), s.T, s.t, s.month, s.era)

struct Setup
    dt::Float64
    T::Int
    K::Int
    month::Vector{Int}
    era::Vector{Int}
    nEra::Int
    rhoBound::Float64
    maBound::Float64
    arOrder::Int
    maOrder::Int
    enforceARStationarity::Bool
    enforceMAInvertibility::Bool
    useMonthlyVariance::Bool
    jitter::Float64
    minVariance::Float64
    qLowerBound::Float64
    fixedQ::Vector{Float64}      # empty, or one element
    SigmaXVA::Matrix{Float64}
    numGammaFree::Int
    numDeltaFree::Int
    residDim::Int
    stateDim::Int
    H::Vector{Float64}
end

struct Params
    beta::Vector{Float64}
    ar::Vector{Float64}
    maCoeffs::Vector{Float64}
    rho::Float64
    ma::Float64
    q::Float64
    sig2u::Float64
    gamma::Vector{Float64}
    delta::Vector{Float64}       # MATLAB scalar 0 is stored as [0.0]
end

struct FilterOut
    aPred::Matrix{Float64}
    PPred::Array{Float64,3}
    aFilt::Matrix{Float64}
    PFilt::Array{Float64,3}
    v::Vector{Float64}
    F::Vector{Float64}
    K::Matrix{Float64}
    vStd::Vector{Float64}
end

struct PredOut
    a0::Vector{Float64}
    P0::Matrix{Float64}
end

struct SmootherOut
    alphaSmooth::Matrix{Float64}
    PSmooth::Array{Float64,3}
end

struct Est
    thetaHat::Vector{Float64}
    logLik::Float64
    exitflag::Float64
    optimizerOutput::Opts
    hessian::Matrix{Float64}
    filter::FilterOut
    pred::PredOut
    smoother::SmootherOut
    paramsHat::Params
    setup::Setup
end

# ---------------------------------------------------------------------------
# Conversions to / from MATLAB-named Opts
# ---------------------------------------------------------------------------
function setup_to_opts(s::Setup)
    return Opts("dt" => s.dt, "T" => s.T, "K" => s.K, "month" => Float64.(s.month),
        "era" => Float64.(s.era), "nEra" => s.nEra, "rhoBound" => s.rhoBound, "maBound" => s.maBound,
        "arOrder" => s.arOrder, "maOrder" => s.maOrder,
        "enforceARStationarity" => s.enforceARStationarity,
        "enforceMAInvertibility" => s.enforceMAInvertibility,
        "useMonthlyVariance" => s.useMonthlyVariance, "jitter" => s.jitter,
        "minVariance" => s.minVariance, "qLowerBound" => s.qLowerBound,
        "fixedQ" => (isempty(s.fixedQ) ? zeros(0, 0) : s.fixedQ[1]),
        "SigmaXVA" => copy(s.SigmaXVA), "numGammaFree" => s.numGammaFree,
        "numDeltaFree" => s.numDeltaFree, "residDim" => s.residDim, "stateDim" => s.stateDim,
        "H" => copy(s.H))
end

function setup_from_opts(d::AbstractDict)
    return Setup(_float(d["dt"]), _int(d["T"]), _int(d["K"]), Int.(numvec(d["month"])),
        Int.(numvec(d["era"])), _int(d["nEra"]), _float(d["rhoBound"]), _float(d["maBound"]),
        _int(d["arOrder"]), _int(d["maOrder"]), _bool(d["enforceARStationarity"]),
        _bool(d["enforceMAInvertibility"]), _bool(d["useMonthlyVariance"]), _float(d["jitter"]),
        _float(d["minVariance"]), _float(d["qLowerBound"]), numvec(d["fixedQ"]),
        Matrix{Float64}(d["SigmaXVA"]), _int(d["numGammaFree"]), _int(d["numDeltaFree"]),
        _int(d["residDim"]), _int(d["stateDim"]), numvec(d["H"]))
end

function params_to_opts(p::Params)
    return Opts("beta" => copy(p.beta), "ar" => copy(p.ar), "maCoeffs" => copy(p.maCoeffs),
        "rho" => p.rho, "ma" => p.ma, "q" => p.q, "sig2u" => p.sig2u, "gamma" => copy(p.gamma),
        "delta" => (length(p.delta) == 1 ? p.delta[1] : copy(p.delta)))
end

function params_from_opts(d::AbstractDict)
    return Params(numvec(d["beta"]), numvec(d["ar"]), numvec(d["maCoeffs"]), _float(d["rho"]),
        _float(d["ma"]), _float(d["q"]), _float(d["sig2u"]), numvec(d["gamma"]), numvec(d["delta"]))
end

filter_to_opts(f::FilterOut) = Opts("aPred" => f.aPred, "PPred" => f.PPred, "aFilt" => f.aFilt,
    "PFilt" => f.PFilt, "v" => f.v, "F" => f.F, "K" => f.K, "vStd" => f.vStd)
filter_from_opts(d) = FilterOut(d["aPred"], d["PPred"], d["aFilt"], d["PFilt"], d["v"], d["F"], d["K"], d["vStd"])

function est_to_opts(e::Est)
    return Opts("thetaHat" => e.thetaHat, "logLik" => e.logLik, "exitflag" => e.exitflag,
        "optimizerOutput" => e.optimizerOutput, "hessian" => e.hessian,
        "filter" => filter_to_opts(e.filter),
        "pred" => Opts("a0" => e.pred.a0, "P0" => e.pred.P0),
        "smoother" => Opts("alphaSmooth" => e.smoother.alphaSmooth, "PSmooth" => e.smoother.PSmooth),
        "paramsHat" => params_to_opts(e.paramsHat), "setup" => setup_to_opts(e.setup))
end

function est_from_opts(d::AbstractDict)
    return Est(numvec(d["thetaHat"]), _float(d["logLik"]), _float(d["exitflag"]),
        Opts(d["optimizerOutput"]), Matrix{Float64}(d["hessian"]), filter_from_opts(d["filter"]),
        PredOut(numvec(d["pred"]["a0"]), Matrix{Float64}(d["pred"]["P0"])),
        SmootherOut(d["smoother"]["alphaSmooth"], d["smoother"]["PSmooth"]),
        params_from_opts(d["paramsHat"]), setup_from_opts(d["setup"]))
end

# ===========================================================================
# Main entry point
# ===========================================================================
"""
    estimate_monthly_state_space(dataFile, userOpts=Opts()) -> Opts

Julia port of the MATLAB function of the same name. `userOpts` is merged recursively
into the defaults (`default_options_local`). Returns an `Opts` with fields
`options`, `positionTable`, `velocityTable`, `accelerationTable` (DataFrames) and
`detail[<dataset>]` (MATLAB field names, e.g.
`out["detail"]["NASA"]["pointEstimate"]["smoother"]["alphaSmooth"]`, 3+r x T).
Writes `SS_Table1_Position.csv`, `SS_Table2_Velocity.csv`, `SS_Table3_Acceleration.csv`
and `SS_Table_Bootstrap_Output.jls` to `opts["outputDir"]`.
"""
function estimate_monthly_state_space(dataFile::AbstractString, userOpts=Opts())
    @assert !isempty(dataFile) "Provide the path to the analysis panel."
    opts = merge_opts(default_options_local(), userOpts)

    isfile(dataFile) || error("Data file not found: $dataFile")
    outputDir = _str(opts["outputDir"])
    mkpath_if(outputDir)

    # MATLAB: rng(opts.seed,'twister') -> one serial stream for this call.
    rng = draw_rng(_float(opts["seed"]))
    # parpool management dropped (threads via parallel_map).

    raw = readtable(dataFile)
    data = prepare_data_local(raw, opts)

    datasets = cellstr(opts["datasets"])
    nD = length(datasets)
    B = _int(opts["bootstrap"]["B"])
    useParallel = _bool(opts["bootstrap"]["useParallel"])
    posRows = Vector{Opts}(undef, nD)
    velRows = Vector{Opts}(undef, nD)
    accRows = Vector{Opts}(undef, nD)
    detail = Opts()

    log_printf("\n============================================================\n")
    log_printf("Estimating monthly state-space estimates\n")
    log_printf("============================================================\n")
    log_printf("Datasets: %s\n", join(datasets, ", "))
    log_printf("Bootstrap replications: %d\n", B)
    log_printf("Include parameter uncertainty: %s\n", tf_to_yesno_local(_bool(opts["bootstrap"]["includeParameterUncertainty"])))
    log_printf("Use parfor: %s\n", tf_to_yesno_local(useParallel))
    if useParallel && !isemptyopt(opts["bootstrap"]["nWorkers"])
        log_printf("Requested workers: %d\n", _int(opts["bootstrap"]["nWorkers"]))
    end

    for j in 1:nD
        datasetName = datasets[j]
        log_printf("\n------------------------------------------------------------\n")
        log_printf("Dataset: %s\n", datasetName)
        log_printf("------------------------------------------------------------\n")

        sample, sampleOpts = build_sample_local(data, datasetName, opts)

        log_printf("start t = %.4f\n", sample.t[1])
        log_printf("end   t = %.4f\n", sample.t[end])
        log_printf("T = %d, observed y = %d, internal missing y = %d\n",
            sample.T, sum(sample.yObserved), sum(.!sample.yObserved))
        log_printf("Using maxLags      = [%s]\n", join(string.(Int.(numvec(opts["covariates"]["maxLags"]))), "  "))
        log_printf("Using almonDegrees = [%s]\n", join(string.(Int.(numvec(opts["covariates"]["almonDegrees"]))), "  "))

        ssOpts = state_space_options_for_dataset_local(opts["stateSpace"], datasetName)

        thetaStart = Float64[]
        tsb = _getdef(ssOpts, "thetaStartByDataset", nothing)
        if tsb isa AbstractDict && haskey(tsb, datasetName)
            thetaStart = numvec(tsb[datasetName])
        end

        ckDir = _getdef(opts["bootstrap"], "checkpointDir", nothing)
        local pointEst::Est
        if ckDir !== nothing && !isemptyopt(ckDir)
            ckDir = _str(ckDir)
            pf = joinpath(ckDir, "PointFit.jls")
            key = _str(opts["bootstrap"]["checkpointKey"])
            if isfile(pf)
                L = load_checkpoint(pf)
                @assert key == L["key"] "Point checkpoint mismatch."
                pointEst = est_from_opts(L["pointEst"])
            else
                pointEst = estimate_individual_model_local(sample, ssOpts, thetaStart)
                @assert pointEst.exitflag > 0 "Outer point fit did not converge."
                save_checkpoint(pf, Opts("key" => key, "pointEst" => est_to_opts(pointEst)))
            end
        else
            pointEst = estimate_individual_model_local(sample, ssOpts, thetaStart)
        end

        pointStates = pointEst.smoother.alphaSmooth[1:3, :]
        trailingMonths = _int(opts["trailingMonths"])
        pointStatsRaw = make_estimands_local(pointStates, trailingMonths)
        pointStats = scale_estimands_local(pointStatsRaw)
        if average_acceleration_enabled_local(opts)
            pointAverageAcceleration = make_average_acceleration_detail_local(
                pointEst.smoother.alphaSmooth, sample.t, opts["averageAcceleration"])
        else
            pointAverageAcceleration = Opts()
        end

        optsDataset = copy(opts)
        optsDataset["stateSpace"] = ssOpts
        boot = run_bootstrap_local(sample, pointEst, optsDataset, rng)

        posRows[j] = make_table_row_local(datasetName, pointStats["x"], boot["position"])
        velRows[j] = make_table_row_local(datasetName, pointStats["v"], boot["velocity"])
        accRows[j] = make_table_row_local(datasetName, pointStats["a"], boot["acceleration"])

        d = Opts()
        d["sample"] = sampleOpts["meta"]
        # Retain the estimation sample as well as its compact metadata.
        d["sampleData"] = sampleOpts
        d["pointEstimate"] = est_to_opts(pointEst)
        d["pointEstimandsRaw"] = pointStatsRaw
        d["pointEstimandsScaled"] = pointStats
        d["pointAverageAcceleration"] = pointAverageAcceleration
        d["bootstrap"] = boot
        detail[datasetName] = d

        log_printf("  x(T)      = %10.4f\n", pointStats["x"]["endpoint"])
        log_printf("  xbar(60)  = %10.4f\n", pointStats["x"]["trailing60"])
        log_printf("  v(T)      = %10.4f degC/decade\n", pointStats["v"]["endpoint"])
        log_printf("  vbar(60)  = %10.4f degC/decade\n", pointStats["v"]["trailing60"])
        log_printf("  a(T)      = %10.4f degC/decade^2\n", pointStats["a"]["endpoint"])
        log_printf("  abar(60)  = %10.4f degC/decade^2\n", pointStats["a"]["trailing60"])
        if average_acceleration_enabled_local(opts)
            log_printf("  abar(%g,T) = %10.4f degC/decade^2\n",
                _float(opts["averageAcceleration"]["T0"]), pointAverageAcceleration["estimate"])
        end
        if B > 0
            ciPct = round(Int, 100 * (1 - _float(opts["bootstrap"]["ciAlpha"])))
            for (lab, f) in (("x", "position"), ("v", "velocity"), ("a", "acceleration"))
                log_printf("  %d%% CI %s(T):     [%10.4f, %10.4f]\n", ciPct, lab,
                    boot[f]["endpoint_ci_low"], boot[f]["endpoint_ci_high"])
            end
            log_printf("  Bootstrap SE x(T), v(T), a(T): [%10.4f, %10.4f, %10.4f]\n",
                boot["position"]["endpoint_se"], boot["velocity"]["endpoint_se"], boot["acceleration"]["endpoint_se"])
        end
    end

    posTable = rows_to_table_local(posRows)
    velTable = rows_to_table_local(velRows)
    accTable = rows_to_table_local(accRows)

    writetable(posTable, joinpath(outputDir, "SS_Table1_Position.csv"))
    writetable(velTable, joinpath(outputDir, "SS_Table2_Velocity.csv"))
    writetable(accTable, joinpath(outputDir, "SS_Table3_Acceleration.csv"))
    save_checkpoint(joinpath(outputDir, "SS_Table_Bootstrap_Output.jls"), Opts("detail" => detail, "opts" => opts))

    out = Opts()
    out["options"] = opts
    out["positionTable"] = posTable
    out["velocityTable"] = velTable
    out["accelerationTable"] = accTable
    out["detail"] = detail

    log_printf("\nSaved SS table outputs to:\n  %s\n", outputDir)
    return out
end

# ===========================================================================
function default_options_local()
    o = Opts()
    o["seed"] = 12345
    o["outputDir"] = joinpath(pwd(), "results_monthly_state_space")
    o["datasets"] = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"]
    o["rebaseData"] = true
    o["trailingMonths"] = 60
    # Optional supplementary estimand used by the coverage-study extension.
    # It is deliberately not written to Tables 1--3.
    o["averageAcceleration"] = Opts("enabled" => false, "T0" => 2015)

    o["covariates"] = Opts("names" => ["NINO34", "volc2", "ssn"], "standardize" => true,
        "maxLags" => [12, 12, 12], "almonDegrees" => [2, 1, 1], "includeMonthlyDummies" => false)

    o["stateSpace"] = Opts("dt" => 1 / 12, "rhoBound" => 0.995, "maBound" => 0.995,
        "arOrder" => 1, "maOrder" => 1, "enforceARStationarity" => true,
        "enforceMAInvertibility" => false, "useMonthlyVariance" => true,
        "varianceBreakYears" => Float64[], "jitter" => 1e-8, "minVariance" => 1e-10,
        "qLowerBound" => 0, "fixedQ" => Float64[], "fixedQByDataset" => Opts(),
        "optimizerMaxIter" => 600, "optimizerTol" => 1e-6, "verbose" => false,
        "computeHessian" => false)

    o["bootstrap"] = Opts(
        "B" => 499,
        # Enable full-path error bands when requested.
        "pathBands" => false,
        "method" => "stateSimulation",
        # 'anchoredDraw' (default): parameter draws are re-smoothed on y.
        # 'bootstrapError': simulate a known latent path, re-estimate on y*,
        # and use the bootstrap distribution of estimator minus true state.
        "inferenceMode" => "anchoredDraw",
        # 'recursive' implements the standardized-innovation recursion in
        # Rodriguez and Ruiz (2012, Eq. 12). 'fixedPrediction' is retained for
        # the fixed-prediction innovation bootstrap.
        "innovationReconstruction" => "fixedPrediction",
        "includeParameterUncertainty" => true,
        "drawInitialState" => true,
        # 'smoothedInitial' (historical), 'fixedInitial', 'conditionalPrefix'.
        "parametricInitialization" => "smoothedInitial",
        "anchorYear" => 1970,
        "startAtOriginalTheta" => true,
        "ciAlpha" => 0.05,
        "maxRefitTries" => 2,
        "useParallel" => false,
        "nWorkers" => Float64[])
    return o
end

# ===========================================================================
function state_space_options_for_dataset_local(baseOpts::AbstractDict, datasetName::AbstractString)
    ssOpts = Opts(String(k) => v for (k, v) in baseOpts)
    fq = _getdef(baseOpts, "fixedQByDataset", nothing)
    if fq isa AbstractDict && haskey(fq, datasetName)
        ssOpts["fixedQ"] = fq[datasetName]
    end
    return ssOpts
end

# ===========================================================================
# Bootstrap drivers
# ===========================================================================
"Number of threads used for `parfor` loops."
function _nworkers(opts)
    nw = _getdef(opts["bootstrap"], "nWorkers", nothing)
    return (nw === nothing || isemptyopt(nw)) ? Threads.nthreads() : _int(nw)
end

"""
Per-draw RNG for a `parfor` loop. MATLAB draws from unseeded worker streams there;
so that results do not depend on the thread count, each draw b gets `draw_rng(opts.seed + b)` (the same seed
expression MATLAB uses in `run_saved_rep_local`).
"""
_draw_rng(opts, b) = draw_rng(_float(opts["seed"]) + b)

function run_bootstrap_local(sample::SampleT, pointEst::Est, opts::Opts, rng::AbstractRNG)
    bo = opts["bootstrap"]
    B = _int(bo["B"])
    ciAlpha = _float(bo["ciAlpha"])
    useAverageAcceleration = average_acceleration_enabled_local(opts)
    usePathBands = _bool(bo["pathBands"])
    includePU = _bool(bo["includeParameterUncertainty"])
    if usePathBands && (!is_bootstrap_error_mode_local(opts) || !includePU)
        error("Full path bands require bootstrapError with parameter re-estimation.")
    end
    if B <= 0
        boot = summarize_bootstrap_local(zeros(0, 0), zeros(0, 0), zeros(0, 0), ciAlpha)
        if useAverageAcceleration
            boot["averageAcceleration"] = empty_average_acceleration_bootstrap_local(opts["averageAcceleration"])
        end
        return boot
    end

    if (is_bootstrap_error_mode_local(opts) || is_conditional_pmse_mode_local(opts)) && !includePU
        error("bootstrapError and conditionalPMSE inference require parameter re-estimation.")
    end
    if useAverageAcceleration && !is_bootstrap_error_mode_local(opts)
        error("averageAcceleration is currently implemented for the local bootstrap-error procedure only.")
    end

    msg = @sprintf("  Bootstrapping (%d reps", B)
    if includePU
        msg *= ", re-estimating parameters"
        if is_bootstrap_error_mode_local(opts)
            msg *= "; estimator-error pivots"
        elseif is_conditional_pmse_mode_local(opts)
            msg *= "; conditional PMSE"
        end
    elseif is_kalman_innovation_bootstrap_local(opts)
        msg *= ", fixed parameters via Kalman innovation bootstrap"
    else
        msg *= ", fixed parameters via simulation smoother"
    end
    _bool(bo["useParallel"]) && (msg *= ", parfor")
    log_printf("%s) ...\n", msg)

    if !includePU
        if is_kalman_innovation_bootstrap_local(opts)
            repsX, repsV, repsA = run_fixed_parameter_innovation_bootstrap_local(sample, pointEst, opts, rng)
        else
            repsX, repsV, repsA = run_conditional_uncertainty_local(thetaHat_from_pointest_local(pointEst),
                sample, pointEst.setup, opts, rng)
        end
        return summarize_bootstrap_local(repsX, repsV, repsA, ciAlpha)
    end

    trailingMonths = _int(opts["trailingMonths"])
    if is_conditional_pmse_mode_local(opts)
        means, withinVariances = run_conditional_pmse_bootstrap_local(sample, pointEst, opts, rng)
        pointScaled = scale_estimands_local(make_estimands_local(pointEst.smoother.alphaSmooth[1:3, :], trailingMonths))
        return summarize_conditional_pmse_local(means, withinVariances, pointScaled, ciAlpha)
    end

    repsX = fill(NaN, B, 2)
    repsV = fill(NaN, B, 2)
    repsA = fill(NaN, B, 2)
    repsAverageAcceleration = fill(NaN, B)
    pathErrors = Vector{Matrix{Float64}}(undef, B)

    if _bool(bo["useParallel"])
        res = parallel_map(1:B; nworkers=_nworkers(opts)) do b
            r = run_saved_rep_local(b, sample, pointEst, opts, nothing)
            log_printf("    %d / %d\n", b, B)
            r
        end
    else
        res = Vector{Any}(undef, B)
        for b in 1:B
            log_printf("    %d / %d\n", b, B)
            res[b] = run_saved_rep_local(b, sample, pointEst, opts, rng)
        end
    end
    for b in 1:B
        xRow, vRow, aRow, avgRow, pathError = res[b]
        pathErrors[b] = pathError
        repsX[b, :] = xRow
        repsV[b, :] = vRow
        repsA[b, :] = aRow
        repsAverageAcceleration[b] = avgRow
    end

    repsX = repsX[vec(all(isfinite, repsX; dims=2)), :]
    repsV = repsV[vec(all(isfinite, repsV; dims=2)), :]
    repsA = repsA[vec(all(isfinite, repsA; dims=2)), :]

    if is_bootstrap_error_mode_local(opts)
        pointScaled = scale_estimands_local(make_estimands_local(pointEst.smoother.alphaSmooth[1:3, :], trailingMonths))
        boot = summarize_bootstrap_error_local(repsX, repsV, repsA, pointScaled, ciAlpha)
        if usePathBands
            boot["pathBands"] = bootstrap_path_intervals(pointEst.smoother.alphaSmooth,
                cat(pathErrors...; dims=3), ciAlpha)
        end
        if useAverageAcceleration
            pointAA = average_acceleration_from_state_path_local(pointEst.smoother.alphaSmooth,
                sample.t, opts["averageAcceleration"])[1]
            boot["averageAcceleration"] = summarize_bootstrap_error_scalar_local(
                repsAverageAcceleration, pointAA, ciAlpha, opts["averageAcceleration"], sample.t)
        end
    else
        boot = summarize_bootstrap_local(repsX, repsV, repsA, ciAlpha)
    end
    return boot
end

# ===========================================================================
function _mode_string(opts, field, default)
    return _optstr(opts["bootstrap"], field, default)
end

function is_kalman_innovation_bootstrap_local(opts)
    method = lowercase(_mode_string(opts, "method", "stateSimulation"))
    return method in ("kalmaninnovation", "innovation", "stofferwall", "stoffer-wall")
end

function is_bootstrap_error_mode_local(opts)
    mode = lowercase(_mode_string(opts, "inferenceMode", "anchoredDraw"))
    return mode in ("bootstraperror", "error", "basicerror")
end

function is_conditional_pmse_mode_local(opts)
    mode = lowercase(_mode_string(opts, "inferenceMode", "anchoredDraw"))
    return mode in ("conditionalpmse", "conditionalpmsenormal", "rodriguezruiz")
end

# ===========================================================================
"Rows [endpoint, trailing60] of x, v, a from a (scaled) estimand Opts."
_xva_rows(s) = ([s["x"]["endpoint"], s["x"]["trailing60"]],
                [s["v"]["endpoint"], s["v"]["trailing60"]],
                [s["a"]["endpoint"], s["a"]["trailing60"]])

"Serial loop (main stream) or parfor (per-draw seeds); returns results in order."
function _bootstrap_loop(f, opts, rng, B; progress_every_tenth::Bool=true)
    if _bool(opts["bootstrap"]["useParallel"])
        return parallel_map(b -> f(_draw_rng(opts, b)), 1:B; nworkers=_nworkers(opts))
    end
    out = Vector{Any}(undef, B)
    for b in 1:B
        if !progress_every_tenth || (mod(b, max(1, round(Int, B / 10))) == 0 || b == 1 || b == B)
            log_printf("    %d / %d\n", b, B)
        end
        out[b] = f(rng)
    end
    return out
end

function run_fixed_parameter_innovation_bootstrap_local(sample::SampleT, pointEst::Est, opts, rng)
    B = _int(opts["bootstrap"]["B"])
    trailingMonths = _int(opts["trailingMonths"])
    thetaHat = thetaHat_from_pointest_local(pointEst)
    res = _bootstrap_loop(opts, rng, B) do r
        bsSample = simulate_kalman_innovation_bootstrap_sample_local(sample, pointEst, opts, r)
        condEst = evaluate_given_theta_local(bsSample, opts["stateSpace"], thetaHat)
        _xva_rows(scale_estimands_local(make_estimands_local(condEst.smoother.alphaSmooth[1:3, :], trailingMonths)))
    end
    return _stack_rows(res, B)
end

function _stack_rows(res, B)
    repsX = fill(NaN, B, 2); repsV = fill(NaN, B, 2); repsA = fill(NaN, B, 2)
    for b in 1:B
        x, v, a = res[b]
        repsX[b, :] = x; repsV[b, :] = v; repsA[b, :] = a
    end
    return repsX, repsV, repsA
end

function run_conditional_uncertainty_local(thetaHat, sample::SampleT, setup::Setup, opts, rng)
    B = _int(opts["bootstrap"]["B"])
    trailingMonths = _int(opts["trailingMonths"])
    _, filt, pred, params = negloglik_local(thetaHat, sample, setup, false)
    F = state_transition_local(params, setup)
    sm = rts_smoother_local(filt, pred, F)
    res = _bootstrap_loop(opts, rng, B) do r
        alphaDraw = simulation_smoother_draw_local(filt, sm, F, r)
        _xva_rows(scale_estimands_local(make_estimands_local(alphaDraw[1:3, :], trailingMonths)))
    end
    return _stack_rows(res, B)
end

# ===========================================================================
# Pseudo-sample simulators
# ===========================================================================
function simulate_bootstrap_sample_local(sample::SampleT, pointEst::Est, opts, rng)
    params = pointEst.paramsHat
    setup = pointEst.setup
    F = state_transition_local(params, setup)
    H = setup.H
    T = sample.T
    m = setup.stateDim
    bo = opts["bootstrap"]

    alpha = fill(NaN, m, T)
    y = fill(NaN, T)
    Wbeta = _wbeta(sample.W, params.beta)

    initialization = _optstr(bo, "parametricInitialization", "smoothedInitial")
    init = lowercase(initialization)
    if init in ("smoothedinitial", "smoothed")
        a1 = pointEst.smoother.alphaSmooth[:, 1]
        P1 = regularize_cov_local(pointEst.smoother.PSmooth[:, :, 1])
        if _bool(bo["drawInitialState"])
            alpha[:, 1] = mvnrnd_local(rng, a1, P1)
        else
            alpha[:, 1] = a1
        end
        if sample.yObserved[1]
            y[1] = dot(H, alpha[:, 1]) + Wbeta[1]
        end
        simulationStart = 2
    elseif init in ("fixedinitial", "fixed1880")
        # Conditional on the fitted state at the first observed month.
        alpha[:, 1] = pointEst.smoother.alphaSmooth[:, 1]
        if sample.yObserved[1]
            y[1] = dot(H, alpha[:, 1]) + Wbeta[1]
        end
        simulationStart = 2
    elseif init in ("conditionalprefix", "conditional1970", "prefix")
        anchor = bootstrap_anchor_index_local(sample, bo)
        # Preserve the realised pre-anchor record and draw only from the filtered
        # state distribution given that record (filtering, not smoothing).
        y[1:anchor] = sample.y[1:anchor]
        alpha[:, anchor] = mvnrnd_local(rng, pointEst.filter.aFilt[:, anchor],
            regularize_cov_local(pointEst.filter.PFilt[:, :, anchor]))
        simulationStart = anchor + 1
    else
        error("Unknown parametricInitialization: $initialization")
    end

    for t in simulationStart:T
        shock = draw_state_noise_local(params, setup, t, rng)
        alpha[:, t] = F * alpha[:, t-1] + shock
        if sample.yObserved[t]
            y[t] = dot(H, alpha[:, t]) + Wbeta[t]
        end
    end
    return with_y(sample, y, .!isnan.(y)), alpha
end

function bootstrap_anchor_index_local(sample::SampleT, bootstrapOpts)
    anchorYear = 1970.0
    if hasopt(bootstrapOpts, "anchorYear") && !isemptyopt(bootstrapOpts["anchorYear"])
        anchorYear = bootstrapOpts["anchorYear"]
    end
    (anchorYear isa Number || length(anchorYear) == 1) && isfinite(scalar(anchorYear)) ||
        error("Expected input to be scalar and finite.")
    anchorYear = _float(anchorYear)
    anchor = findfirst(>=(anchorYear), sample.t)
    if anchor === nothing || anchor >= sample.T
        error("bootstrap.anchorYear must lie inside the estimation sample before its endpoint.")
    end
    sample.yObserved[anchor] || error("The selected bootstrap anchor month has a missing observation.")
    return anchor
end

function simulate_bootstrap_sample_dispatch_local(sample::SampleT, pointEst::Est, opts, rng)
    method = _optstr(opts["bootstrap"], "method", "stateSimulation")
    m = lowercase(method)
    if m in ("statesimulation", "parametric", "parametricstate")
        return simulate_bootstrap_sample_local(sample, pointEst, opts, rng)
    elseif m in ("posteriorresidual", "localposterior", "conditionalposterior")
        return simulate_posterior_residual_bootstrap_sample_local(sample, pointEst, opts, rng)
    elseif m in ("kalmaninnovation", "innovation", "stofferwall", "stoffer-wall")
        return simulate_kalman_innovation_bootstrap_sample_local(sample, pointEst, opts, rng), nothing
    else
        error("Unknown bootstrap method: $method")
    end
end

"""
Conditional/local pseudo-sample generator. The x-v-a trajectory is a
simulation-smoother draw given the observed record; a fresh ARMA residual path is
then generated around it. Retains a known latent truth for an estimator-error
bootstrap.
"""
function simulate_posterior_residual_bootstrap_sample_local(sample::SampleT, pointEst::Est, opts, rng)
    params = pointEst.paramsHat
    setup = pointEst.setup
    F = state_transition_local(params, setup)
    H = setup.H
    T = sample.T

    alphaTrue = simulation_smoother_draw_local(pointEst.filter, pointEst.smoother, F, rng)
    residIdx = 4:setup.stateDim
    Fr = F[residIdx, residIdx]
    for t in 2:T
        shock = draw_state_noise_local(params, setup, t, rng)   # xva part drawn and discarded, as in MATLAB
        alphaTrue[residIdx, t] = Fr * alphaTrue[residIdx, t-1] + shock[residIdx]
    end

    Wbeta = _wbeta(sample.W, params.beta)
    y = fill(NaN, T)
    for t in 1:T
        if sample.yObserved[t]
            y[t] = dot(H, @view alphaTrue[:, t]) + Wbeta[t]
        end
    end
    return with_y(sample, y, .!isnan.(y)), alphaTrue
end

"""
Resample standardized one-step-ahead Kalman innovations and reconstruct a bootstrap
observation sequence through the fitted Kalman recursions.
"""
function simulate_kalman_innovation_bootstrap_sample_local(sample::SampleT, pointEst::Est, opts, rng)
    params = pointEst.paramsHat
    setup = pointEst.setup
    H = setup.H
    T = sample.T
    reconstruction = _optstr(opts["bootstrap"], "innovationReconstruction", "fixedPrediction")
    rec = lowercase(reconstruction)

    vStd = pointEst.filter.vStd
    zPool = vStd[sample.yObserved .& isfinite.(vStd)]
    isempty(zPool) && error("Cannot run Kalman innovation bootstrap: no finite standardized innovations.")
    zPool = zPool .- mean(zPool)
    sdZ = _mstd(zPool)
    if isfinite(sdZ) && sdZ > 0
        zPool = zPool ./ sdZ
    end
    nZ = length(zPool)
    Wbeta = _wbeta(sample.W, params.beta)
    yStar = fill(NaN, T)

    if rec in ("fixedprediction", "fixedpred", "prediction")
        for t in 1:T
            if sample.yObserved[t]
                Ft = max(pointEst.filter.F[t], setup.jitter)
                muObs = dot(H, @view pointEst.filter.aPred[:, t]) + Wbeta[t]
                zStar = zPool[rand(rng, 1:nZ)]
                yStar[t] = muObs + sqrt(Ft) * zStar
            end
        end
        return with_y(sample, yStar, sample.yObserved .& isfinite.(yStar))
    end

    rec in ("recursive", "kalmanrecursive") || error("Unknown innovation reconstruction mode: $reconstruction")

    Fmat = state_transition_local(params, setup)
    aPrev = copy(pointEst.pred.a0)
    PPrev = copy(pointEst.pred.P0)
    for t in 1:T
        if t == 1
            aPred = aPrev
            PPred = PPrev
        else
            Qt = state_noise_local(params, setup, t)
            aPred = Fmat * aPrev
            PPred = Fmat * PPrev * Fmat' + Qt
        end
        PPred = regularize_cov_local(PPred)
        if sample.yObserved[t]
            muObs = dot(H, aPred) + Wbeta[t]
            Ft = dot(H, PPred * H) + observation_noise_variance_local(params, setup, t) + setup.jitter
            Ft = max(Ft, setup.jitter)
            Kt = (PPred * H) ./ Ft
            zStar = zPool[rand(rng, 1:nZ)]
            vStar = sqrt(Ft) * zStar
            yStar[t] = muObs + vStar
            aFilt = aPred + Kt * vStar
            PFilt = regularize_cov_local(PPred - (Kt * Ft) * Kt')
        else
            aFilt = aPred
            PFilt = PPred
        end
        aPrev = aFilt
        PPrev = PFilt
    end
    return with_y(sample, yStar, sample.yObserved .& isfinite.(yStar))
end

function draw_state_noise_local(params::Params, setup::Setup, t::Int, rng)
    qxva = params.q .* setup.SigmaXVA
    xvaShock = mvnrnd_local(rng, zeros(3), qxva)
    Rt = resid_variance_local(params, setup, t)
    uShock = sqrt(Rt) * randn(rng)
    residShock = zeros(setup.residDim)
    if setup.residDim > 0
        residShock[1] = uShock
    end
    if setup.maOrder > 0
        residShock[setup.arOrder+1] = uShock
    end
    return vcat(xvaShock, residShock)
end

function evaluate_given_theta_local(sample::SampleT, stateOpts, thetaHat)
    setup = build_setup_local(sample, stateOpts)
    _, filt, pred, params = negloglik_local(thetaHat, sample, setup, false)
    filt === nothing && error("Parameter vector is not admissible.")
    F = state_transition_local(params, setup)
    sm = rts_smoother_local(filt, pred, F)
    np = length(thetaHat)
    return Est(collect(Float64, thetaHat), NaN, NaN, Opts(), fill(NaN, np, np), filt, pred, sm, params, setup)
end

function simulation_smoother_draw_local(filt::FilterOut, sm::SmootherOut, F::Matrix{Float64}, rng)
    m, T = size(filt.aFilt)
    alphaDraw = fill(NaN, m, T)
    alphaDraw[:, T] = mvnrnd_local(rng, sm.alphaSmooth[:, T], sm.PSmooth[:, :, T])
    for t in T-1:-1:1
        Ptt = regularize_cov_local(filt.PFilt[:, :, t])
        Ptpred = regularize_cov_local(filt.PPred[:, :, t+1])
        Jt = mrdivide_local(Ptt * F', Ptpred)
        mt = filt.aFilt[:, t] + Jt * (alphaDraw[:, t+1] - filt.aPred[:, t+1])
        Ct = regularize_cov_local(Ptt - Jt * Ptpred * Jt')
        alphaDraw[:, t] = mvnrnd_local(rng, mt, Ct)
    end
    return alphaDraw
end

thetaHat_from_pointest_local(pointEst::Est) = pointEst.thetaHat

# ===========================================================================
# One parameter-uncertainty bootstrap replicate
# ===========================================================================
function run_parameter_bootstrap_rep_local(sample::SampleT, pointEst::Est, opts, rng)
    bo = opts["bootstrap"]
    trailingMonths = _int(opts["trailingMonths"])
    xRow = [NaN, NaN]; vRow = [NaN, NaN]; aRow = [NaN, NaN]
    averageAccelerationRow = NaN
    pathError = zeros(0, 0)
    pathBands = _bool(bo["pathBands"])
    if pathBands
        pathError = fill(NaN, sample.T, 4)
    end

    success = false
    thetaStart = pointEst.thetaHat
    alphaTrue = nothing
    bsEst = nothing
    for tryNum in 1:_int(bo["maxRefitTries"])
        bsSample, alphaTrue = simulate_bootstrap_sample_dispatch_local(sample, pointEst, opts, rng)
        try
            thetaStartUse = _bool(bo["startAtOriginalTheta"]) ? thetaStart : Float64[]
            bsEst = estimate_individual_model_local(bsSample, opts["stateSpace"], thetaStartUse)
            success = all(isfinite, bsEst.thetaHat)
            success && break
        catch err
            err isa InterruptException && rethrow()
            success = false
        end
    end
    success || return xRow, vRow, aRow, averageAccelerationRow, pathError
    thetaStar = bsEst.thetaHat

    try
        if is_bootstrap_error_mode_local(opts)
            alphaTrue === nothing && error("bootstrapError inference requires stateSimulation pseudo-samples.")
            estimateStats = scale_estimands_local(make_estimands_local(bsEst.smoother.alphaSmooth[1:3, :], trailingMonths))
            trueStats = scale_estimands_local(make_estimands_local(alphaTrue[1:3, :], trailingMonths))
            ex, ev, ea = _xva_rows(estimateStats)
            tx, tv, ta = _xva_rows(trueStats)
            xRow = ex .- tx; vRow = ev .- tv; aRow = ea .- ta
            if pathBands
                pathError = kinematic_path_values(bsEst.smoother.alphaSmooth) .- kinematic_path_values(alphaTrue)
            end
            if average_acceleration_enabled_local(opts)
                estAA = average_acceleration_from_state_path_local(bsEst.smoother.alphaSmooth, sample.t, opts["averageAcceleration"])[1]
                trueAA = average_acceleration_from_state_path_local(alphaTrue, sample.t, opts["averageAcceleration"])[1]
                averageAccelerationRow = estAA - trueAA
            end
            return xRow, vRow, aRow, averageAccelerationRow, pathError
        end

        condEst = evaluate_given_theta_local(sample, opts["stateSpace"], thetaStar)
        F = state_transition_local(condEst.paramsHat, condEst.setup)
        alphaDraw = simulation_smoother_draw_local(condEst.filter, condEst.smoother, F, rng)
        xRow, vRow, aRow = _xva_rows(scale_estimands_local(make_estimands_local(alphaDraw[1:3, :], trailingMonths)))
    catch err
        err isa InterruptException && rethrow()
        # leave NaN rows
    end
    return xRow, vRow, aRow, averageAccelerationRow, pathError
end

# ===========================================================================
# Conditional PMSE (Rodriguez and Ruiz, 2012)
# ===========================================================================
function run_conditional_pmse_bootstrap_local(sample::SampleT, pointEst::Est, opts, rng)
    B = _int(opts["bootstrap"]["B"])
    means = fill(NaN, B, 6)
    withinVariances = fill(NaN, B, 6)
    if _bool(opts["bootstrap"]["useParallel"])
        res = parallel_map(1:B; nworkers=_nworkers(opts)) do b
            r = run_conditional_pmse_rep_local(sample, pointEst, opts, _draw_rng(opts, b))
            log_printf("    %d / %d\n", b, B)
            r
        end
    else
        res = Vector{Any}(undef, B)
        for b in 1:B
            log_printf("    %d / %d\n", b, B)
            res[b] = run_conditional_pmse_rep_local(sample, pointEst, opts, rng)
        end
    end
    for b in 1:B
        means[b, :] = res[b][1]
        withinVariances[b, :] = res[b][2]
    end
    ok = vec(all(isfinite, means; dims=2) .& all(isfinite, withinVariances; dims=2))
    return means[ok, :], withinVariances[ok, :]
end

function run_conditional_pmse_rep_local(sample::SampleT, pointEst::Est, opts, rng)
    bo = opts["bootstrap"]
    trailingMonths = _int(opts["trailingMonths"])
    meanRow = fill(NaN, 6)
    withinRow = fill(NaN, 6)
    success = false
    thetaStart = pointEst.thetaHat
    bsEst = nothing
    for tryNum in 1:_int(bo["maxRefitTries"])
        bsSample, _ = simulate_bootstrap_sample_dispatch_local(sample, pointEst, opts, rng)
        try
            thetaStartUse = _bool(bo["startAtOriginalTheta"]) ? thetaStart : Float64[]
            bsEst = estimate_individual_model_local(bsSample, opts["stateSpace"], thetaStartUse)
            success = all(isfinite, bsEst.thetaHat)
            success && break
        catch err
            err isa InterruptException && rethrow()
            success = false
        end
    end
    success || return meanRow, withinRow
    try
        condEst = evaluate_given_theta_local(sample, opts["stateSpace"], bsEst.thetaHat)
        meanRow = estimands_row_local(condEst.smoother.alphaSmooth, trailingMonths)
        withinRow = conditional_estimand_variances_local(condEst, trailingMonths)
    catch err
        err isa InterruptException && rethrow()
        @warn "Conditional-PMSE bootstrap replicate failed: $(sprint(showerror, err))"
        meanRow = fill(NaN, 6); withinRow = fill(NaN, 6)
    end
    return meanRow, withinRow
end

function estimands_row_local(alphaPath, trailingMonths)
    s = scale_estimands_local(make_estimands_local(alphaPath[1:3, :], trailingMonths))
    return [s["x"]["endpoint"], s["x"]["trailing60"], s["v"]["endpoint"], s["v"]["trailing60"],
            s["a"]["endpoint"], s["a"]["trailing60"]]
end

"""
Exact conditional variances for endpoint and trailing-window means under the
Gaussian smoothing distribution, propagating smoothed cross-covariances with the
RTS gains.
"""
function conditional_estimand_variances_local(condEst::Est, trailingMonths)
    filt = condEst.filter
    sm = condEst.smoother
    F = state_transition_local(condEst.paramsHat, condEst.setup)
    m, T = size(sm.alphaSmooth)
    L = min(trailingMonths, T)
    first = T - L + 1

    gains = Vector{Matrix{Float64}}(undef, max(T - 1, 0))
    for t in first:T-1
        Ptt = regularize_cov_local(filt.PFilt[:, :, t])
        Ptpred = regularize_cov_local(filt.PPred[:, :, t+1])
        gains[t] = mrdivide_local(Ptt * F', Ptpred)
    end

    sumCov = zeros(m, m)
    for s in first:T
        Cts = regularize_cov_local(sm.PSmooth[:, :, s])
        sumCov .+= Cts
        for t in s-1:-1:first
            Cts = gains[t] * Cts
            sumCov .+= Cts .+ Cts'
        end
    end

    endpointVar = [sm.PSmooth[k, k, T] for k in 1:3]
    trailingVar = [sumCov[k, k] for k in 1:3] ./ (L^2)
    scale = [1.0, 10.0, 100.0]
    endpointVar = (scale .^ 2) .* endpointVar
    trailingVar = (scale .^ 2) .* trailingVar
    variances = [endpointVar[1], trailingVar[1], endpointVar[2], trailingVar[2], endpointVar[3], trailingVar[3]]
    return max.(real.(variances), 0.0)
end

function summarize_conditional_pmse_local(means, withinVariances, pointStats, alpha)
    if isempty(means)
        summary = summarize_bootstrap_local(zeros(0, 0), zeros(0, 0), zeros(0, 0), alpha)
        summary["inferenceMode"] = "conditionalPMSE"
        summary["conditionalPMSE"] = Opts("validParameterDraws" => 0, "withinVariances" => zeros(0, 0),
            "parameterVariances" => zeros(0, 0), "pmseVariances" => zeros(0, 0))
        return summary
    end
    parameterVariances = size(means, 1) > 1 ? vec(var(means; dims=1)) : zeros(size(means, 2))
    withinVariancesMean = vec(mean(withinVariances; dims=1))
    pmseVariances = max.(withinVariancesMean .+ parameterVariances, 0.0)
    pointRow = [pointStats["x"]["endpoint"], pointStats["x"]["trailing60"],
                pointStats["v"]["endpoint"], pointStats["v"]["trailing60"],
                pointStats["a"]["endpoint"], pointStats["a"]["trailing60"]]
    z = sqrt(2) * erfcinv(alpha)

    summary = Opts()
    summary["position"] = summarize_conditional_pmse_two_stats_local(pointRow[1:2], pmseVariances[1:2], z)
    summary["velocity"] = summarize_conditional_pmse_two_stats_local(pointRow[3:4], pmseVariances[3:4], z)
    summary["acceleration"] = summarize_conditional_pmse_two_stats_local(pointRow[5:6], pmseVariances[5:6], z)
    summary["inferenceMode"] = "conditionalPMSE"
    summary["replicates"] = Opts("position" => means[:, 1:2], "velocity" => means[:, 3:4],
        "acceleration" => means[:, 5:6])
    summary["conditionalPMSE"] = Opts("validParameterDraws" => size(means, 1),
        "conditionalMeans" => means, "withinVariances" => withinVariances,
        "meanWithinVariances" => withinVariancesMean, "parameterVariances" => parameterVariances,
        "pmseVariances" => pmseVariances)
    return summary
end

function summarize_conditional_pmse_two_stats_local(pointValues, variances, z)
    se = sqrt.(max.(variances, 0.0))
    return Opts("endpoint_ci_low" => pointValues[1] - z * se[1],
        "endpoint_ci_high" => pointValues[1] + z * se[1], "endpoint_se" => se[1], "endpoint_p" => NaN,
        "trailing60_ci_low" => pointValues[2] - z * se[2],
        "trailing60_ci_high" => pointValues[2] + z * se[2], "trailing60_se" => se[2], "trailing60_p" => NaN)
end

# ===========================================================================
# Summaries
# ===========================================================================
function summarize_bootstrap_local(repsX, repsV, repsA, alpha)
    summary = Opts()
    summary["position"] = summarize_two_stats_local(repsX, alpha)
    summary["velocity"] = summarize_two_stats_local(repsV, alpha)
    summary["acceleration"] = summarize_two_stats_local(repsA, alpha)
    summary["replicates"] = Opts("position" => repsX, "velocity" => repsV, "acceleration" => repsA)
    return summary
end

"Basic parametric-bootstrap intervals from estimator-minus-truth errors."
function summarize_bootstrap_error_local(errX, errV, errA, pointStats, alpha)
    summary = Opts()
    summary["position"] = summarize_bootstrap_error_two_stats_local(errX, pointStats["x"], alpha)
    summary["velocity"] = summarize_bootstrap_error_two_stats_local(errV, pointStats["v"], alpha)
    summary["acceleration"] = summarize_bootstrap_error_two_stats_local(errA, pointStats["a"], alpha)
    summary["inferenceMode"] = "bootstrapError"
    summary["replicates"] = Opts("position" => errX, "velocity" => errV, "acceleration" => errA)
    return summary
end

function average_acceleration_enabled_local(opts)
    aa = _getdef(opts, "averageAcceleration", nothing)
    return aa isa AbstractDict && haskey(aa, "enabled") && _bool(aa["enabled"])
end

function make_average_acceleration_detail_local(alphaPath, t, averageOpts)
    estimate, index0, actualT0, elapsedDecades = average_acceleration_from_state_path_local(alphaPath, t, averageOpts)
    return Opts("estimate" => estimate, "T0" => averageOpts["T0"], "index0" => index0,
        "actualT0" => actualT0, "endTime" => t[end], "elapsedDecades" => elapsedDecades)
end

"""
Average acceleration between the first sample date at or after T0 and T:
[v(T)-v(T0)] / ((T-T0)/10), in deg C per decade squared.
"""
function average_acceleration_from_state_path_local(alphaPath, t, averageOpts)
    T0raw = _getdef(averageOpts, "T0", nothing)
    if T0raw === nothing || !(T0raw isa Number || (T0raw isa AbstractArray && length(T0raw) == 1)) ||
       !isfinite(scalar(T0raw))
        error("averageAcceleration.T0 must be a finite scalar year.")
    end
    T0 = _float(T0raw)
    t = vec(t)
    index0 = findfirst(>=(T0), t)
    if index0 === nothing || index0 >= length(t)
        error("averageAcceleration.T0 must lie inside the estimation sample before T.")
    end
    actualT0 = t[index0]
    elapsedDecades = (t[end] - actualT0) / 10
    if !isfinite(elapsedDecades) || elapsedDecades <= 0
        error("Average-acceleration elapsed time is not positive.")
    end
    vEnd = 10 * alphaPath[2, end]
    v0 = 10 * alphaPath[2, index0]
    estimate = (vEnd - v0) / elapsedDecades
    return estimate, index0, actualT0, elapsedDecades
end

function empty_average_acceleration_bootstrap_local(averageOpts)
    return Opts("estimate" => NaN, "endpoint_ci_low" => NaN, "endpoint_ci_high" => NaN,
        "endpoint_se" => NaN, "endpoint_p" => NaN, "replicates" => zeros(0),
        "T0" => averageOpts["T0"], "actualT0" => NaN, "endTime" => NaN, "elapsedDecades" => NaN)
end

function summarize_bootstrap_error_scalar_local(errors, pointEstimate, alpha, averageOpts, t)
    errors = errors[isfinite.(errors)]
    if isempty(errors)
        s = empty_average_acceleration_bootstrap_local(averageOpts)
        s["estimate"] = pointEstimate
        return s
    end
    _, _, actualT0, elapsedDecades = average_acceleration_from_state_path_local(zeros(3, length(t)), t, averageOpts)
    lo = 100 * (alpha / 2)
    hi = 100 * (1 - alpha / 2)
    return Opts("estimate" => pointEstimate,
        "endpoint_ci_low" => pointEstimate - prctile(errors, hi),
        "endpoint_ci_high" => pointEstimate - prctile(errors, lo),
        "endpoint_se" => _mstd(errors), "endpoint_p" => NaN, "replicates" => errors,
        "T0" => averageOpts["T0"], "actualT0" => actualT0, "endTime" => t[end],
        "elapsedDecades" => elapsedDecades)
end

function summarize_bootstrap_error_two_stats_local(errors, pointObj, alpha)
    isempty(errors) && return summarize_two_stats_local(zeros(0, 0), alpha)
    errors = errors[vec(all(isfinite, errors; dims=2)), :]
    isempty(errors) && return summarize_two_stats_local(zeros(0, 0), alpha)
    lo = 100 * (alpha / 2)
    hi = 100 * (1 - alpha / 2)
    endpointErrors = errors[:, 1]
    trailingErrors = errors[:, 2]
    # A bootstrap error distribution alone does not define the posterior-style
    # one-sided state probabilities reported for anchored draws.
    return Opts(
        "endpoint_ci_low" => pointObj["endpoint"] - prctile(endpointErrors, hi),
        "endpoint_ci_high" => pointObj["endpoint"] - prctile(endpointErrors, lo),
        "endpoint_se" => _mstd(endpointErrors), "endpoint_p" => NaN,
        "trailing60_ci_low" => pointObj["trailing60"] - prctile(trailingErrors, hi),
        "trailing60_ci_high" => pointObj["trailing60"] - prctile(trailingErrors, lo),
        "trailing60_se" => _mstd(trailingErrors), "trailing60_p" => NaN)
end

function _empty_two_stats()
    return Opts("endpoint_ci_low" => NaN, "endpoint_ci_high" => NaN, "endpoint_se" => NaN,
        "endpoint_p" => NaN, "trailing60_ci_low" => NaN, "trailing60_ci_high" => NaN,
        "trailing60_se" => NaN, "trailing60_p" => NaN)
end

function summarize_two_stats_local(X, alpha)
    isempty(X) && return _empty_two_stats()
    X = X[vec(all(isfinite, X; dims=2)), :]
    isempty(X) && return _empty_two_stats()
    lo = 100 * (alpha / 2)
    hi = 100 * (1 - alpha / 2)
    endpoint = X[:, 1]
    trailing = X[:, 2]
    return Opts("endpoint_ci_low" => prctile(endpoint, lo), "endpoint_ci_high" => prctile(endpoint, hi),
        "endpoint_se" => _mstd(endpoint), "endpoint_p" => empirical_one_sided_p_local(endpoint, 0),
        "trailing60_ci_low" => prctile(trailing, lo), "trailing60_ci_high" => prctile(trailing, hi),
        "trailing60_se" => _mstd(trailing), "trailing60_p" => empirical_one_sided_p_local(trailing, 0))
end

function empirical_one_sided_p_local(x, nullValue)
    x = x[isfinite.(x)]
    isempty(x) && return NaN
    return (1 + sum(x .<= nullValue)) / (length(x) + 1)
end

function make_table_row_local(datasetName, pointObj, bootObj)
    return Opts("Dataset" => String(datasetName),
        "Endpoint_Est" => pointObj["endpoint"], "Endpoint_SE" => bootObj["endpoint_se"],
        "Endpoint_CI_Low" => bootObj["endpoint_ci_low"], "Endpoint_CI_High" => bootObj["endpoint_ci_high"],
        "Endpoint_P" => bootObj["endpoint_p"],
        "Trailing60_Est" => pointObj["trailing60"], "Trailing60_SE" => bootObj["trailing60_se"],
        "Trailing60_CI_Low" => bootObj["trailing60_ci_low"], "Trailing60_CI_High" => bootObj["trailing60_ci_high"],
        "Trailing60_P" => bootObj["trailing60_p"])
end

const _TABLE_COLUMNS = ["Dataset", "Endpoint_Est", "Endpoint_SE", "Endpoint_CI_Low", "Endpoint_CI_High",
    "Endpoint_P", "Trailing60_Est", "Trailing60_SE", "Trailing60_CI_Low", "Trailing60_CI_High", "Trailing60_P"]

"struct2table(vertcat(rows{:})) with the MATLAB column order."
function rows_to_table_local(rows::Vector{Opts})
    df = DataFrame()
    df[!, "Dataset"] = String[r["Dataset"] for r in rows]
    for c in _TABLE_COLUMNS[2:end]
        df[!, c] = Float64[Float64(r[c]) for r in rows]
    end
    return df
end

function scale_estimands_local(raw)
    return Opts("x" => Opts("endpoint" => raw["x_T"], "trailing60" => raw["x_bar"]),
        "v" => Opts("endpoint" => 10 * raw["v_T"], "trailing60" => 10 * raw["v_bar"]),
        "a" => Opts("endpoint" => 100 * raw["a_T"], "trailing60" => 100 * raw["a_bar"]))
end

function make_estimands_local(alphaPath::AbstractMatrix, trailingMonths::Integer)
    n = size(alphaPath, 2)
    L = min(trailingMonths, n)
    idx = (n-L+1):n
    return Opts("x_T" => alphaPath[1, end], "x_bar" => _seqmean(@view alphaPath[1, idx]),
        "v_T" => alphaPath[2, end], "v_bar" => _seqmean(@view alphaPath[2, idx]),
        "a_T" => alphaPath[3, end], "a_bar" => _seqmean(@view alphaPath[3, idx]))
end

"Left-to-right mean (MATLAB `mean` of a short vector)."
function _seqmean(x)
    s = 0.0
    for v in x
        s += v
    end
    return s / length(x)
end

# ===========================================================================
# Data preparation
# ===========================================================================
function prepare_data_local(raw::DataFrame, opts)
    datasets = cellstr(opts["datasets"])
    covNames = cellstr(opts["covariates"]["names"])
    requiredCols = vcat(["t"], datasets, covNames)
    for c in requiredCols
        c in names(raw) || error("Missing required column in CSV: $c")
    end

    t = coerce_numeric_local(raw[!, "t"])
    n = length(t)
    data = Opts()
    data["t"] = t
    data["n"] = n
    data["calendarYear"] = floor.(t .+ 1e-9)
    data["month"] = [mod(i, 12) + 1 for i in 0:n-1]

    temp = Opts()
    for nm in datasets
        temp[nm] = coerce_numeric_local(raw[!, nm])
    end
    if _bool(opts["rebaseData"])
        temp = rebase_temperature_local(temp, datasets, t)
    end
    data["temp"] = temp

    covs = Opts()
    for nm in covNames
        x = coerce_numeric_local(raw[!, nm])
        if _bool(opts["covariates"]["standardize"])
            mu = nanmean_local(x)
            sd = nanstd_local(x)
            (isfinite(sd) && sd > 0) || error("Covariate $nm has zero or undefined standard deviation.")
            covs[nm] = (x .- mu) ./ sd
        else
            covs[nm] = x
        end
    end
    data["covariates"] = covs
    return data
end

"""
Foster-Rahmstorf preindustrial translation: each dataset is shifted by a constant
so its 1991-2020 average equals 0.88 degC.
"""
function rebase_temperature_local(temp, names, t)
    targetMean = 0.88
    maskRef = (t .>= 1991) .& (t .< 2021)
    out = Opts()
    for nm in names
        mu = nanmean_local(temp[nm][maskRef])
        isfinite(mu) || error("Cannot rebase $nm: no finite values over 1991-2020.")
        out[nm] = temp[nm] .+ (targetMean - mu)
    end
    return out
end

function build_sample_local(data, datasetName, opts)
    covNames = cellstr(opts["covariates"]["names"])
    tAll = data["t"]::Vector{Float64}
    nAll = length(tAll)
    if isempty(covNames)
        almon = Opts("W" => zeros(nAll, 0), "WNames" => String[], "coeffInfo" => Opts[])
    else
        almon = build_almon_basis_local(data["covariates"], covNames,
            Int.(numvec(opts["covariates"]["maxLags"])), Int.(numvec(opts["covariates"]["almonDegrees"])))
    end
    Wall = almon["W"]::Matrix{Float64}

    yFull = data["temp"][datasetName]::Vector{Float64}
    validW = vec(all(isfinite, Wall; dims=2))
    obsY = .!isnan.(yFull)
    idx = findall(validW .& obsY)
    isempty(idx) && error("No valid observations for $datasetName after building lag basis.")
    startIdx = idx[1]
    endIdx = idx[end]
    use = falses(length(yFull))
    use[startIdx:endIdx] = validW[startIdx:endIdx]

    y = yFull[use]
    W = Wall[use, :]
    WNames = copy(almon["WNames"])
    t = tAll[use]
    month = data["month"][use]
    if _bool(_getdef(opts["covariates"], "includeMonthlyDummies", false))
        W, WNames = append_monthly_mean_dummies_local(W, WNames, month)
    end
    era = make_era_index_local(data["calendarYear"][use], numvec(opts["stateSpace"]["varianceBreakYears"]))
    yObserved = Vector{Bool}(.!isnan.(y))
    T = length(y)

    s = Opts()
    s["name"] = String(datasetName)
    s["y"] = y
    s["W"] = W
    s["WNames"] = WNames
    s["t"] = t
    s["month"] = Float64.(month)
    s["era"] = Float64.(era)
    s["yObserved"] = yObserved
    s["T"] = T
    s["lagInfo"] = almon
    s["meta"] = Opts("dataset" => String(datasetName), "startDate" => t[1], "endDate" => t[end],
        "T" => T, "observedY" => sum(yObserved), "internalMissingY" => sum(.!yObserved),
        "WNames" => WNames)
    return SampleT(y, W, yObserved, T, t, month, era), s
end

function build_almon_basis_local(covStruct, covNames, maxLags, degrees)
    nCov = length(covNames)
    n = length(covStruct[covNames[1]])
    K = sum(degrees .+ 1)
    W = fill(NaN, n, K)
    WNames = Vector{String}(undef, K)
    coeffInfo = Vector{Opts}(undef, nCov)
    k = 0
    for i in 1:nCov
        x = covStruct[covNames[i]]::Vector{Float64}
        L = maxLags[i]
        deg = degrees[i]
        lagGrid = collect(0.0:L)
        lagScaled = L > 0 ? lagGrid ./ L : lagGrid
        coeffInfo[i] = Opts("covariate" => covNames[i], "maxLag" => L, "degree" => deg, "lagGrid" => lagGrid)
        for p in 0:deg
            w = lagScaled .^ p
            for t in (L+1):n
                ok = true
                s = 0.0
                for l in 0:L
                    v = x[t-l]
                    if !isfinite(v)
                        ok = false
                        break
                    end
                    s += w[l+1] * v
                end
                ok && (W[t, k+1] = s)
            end
            k += 1
            WNames[k] = @sprintf("%s_polydeg%d", covNames[i], p)
        end
    end
    return Opts("W" => W, "WNames" => WNames, "coeffInfo" => coeffInfo)
end

"Add 11 seasonal mean dummies (December is the omitted reference month)."
function append_monthly_mean_dummies_local(W, WNames, month)
    D = zeros(length(month), 11)
    for m in 1:11
        D[:, m] = Float64.(month .== m)
    end
    return hcat(W, D), vcat(WNames, [@sprintf("month_%02d_vs_Dec", m) for m in 1:11])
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
# Estimation
# ===========================================================================
function estimate_individual_model_local(sample::SampleT, opts::AbstractDict, thetaStart=Float64[])
    setup = build_setup_local(sample, opts)
    if thetaStart === nothing || isempty(thetaStart)
        thetaStart = initial_theta_local(sample, setup)
    end
    thetaHat, logLik, exitflag, out, hessian = optimize_local(collect(Float64, thetaStart), sample, setup, opts)
    _, filt, pred, params = negloglik_local(thetaHat, sample, setup, false)
    filt === nothing && error("Estimated parameter vector is not admissible.")
    F = state_transition_local(params, setup)
    sm = rts_smoother_local(filt, pred, F)
    return Est(thetaHat, logLik, Float64(exitflag), out, hessian, filt, pred, sm, params, setup)
end

function build_setup_local(sample::SampleT, opts::AbstractDict)
    dt = _float(opts["dt"])
    arOrder = _int(_getdef(opts, "arOrder", 1))
    maOrder = _int(_getdef(opts, "maOrder", 1))
    useMonthlyVariance = _bool(opts["useMonthlyVariance"])
    fixedQ = numvec(_getdef(opts, "fixedQ", Float64[]))
    length(fixedQ) <= 1 || error("stateSpace.fixedQ must be empty or a scalar.")
    SigmaXVA = [dt^5/20 dt^4/8 dt^3/6;
                dt^4/8  dt^3/3 dt^2/2;
                dt^3/6  dt^2/2 dt]
    nEra = maximum(sample.era)
    residDim = arOrder + maOrder
    stateDim = 3 + residDim
    H = zeros(stateDim)
    H[1] = 1
    residDim > 0 && (H[4] = 1)
    return Setup(dt, sample.T, size(sample.W, 2), copy(sample.month), copy(sample.era), nEra,
        _float(opts["rhoBound"]), _float(opts["maBound"]), arOrder, maOrder,
        _bool(_getdef(opts, "enforceARStationarity", true)), _bool(_getdef(opts, "enforceMAInvertibility", false)),
        useMonthlyVariance, _float(opts["jitter"]), _float(opts["minVariance"]), _float(opts["qLowerBound"]),
        fixedQ, SigmaXVA, useMonthlyVariance ? 11 : 0, max(nEra - 1, 0), residDim, stateDim, H)
end

function initial_theta_local(sample::SampleT, setup::Setup)
    obs = sample.yObserved
    y = sample.y[obs]
    W = sample.W[obs, :]
    beta0 = size(W, 2) == 0 ? Float64[] : W \ y
    u = size(W, 2) == 0 ? copy(y) : y - W * beta0

    rho0 = 0.5
    if length(u) > 2
        c = cor(u[2:end], u[1:end-1])
        if isfinite(c)
            rho0 = max(min(c, 0.9), -0.9)
        end
    end
    ar0 = zeros(setup.arOrder)
    setup.arOrder >= 1 && (ar0[1] = rho0)
    ma0 = zeros(setup.maOrder)
    setup.maOrder >= 1 && (ma0[1] = 0.1)

    sig2u0 = max(1e-6, 0.25 * nanvar_local(u))
    pieces = Vector{Float64}[beta0, atanh.(ar0 ./ setup.rhoBound), atanh.(ma0 ./ setup.maBound)]
    if isempty(setup.fixedQ)
        q0 = max(1e-8, 1e-4 * nanvar_local(u))
        push!(pieces, [log(max(q0, 1e-10))])
    end
    push!(pieces, [log(max(sig2u0, 1e-10))], zeros(setup.numGammaFree), zeros(setup.numDeltaFree))
    return reduce(vcat, pieces)
end

function optimize_local(theta0::Vector{Float64}, sample::SampleT, setup::Setup, opts)
    ws = KFWork(setup, sample.T)
    obj = th -> negloglik_only(th, sample, setup, ws)
    f0 = obj(theta0)
    computeHessian = _bool(_getdef(opts, "computeHessian", false))
    # MATLAB fminunc('quasi-newton') -> Compat.fminunc (first step scaled to
    # -g/norm(g,Inf) as in MATLAB); the fminsearch fallback branch (used only
    # without the Optimization Toolbox) is dropped.
    thetaHat, fval, exitflag, out, _, hessian = fminunc(obj, theta0;
        MaxIterations=_int(opts["optimizerMaxIter"]), MaxFunctionEvaluations=50000,
        OptimalityTolerance=_float(opts["optimizerTol"]), StepTolerance=1e-10, hessian=computeHessian)
    computeHessian || (hessian = fill(NaN, length(theta0), length(theta0)))
    out = Opts(out)
    if !isfinite(fval) || (isfinite(f0) && fval > f0)
        thetaHat = copy(theta0)
        fval = f0
        exitflag = 0
        out["retainedStart"] = true
        hessian = fill(NaN, length(theta0), length(theta0))
    else
        out["retainedStart"] = false
    end
    return collect(Float64, thetaHat), -fval, exitflag, out, hessian
end

# ===========================================================================
# Kalman filter / likelihood (type-stable, allocation-free inner loop)
# ===========================================================================
struct KFWork
    F::Matrix{Float64}
    aPrev::Vector{Float64}
    aPred::Vector{Float64}
    aFilt::Vector{Float64}
    PH::Vector{Float64}
    Kt::Vector{Float64}
    PPrev::Matrix{Float64}
    PPred::Matrix{Float64}
    PFilt::Matrix{Float64}
    tmp::Matrix{Float64}
    ea::Matrix{Float64}
    ev::Matrix{Float64}
    ed::Vector{Float64}
    eb::Vector{Float64}
    ez::Vector{Float64}
    Wbeta::Vector{Float64}
    bvec::Vector{Float64}
end

function KFWork(setup::Setup, T::Int)
    m = setup.stateDim
    Mz() = zeros(m, m)
    Vz() = zeros(m)
    bvec = zeros(setup.residDim)
    setup.residDim > 0 && (bvec[1] = 1)
    setup.maOrder > 0 && (bvec[setup.arOrder+1] = 1)
    return KFWork(Mz(), Vz(), Vz(), Vz(), Vz(), Vz(), Mz(), Mz(), Mz(), Mz(), Mz(), Mz(), Vz(), Vz(), Vz(),
        zeros(T), bvec)
end

"Objective for the optimizer: negative log-likelihood only."
function negloglik_only(thetaRaw::AbstractVector, sample::SampleT, setup::Setup, ws::KFWork)::Float64
    params = unpack_params_local(thetaRaw, setup)
    arma_is_admissible_local(params, setup) || return 1e12
    nll = kalman_filter!(ws, params, setup, sample, nothing)
    return isfinite(nll) ? nll : 1e12
end

"""
    negloglik_local(thetaRaw, sample, setup, onlyNll) -> (nll, filt, pred, params)

`filt`/`pred` are `nothing` when `onlyNll` or when the ARMA part is not admissible.
"""
function negloglik_local(thetaRaw::AbstractVector, sample::SampleT, setup::Setup, onlyNll::Bool=false)
    params = unpack_params_local(thetaRaw, setup)
    if !arma_is_admissible_local(params, setup)
        return 1e12, nothing, nothing, params
    end
    ws = KFWork(setup, sample.T)
    if onlyNll
        nll = kalman_filter!(ws, params, setup, sample, nothing)
        return (isfinite(nll) ? nll : 1e12), nothing, nothing, params
    end
    m, T = setup.stateDim, sample.T
    filt = FilterOut(fill(NaN, m, T), fill(NaN, m, m, T), fill(NaN, m, T), fill(NaN, m, m, T),
        fill(NaN, T), fill(NaN, T), fill(NaN, m, T), fill(NaN, T))
    nll = kalman_filter!(ws, params, setup, sample, filt)
    pred = _initial_pred(ws, params, setup, sample)
    return (isfinite(nll) ? nll : 1e12), filt, pred, params
end

function _first_observed(sample::SampleT)
    firstObs = findfirst(sample.yObserved)
    firstObs === nothing && error("Sample contains no observed y values.")
    return firstObs
end

function _initial_pred(ws::KFWork, params::Params, setup::Setup, sample::SampleT)
    m = setup.stateDim
    firstObs = _first_observed(sample)
    a0 = zeros(m)
    a0[1] = sample.y[firstObs] - ws.Wbeta[firstObs]
    P0 = Matrix{Float64}(100.0 * I, m, m)
    m >= 4 && (P0[4:end, 4:end] = Matrix{Float64}(10.0 * I, m - 3, m - 3))
    return PredOut(a0, P0)
end

"W(t,:)*beta for every t (0 when there are no covariates)."
function _wbeta(W::Matrix{Float64}, beta::Vector{Float64})
    T, K = size(W)
    out = zeros(T)
    @inbounds for t in 1:T
        s = 0.0
        for k in 1:K
            s += W[t, k] * beta[k]
        end
        out[t] = s
    end
    return out
end

@inline function resid_variance_local(params::Params, setup::Setup, t::Int)
    scale = 1.0
    if setup.useMonthlyVariance
        scale *= exp(params.gamma[setup.month[t]])
    end
    e = setup.era[t]
    if length(params.delta) >= e
        scale *= exp(params.delta[e])
    end
    return max(params.sig2u * scale, setup.minVariance)
end

"""
The Kalman filter of `negloglik_local`. Returns the negative log-likelihood and,
when `store` is a `FilterOut`, fills its arrays. No allocations in the time loop.

Deviation (robustness only): when a predicted or filtered covariance becomes
non-finite (overflowing trial parameters in a line search), MATLAB's `eig` raises an
error; with `store === nothing` (optimizer objective) this returns `Inf`, which
`negloglik_only` maps to MATLAB's 1e12 penalty. With `store` the MATLAB error is kept.
"""
function kalman_filter!(ws::KFWork, params::Params, setup::Setup, sample::SampleT,
                        store::Union{Nothing,FilterOut})::Float64
    m = setup.stateDim
    T = sample.T
    y = sample.y
    obs = sample.yObserved
    H = setup.H
    F = ws.F
    state_transition!(F, params, setup)
    Wb = ws.Wbeta
    W = sample.W
    K = size(W, 2)
    @inbounds for t in 1:T
        s = 0.0
        for k in 1:K
            s += W[t, k] * params.beta[k]
        end
        Wb[t] = s
    end
    firstObs = _first_observed(sample)

    aPrev, aPred, aFilt = ws.aPrev, ws.aPred, ws.aFilt
    PPrev, PPred, PFilt, tmp = ws.PPrev, ws.PPred, ws.PFilt, ws.tmp
    PH, Kt = ws.PH, ws.Kt
    fill!(aPrev, 0.0)
    aPrev[1] = y[firstObs] - Wb[firstObs]
    fill!(PPrev, 0.0)
    @inbounds for i in 1:m
        PPrev[i, i] = i >= 4 ? 10.0 : 100.0
    end

    q = params.q
    Sxva = setup.SigmaXVA
    bvec = ws.bvec
    rd = setup.residDim
    jitter = setup.jitter
    log2pi = log(2pi)
    nll = 0.0

    @inbounds for t in 1:T
        if t == 1
            copyto!(aPred, aPrev)
            copyto!(PPred, PPrev)
        else
            # aPred = F*aPrev ; PPred = F*PPrev*F' + Qt
            for i in 1:m
                s = 0.0
                for k in 1:m
                    s += F[i, k] * aPrev[k]
                end
                aPred[i] = s
            end
            for j in 1:m, i in 1:m
                s = 0.0
                for k in 1:m
                    s += F[i, k] * PPrev[k, j]
                end
                tmp[i, j] = s
            end
            for j in 1:m, i in 1:m
                s = 0.0
                for k in 1:m
                    s += tmp[i, k] * F[j, k]
                end
                PPred[i, j] = s
            end
            # Qt = blkdiag(q*SigmaXVA, Rt*(b*b'))
            for j in 1:3, i in 1:3
                PPred[i, j] += q * Sxva[i, j]
            end
            if rd > 0
                Rt = resid_variance_local(params, setup, t)
                for j in 1:rd, i in 1:rd
                    PPred[3+i, 3+j] += Rt * (bvec[i] * bvec[j])
                end
            end
        end
        # MATLAB's eig() throws on a non-finite covariance. Here the filter returns
        # Inf instead (negloglik -> 1e12), so that the optimizer's line search can
        # backtrack from overflowing trial points; see `kalman_filter!` docstring.
        if !regularize_cov!(PPred, ws)
            store === nothing || error("Input to EIG must not contain NaN or Inf.")
            return Inf
        end

        muObs = Wb[t]
        for i in 1:m
            muObs += H[i] * aPred[i]
        end

        local vt::Float64, Ft::Float64
        if obs[t]
            vt = y[t] - muObs
            HPH = 0.0
            for i in 1:m
                s = 0.0
                for k in 1:m
                    s += PPred[i, k] * H[k]
                end
                PH[i] = s
                HPH += H[i] * s
            end
            Ft = HPH + observation_noise_variance_local(params, setup, t) + jitter
            Ft = max(Ft, jitter)
            for i in 1:m
                Kt[i] = PH[i] / Ft
                aFilt[i] = aPred[i] + Kt[i] * vt
            end
            for j in 1:m, i in 1:m
                PFilt[i, j] = PPred[i, j] - (Kt[i] * Ft) * Kt[j]
            end
            if !regularize_cov!(PFilt, ws)
                store === nothing || error("Input to EIG must not contain NaN or Inf.")
                return Inf
            end
            nll += 0.5 * (log2pi + log(Ft) + vt^2 / Ft)
        else
            vt = NaN
            Ft = NaN
            fill!(Kt, 0.0)
            copyto!(aFilt, aPred)
            copyto!(PFilt, PPred)
        end

        copyto!(aPrev, aFilt)
        copyto!(PPrev, PFilt)

        if store !== nothing
            for i in 1:m
                store.aPred[i, t] = aPred[i]
                store.aFilt[i, t] = aFilt[i]
                store.K[i, t] = Kt[i]
            end
            for j in 1:m, i in 1:m
                store.PPred[i, j, t] = PPred[i, j]
                store.PFilt[i, j, t] = PFilt[i, j]
            end
            store.v[t] = vt
            store.F[t] = Ft
            if isfinite(vt) && isfinite(Ft) && Ft > 0
                store.vStd[t] = vt / sqrt(Ft)
            end
        end
    end
    return nll
end

# ===========================================================================
function unpack_params_local(thetaRaw::AbstractVector, setup::Setup)
    K = setup.K
    beta = Float64[thetaRaw[i] for i in 1:K]
    k = K
    if setup.arOrder > 0
        ar = setup.rhoBound .* tanh.(Float64[thetaRaw[i] for i in k+1:k+setup.arOrder])
        k += setup.arOrder
    else
        ar = Float64[]
    end
    if setup.maOrder > 0
        maCoeffs = setup.maBound .* tanh.(Float64[thetaRaw[i] for i in k+1:k+setup.maOrder])
        k += setup.maOrder
    else
        maCoeffs = Float64[]
    end
    rho = isempty(ar) ? NaN : ar[1]
    ma = isempty(maCoeffs) ? NaN : maCoeffs[1]

    if !isempty(setup.fixedQ)
        q = setup.fixedQ[1]
    elseif setup.qLowerBound > 0
        q = setup.qLowerBound + exp(thetaRaw[k+1])
        k += 1
    else
        q = exp(thetaRaw[k+1])
        k += 1
    end
    sig2u = exp(thetaRaw[k+1])
    k += 1

    if setup.numGammaFree > 0
        gammaFree = Float64[thetaRaw[i] for i in k+1:k+setup.numGammaFree]
        k += setup.numGammaFree
        gamma = vcat(gammaFree, -sum(gammaFree))
    else
        gamma = zeros(12)
    end
    nDelta = setup.numDeltaFree
    delta = nDelta > 0 ? vcat(0.0, Float64[thetaRaw[i] for i in k+1:k+nDelta]) : [0.0]
    return Params(beta, ar, maCoeffs, rho, ma, q, sig2u, gamma, delta)
end

function state_transition!(F::Matrix{Float64}, params::Params, setup::Setup)
    dt = setup.dt
    fill!(F, 0.0)
    F[1, 1] = 1; F[1, 2] = dt; F[1, 3] = 0.5 * dt^2
    F[2, 2] = 1; F[2, 3] = dt
    F[3, 3] = 1
    r0 = 4
    p = setup.arOrder
    q = setup.maOrder
    for i in 1:p
        F[r0, r0+i-1] = params.ar[i]
    end
    if q > 0
        e0 = r0 + p
        for j in 1:q
            F[r0, e0+j-1] = params.maCoeffs[j]
        end
    end
    for i in 2:p
        F[r0+i-1, r0+i-2] = 1
    end
    for j in 2:q
        F[r0+p+j-1, r0+p+j-2] = 1
    end
    return F
end

function state_transition_local(params::Params, setup::Setup)
    m = setup.stateDim
    return state_transition!(zeros(m, m), params, setup)
end

function state_noise_local(params::Params, setup::Setup, t::Int)
    m = setup.stateDim
    Qt = zeros(m, m)
    Qt[1:3, 1:3] = params.q .* setup.SigmaXVA
    Rt = resid_variance_local(params, setup, t)
    b = zeros(setup.residDim)
    setup.residDim > 0 && (b[1] = 1)
    setup.maOrder > 0 && (b[setup.arOrder+1] = 1)
    if setup.residDim > 0
        Qt[4:end, 4:end] = Rt .* (b * b')
    end
    return symmetrize_local(Qt)
end

function observation_noise_variance_local(params::Params, setup::Setup, t::Int)
    setup.residDim > 0 && return 0.0
    return resid_variance_local(params, setup, t)
end

"MATLAB A/B (B symmetric covariance: Cholesky when positive definite, else LU)."
function mrdivide_local(A::AbstractMatrix, B::AbstractMatrix)
    C = cholesky(Symmetric(B); check=false)
    return issuccess(C) ? Matrix((C \ Matrix(A'))') : A / B
end

function rts_smoother_local(filt::FilterOut, pred, F::Matrix{Float64})
    m, T = size(filt.aFilt)
    alphaSmooth = fill(NaN, m, T)
    PSmooth = fill(NaN, m, m, T)
    alphaSmooth[:, T] = filt.aFilt[:, T]
    PSmooth[:, :, T] = filt.PFilt[:, :, T]
    for t in T-1:-1:1
        Ptt = regularize_cov_local(filt.PFilt[:, :, t])
        Ptpred = regularize_cov_local(filt.PPred[:, :, t+1])
        Jt = mrdivide_local(Ptt * F', Ptpred)
        alphaSmooth[:, t] = filt.aFilt[:, t] + Jt * (alphaSmooth[:, t+1] - filt.aPred[:, t+1])
        PSmooth[:, :, t] = regularize_cov_local(Ptt + Jt * (PSmooth[:, :, t+1] - Ptpred) * Jt')
    end
    return SmootherOut(alphaSmooth, PSmooth)
end

# ===========================================================================
# Covariance regularisation: symmetrize, eig, floor eigenvalues at 1e-10.
# A cyclic Jacobi eigen-solver (allocation-free, accurate to machine precision)
# replaces MATLAB's LAPACK eig; results agree to rounding error.
# ===========================================================================
"In-place regularisation inside the filter; returns `false` for non-finite input."
function regularize_cov!(S::Matrix{Float64}, ws::KFWork)::Bool
    @inbounds for x in S
        isfinite(x) || return false
    end
    _regularize!(S, ws.ea, ws.ev, ws.ed, ws.eb, ws.ez)
    return true
end

function regularize_cov_local(S::AbstractMatrix)
    n = size(S, 1)
    out = Matrix{Float64}(S)
    _regularize!(out, zeros(n, n), zeros(n, n), zeros(n), zeros(n), zeros(n))
    return out
end

function _regularize!(S::Matrix{Float64}, ea, ev, ed, eb, ez)
    n = size(S, 1)
    @inbounds for j in 1:n, i in 1:n
        v = 0.5 * (S[i, j] + S[j, i])
        isfinite(v) || error("Input to EIG must not contain NaN or Inf.")
        ea[i, j] = v
    end
    if !jacobi_eig!(ea, ev, ed, eb, ez)
        # Fallback (never expected): LAPACK symmetric eigensolver.
        for j in 1:n, i in 1:n
            ea[i, j] = 0.5 * (S[i, j] + S[j, i])
        end
        E = eigen(Symmetric(ea))
        ed .= E.values
        ev .= E.vectors
    end
    @inbounds for k in 1:n
        d = ed[k]
        isfinite(d) || (d = 0.0)
        ed[k] = max(d, 1e-10)
    end
    @inbounds for j in 1:n, i in 1:n
        s = 0.0
        for k in 1:n
            s += (ev[i, k] * ed[k]) * ev[j, k]
        end
        S[i, j] = s
    end
    @inbounds for j in 1:n, i in j+1:n
        v = 0.5 * (S[i, j] + S[j, i])
        S[i, j] = v
        S[j, i] = v
    end
    return S
end

"""
Cyclic Jacobi eigen-decomposition of the symmetric matrix `a` (upper triangle is
destroyed). On return `d` holds the eigenvalues and the columns of `v` the
eigenvectors. Returns `false` if it failed to converge in 50 sweeps.
"""
function jacobi_eig!(a::AbstractMatrix{Float64}, v::AbstractMatrix{Float64}, d::AbstractVector{Float64},
                     b::AbstractVector{Float64}, z::AbstractVector{Float64})
    n = size(a, 1)
    @inbounds begin
        for q in 1:n, p in 1:n
            v[p, q] = p == q ? 1.0 : 0.0
        end
        for p in 1:n
            b[p] = a[p, p]
            d[p] = a[p, p]
            z[p] = 0.0
        end
        for sweep in 1:50
            sm = 0.0
            for p in 1:n-1, q in p+1:n
                sm += abs(a[p, q])
            end
            sm == 0.0 && return true
            tresh = sweep < 4 ? 0.2 * sm / (n * n) : 0.0
            for p in 1:n-1, q in p+1:n
                apq = a[p, q]
                g = 100.0 * abs(apq)
                if sweep > 4 && abs(d[p]) + g == abs(d[p]) && abs(d[q]) + g == abs(d[q])
                    a[p, q] = 0.0
                elseif abs(apq) > tresh
                    h = d[q] - d[p]
                    if abs(h) + g == abs(h)
                        t = apq / h
                    else
                        theta = 0.5 * h / apq
                        t = 1.0 / (abs(theta) + sqrt(1.0 + theta * theta))
                        theta < 0 && (t = -t)
                    end
                    c = 1.0 / sqrt(1 + t * t)
                    s = t * c
                    tau = s / (1.0 + c)
                    h = t * apq
                    z[p] -= h
                    z[q] += h
                    d[p] -= h
                    d[q] += h
                    a[p, q] = 0.0
                    for j in 1:p-1
                        g1 = a[j, p]; h1 = a[j, q]
                        a[j, p] = g1 - s * (h1 + g1 * tau)
                        a[j, q] = h1 + s * (g1 - h1 * tau)
                    end
                    for j in p+1:q-1
                        g1 = a[p, j]; h1 = a[j, q]
                        a[p, j] = g1 - s * (h1 + g1 * tau)
                        a[j, q] = h1 + s * (g1 - h1 * tau)
                    end
                    for j in q+1:n
                        g1 = a[p, j]; h1 = a[q, j]
                        a[p, j] = g1 - s * (h1 + g1 * tau)
                        a[q, j] = h1 + s * (g1 - h1 * tau)
                    end
                    for j in 1:n
                        g1 = v[j, p]; h1 = v[j, q]
                        v[j, p] = g1 - s * (h1 + g1 * tau)
                        v[j, q] = h1 + s * (g1 - h1 * tau)
                    end
                end
            end
            for p in 1:n
                b[p] += z[p]
                d[p] = b[p]
                z[p] = 0.0
            end
        end
    end
    return false
end

symmetrize_local(A) = 0.5 .* (A .+ A')

# ===========================================================================
# Small numeric helpers
# ===========================================================================
function coerce_numeric_local(x::AbstractVector)
    eltype(x) <: Real && return Float64.(collect(x))
    eltype(x) <: Bool && return Float64.(collect(x))
    return Float64[(v isa Real ? Float64(v) : something(tryparse(Float64, string(v)), NaN)) for v in x]
end

function nanmean_local(x)
    x = x[isfinite.(x)]
    return isempty(x) ? NaN : mean(x)
end

function nanstd_local(x)
    x = x[isfinite.(x)]
    return length(x) < 2 ? NaN : std(x)
end

function nanvar_local(x)
    x = x[isfinite.(x)]
    return length(x) < 2 ? NaN : var(x)
end

function nanmean_rows_local(X)
    return [begin
                xi = X[i, :]
                xi = xi[isfinite.(xi)]
                isempty(xi) ? NaN : mean(xi)
            end for i in 1:size(X, 1)]
end

function mvnrnd_local(rng::AbstractRNG, mu::AbstractVector, Sigma::AbstractMatrix)
    S = regularize_cov_local(Sigma)
    C = cholesky(Symmetric(S, :L)).L
    return collect(Float64, mu) .+ C * randn(rng, length(mu))
end

tf_to_yesno_local(tf) = tf ? "yes" : "no"

function arma_is_admissible_local(params::Params, setup::Setup)
    ok = true
    if setup.enforceARStationarity
        ok = ok && ar_is_stationary_local(params.ar)
    end
    if setup.enforceMAInvertibility
        ok = ok && ma_is_invertible_local(params.maCoeffs)
    end
    return ok
end

function ar_is_stationary_local(ar::AbstractVector)
    p = length(ar)
    p == 0 && return true
    all(isfinite, ar) || return false
    p == 1 && return abs(ar[1]) < 0.999
    C = zeros(p, p)
    C[1, :] = ar
    for i in 2:p
        C[i, i-1] = 1
    end
    return maximum(abs, eigvals(C)) < 0.999
end

function ma_is_invertible_local(ma::AbstractVector)
    q = length(ma)
    q == 0 && return true
    all(isfinite, ma) || return false
    q == 1 && return abs(ma[1]) < 0.999
    polyCoef = vcat(reverse(ma), 1.0)          # [fliplr(ma), 1], highest power first
    lead = findfirst(c -> abs(c) > 1e-12, polyCoef)
    lead === nothing && return true
    rootsVal = _roots(polyCoef[lead:end])
    return isempty(rootsVal) || minimum(abs, rootsVal) > 1.001
end

"MATLAB `roots` (companion-matrix eigenvalues) for coefficients, highest power first."
function _roots(c::Vector{Float64})
    nz = findall(!=(0.0), c)
    isempty(nz) && return ComplexF64[]
    trailingZeros = length(c) - nz[end]
    c = c[nz[1]:nz[end]]
    n = length(c) - 1
    r = ComplexF64[]
    if n >= 1
        A = zeros(n, n)
        A[1, :] = -c[2:end] ./ c[1]
        for i in 2:n
            A[i, i-1] = 1
        end
        r = ComplexF64.(eigvals(A))
    end
    return vcat(r, zeros(ComplexF64, trailingZeros))
end

# ===========================================================================
# Per-draw checkpoint/restart (scheduling-independent RNG, atomic save)
# ===========================================================================
"""
    run_saved_rep_local(b, sample, pointEst, opts, rng)

Without `opts.bootstrap.checkpointDir` the replicate draws from `rng` (the serial
stream) or, when `rng === nothing` (parfor), from `draw_rng(opts.seed + b)`.
With a checkpoint folder, draw b always uses `draw_rng(opts.seed + b)` (MATLAB:
`rng(seed,'twister')`) and is stored in `draw_%05d.jls` with fields key, seed, xRow,
vRow, aRow, averageAccelerationRow, pathError.
"""
function run_saved_rep_local(b::Int, sample::SampleT, pointEst::Est, opts, rng)
    bo = opts["bootstrap"]
    ckDir = _getdef(bo, "checkpointDir", nothing)
    if ckDir === nothing || isemptyopt(ckDir)
        r = rng === nothing ? _draw_rng(opts, b) : rng
        return run_parameter_bootstrap_rep_local(sample, pointEst, opts, r)
    end
    ckDir = _str(ckDir)
    seed = _float(opts["seed"]) + b
    key = _str(bo["checkpointKey"])
    file = joinpath(ckDir, @sprintf("draw_%05d.jls", b))
    if isfile(file)
        L = load_checkpoint(file)
        @assert (L["key"] == key && L["seed"] == seed) "Bootstrap checkpoint mismatch."
        return L["xRow"], L["vRow"], L["aRow"], L["averageAccelerationRow"], L["pathError"]
    end
    xRow, vRow, aRow, averageAccelerationRow, pathError =
        run_parameter_bootstrap_rep_local(sample, pointEst, opts, draw_rng(seed))
    save_checkpoint(file, Opts("key" => key, "seed" => seed, "xRow" => xRow, "vRow" => vRow,
        "aRow" => aRow, "averageAccelerationRow" => averageAccelerationRow, "pathError" => pathError))
    return xRow, vRow, aRow, averageAccelerationRow, pathError
end

end # module EstimateMonthlyStateSpace
