"""
    EstimateAnnualStateSpace

Port of `matlab/engines/empirical/estimate_annual_state_space.m`.

Kinematic state-space model for annual observations (dt = 1, free lag basis, no
monthly variance, trailing years). State `[x, v, a, u, e]` with
`y_t = x_t + u_t + W_t * beta`.

Output CSV files (in `opts["outputDir"]`):
`SS_Annual_Table1_Position.csv`, `SS_Annual_Table2_Velocity.csv`,
`SS_Annual_Table3_Acceleration.csv`, plus `SS_Annual_Table_Bootstrap_Output.jls`
(MATLAB: `.mat`) holding `detail` and `opts`.

The typed Kalman filter/smoother helpers in this module are reused by
`BootstrapAnnualStateSpace`; the MATLAB bootstrap file carries a frozen copy of the
same helpers, which was checked to be textually identical.
"""
module EstimateAnnualStateSpace

using ..Compat
using LinearAlgebra, Statistics, Random, DataFrames, Printf

export estimate_annual_state_space

# ===========================================================================
# Typed containers used by the hot loops (built once from the Opts structs)
# ===========================================================================

struct TSetup
    dt::Float64
    T::Int
    K::Int
    era::Vector{Int}
    nEra::Int
    rhoBound::Float64
    maBound::Float64
    estimateRho::Bool
    estimateMA::Bool
    jitter::Float64
    minVariance::Float64
    qLowerBound::Float64
    hasFixedQ::Bool
    fixedQ::Float64
    SigmaXVA::Matrix{Float64}
    numDeltaFree::Int
    stateDim::Int
    H::Vector{Float64}
end

struct TParams
    beta::Vector{Float64}
    rho::Float64
    ma::Float64
    q::Float64
    sig2u::Float64
    delta::Vector{Float64}
end

struct TSample
    y::Vector{Float64}
    W::Matrix{Float64}
    yObserved::Vector{Bool}
    T::Int
end

using LinearAlgebra: BlasInt
using LinearAlgebra.BLAS: @blasfunc
using LinearAlgebra.LAPACK: chklapackerror
using LinearAlgebra: libblastrampoline

"""
Preallocated workspace for LAPACK `dsyevr` (all eigenpairs, upper triangle,
abstol = -1), i.e. exactly the routine behind `eigen(Symmetric(S))`, without the
per-call workspace query and allocations. Used in the hot Kalman-filter loop.
"""
struct SymEigWS
    n::Int
    A::Matrix{Float64}
    w::Vector{Float64}
    Z::Matrix{Float64}
    isuppz::Vector{BlasInt}
    work::Vector{Float64}
    iwork::Vector{BlasInt}
    m::Base.RefValue{BlasInt}
    info::Base.RefValue{BlasInt}
end

function SymEigWS(n::Int)
    ws = SymEigWS(n, zeros(n, n), zeros(n), zeros(n, n), zeros(BlasInt, 2n), zeros(1), zeros(BlasInt, 1),
                  Ref{BlasInt}(0), Ref{BlasInt}(0))
    _syevr!(ws, BlasInt(-1), BlasInt(-1))            # workspace query
    lwork = BlasInt(real(ws.work[1])); liwork = ws.iwork[1]
    resize!(ws.work, lwork); resize!(ws.iwork, liwork)
    return ws
end

function _syevr!(ws::SymEigWS, lwork::BlasInt, liwork::BlasInt)
    n = ws.n
    ccall((@blasfunc(dsyevr_), libblastrampoline), Cvoid,
          (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{BlasInt},
           Ptr{Float64}, Ref{BlasInt}, Ref{Float64}, Ref{Float64},
           Ref{BlasInt}, Ref{BlasInt}, Ref{Float64}, Ptr{BlasInt},
           Ptr{Float64}, Ptr{Float64}, Ref{BlasInt}, Ptr{BlasInt},
           Ptr{Float64}, Ref{BlasInt}, Ptr{BlasInt}, Ref{BlasInt},
           Ref{BlasInt}, Clong, Clong, Clong),
          'V', 'A', 'U', n, ws.A, max(1, n), 0.0, 0.0, 0, 0, -1.0, ws.m,
          ws.w, ws.Z, max(1, n), ws.isuppz, ws.work, lwork, ws.iwork, liwork, ws.info, 1, 1, 1)
    chklapackerror(ws.info[])
    return ws
end

"Eigen-decompose symmetric `S` (upper triangle) into `ws.w`, `ws.Z`; `S` is untouched."
function symeig!(ws::SymEigWS, S::Matrix{Float64})
    copyto!(ws.A, S)
    _syevr!(ws, BlasInt(length(ws.work)), BlasInt(length(ws.iwork)))
    ws.m[] == ws.n || error("dsyevr returned $(ws.m[]) of $(ws.n) eigenvalues.")
    return ws
end

"Filter output and scratch buffers (MATLAB `filt` struct, plus workspace)."
struct FilterWS
    aPred::Matrix{Float64}
    PPred::Array{Float64,3}
    aFilt::Matrix{Float64}
    PFilt::Array{Float64,3}
    v::Vector{Float64}
    F::Vector{Float64}
    K::Matrix{Float64}
    vStd::Vector{Float64}
    a0::Vector{Float64}
    P0::Matrix{Float64}
    # scratch
    Fm::Matrix{Float64}
    Q::Matrix{Float64}
    aP::Vector{Float64}
    PP::Matrix{Float64}
    aF::Vector{Float64}
    PF::Matrix{Float64}
    Kt::Vector{Float64}
    tmp::Matrix{Float64}
    tmp2::Matrix{Float64}
    eig::SymEigWS
end

function FilterWS(m::Int, T::Int)
    FilterWS(fill(NaN, m, T), fill(NaN, m, m, T), fill(NaN, m, T), fill(NaN, m, m, T),
             fill(NaN, T), fill(NaN, T), fill(NaN, m, T), fill(NaN, T),
             zeros(m), zeros(m, m),
             zeros(m, m), zeros(m, m), zeros(m), zeros(m, m), zeros(m), zeros(m, m), zeros(m),
             zeros(m, m), zeros(m, m), SymEigWS(m))
end

_bool(x) = x isa AbstractArray ? Bool(first(x)) : Bool(x)
_f(x) = Float64(scalar(x))

"Typed view of a MATLAB `setup` struct (Opts)."
function tsetup(s::AbstractDict)
    fq = s["fixedQ"]
    hasFixed = !isemptyopt(fq)
    return TSetup(_f(s["dt"]), Int(_f(s["T"])), Int(_f(s["K"])), Int[Int(round(e)) for e in numvec(s["era"])],
                  Int(_f(s["nEra"])), _f(s["rhoBound"]), _f(s["maBound"]), _bool(s["estimateRho"]),
                  _bool(s["estimateMA"]), _f(s["jitter"]), _f(s["minVariance"]), _f(s["qLowerBound"]),
                  hasFixed, hasFixed ? _f(fq) : NaN, Matrix{Float64}(s["SigmaXVA"]),
                  Int(_f(s["numDeltaFree"])), Int(_f(s["stateDim"])), numvec(s["H"]))
end

"Typed view of a MATLAB `sample` struct (Opts)."
function tsample(s::AbstractDict)
    W = s["W"]
    Wm = W isa AbstractMatrix ? Matrix{Float64}(W) : reshape(Float64.(collect(W)), :, 1)
    return TSample(numvec(s["y"]), Wm, Bool[Bool(b) for b in vec(s["yObserved"])], Int(_f(s["T"])))
end

params_opts(p::TParams) = Opts("beta" => copy(p.beta), "rho" => p.rho, "ma" => p.ma, "q" => p.q,
                               "sig2u" => p.sig2u, "delta" => (length(p.delta) == 1 ? p.delta[1] : copy(p.delta)))

function tparams(p::AbstractDict)
    return TParams(numvec(p["beta"]), _f(p["rho"]), _f(p["ma"]), _f(p["q"]), _f(p["sig2u"]), numvec(p["delta"]))
end

# ===========================================================================
# Main entry point
# ===========================================================================

"""
    estimate_annual_state_space(dataFile, userOpts=Opts()) -> Opts

Fields of the result: `options`, `positionTable`, `velocityTable`,
`accelerationTable` (DataFrames) and `detail[<dataset>]` with `sample`,
`pointEstimate`, `pointEstimandsRaw`, `pointEstimandsScaled`, `bootstrap`.
"""
function estimate_annual_state_space(dataFile::AbstractString, userOpts=Opts())
    @assert !isempty(dataFile) "Provide the path to the analysis panel."
    opts = default_options_local()
    opts = merge_opts(opts, userOpts)

    isfile(dataFile) || error("Data file not found: $dataFile")
    mkpath_if(String(opts["outputDir"]))

    # rng(opts.seed,'twister'): one serial stream for the in-estimator bootstrap.
    rng = draw_rng(_f(opts["seed"]))
    # parpool management dropped in the Julia port.

    raw = readtable(dataFile)
    data = prepare_data_local(raw, opts)

    datasets = cellstr(opts["datasets"])
    nD = length(datasets)
    posRows = Vector{Opts}(undef, nD)
    velRows = Vector{Opts}(undef, nD)
    accRows = Vector{Opts}(undef, nD)
    detail = Opts()
    bo = opts["bootstrap"]
    B = Int(_f(bo["B"]))
    ciAlpha = _f(bo["ciAlpha"])
    trailingYears = Int(_f(opts["trailingYears"]))

    log_printf("\nEstimating annual state-space estimates (%s; B = %d)\n", join(datasets, ", "), B)

    for j in 1:nD
        datasetName = datasets[j]
        sample = build_sample_local(data, datasetName, opts)
        log_printf("Dataset %s: %d-%d, T = %d, observed y = %d\n", datasetName, Int(sample["t"][1]),
                   Int(sample["t"][end]), sample["T"], count(sample["yObserved"]), )

        pointEst = estimate_individual_model_local(sample, opts["stateSpace"], nothing)
        pointStates = pointEst["smoother"]["alphaSmooth"][1:3, :]
        pointStatsRaw = make_estimands_local(pointStates, trailingYears)
        pointStats = scale_estimands_local(pointStatsRaw)

        boot = run_bootstrap_local(sample, pointEst, opts, rng)

        posRows[j] = make_table_row_local(datasetName, pointStats["x"], boot["position"])
        velRows[j] = make_table_row_local(datasetName, pointStats["v"], boot["velocity"])
        accRows[j] = make_table_row_local(datasetName, pointStats["a"], boot["acceleration"])

        detail[datasetName] = Opts("sample" => sample["meta"], "pointEstimate" => pointEst,
                                   "pointEstimandsRaw" => pointStatsRaw, "pointEstimandsScaled" => pointStats,
                                   "bootstrap" => boot)

        log_printf("  x(T) = %.4f, v(T) = %.4f degC/decade, a(T) = %.4f degC/decade^2\n",
                   pointStats["x"]["endpoint"], pointStats["v"]["endpoint"], pointStats["a"]["endpoint"])
        if B > 0
            log_printf("  %.0f%% CI a(T): [%.4f, %.4f]\n", 100 * (1 - ciAlpha),
                       boot["acceleration"]["endpoint_ci_low"], boot["acceleration"]["endpoint_ci_high"])
        end
    end

    posTable = rows_to_table_local(posRows)
    velTable = rows_to_table_local(velRows)
    accTable = rows_to_table_local(accRows)

    outDir = String(opts["outputDir"])
    writetable(posTable, joinpath(outDir, "SS_Annual_Table1_Position.csv"))
    writetable(velTable, joinpath(outDir, "SS_Annual_Table2_Velocity.csv"))
    writetable(accTable, joinpath(outDir, "SS_Annual_Table3_Acceleration.csv"))
    save_checkpoint(joinpath(outDir, "SS_Annual_Table_Bootstrap_Output.jls"), Opts("detail" => detail, "opts" => opts))

    return Opts("options" => opts, "positionTable" => posTable, "velocityTable" => velTable,
                "accelerationTable" => accTable, "detail" => detail)
end

function rows_to_table_local(rows::Vector{Opts})
    cols = ["Dataset", "Endpoint_Est", "Endpoint_CI_Low", "Endpoint_CI_High", "Endpoint_P",
            "TrailingN_Est", "TrailingN_CI_Low", "TrailingN_CI_High", "TrailingN_P"]
    df = DataFrame()
    df[!, "Dataset"] = String[r["Dataset"] for r in rows]
    for c in cols[2:end]
        df[!, c] = Float64[r[c] for r in rows]
    end
    return df
end

# ===========================================================================
function default_options_local()
    return Opts(
        "seed" => 12345,
        "outputDir" => joinpath(pwd(), "results_annual_state_space"),
        "datasets" => ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"],
        "rebaseData" => true,
        "trailingYears" => 5,
        "covariates" => Opts("names" => ["NINO34", "volc2", "ssn"], "standardize" => true,
                             "maxLags" => [0.0, 0.0, 0.0]),
        "stateSpace" => Opts(
            "dt" => 1.0, "rhoBound" => 0.995, "maBound" => 0.995,
            "errorModel" => "ARMA11",          # 'ARMA11', 'AR1', or 'IID'
            "useMonthlyVariance" => false, "varianceBreakYears" => Float64[],
            "jitter" => 1e-8, "minVariance" => 1e-10, "qLowerBound" => 0.0,
            "fixedQ" => Float64[],             # optional fixed diffusion variance sigma^2
            "optimizerMaxIter" => 600, "optimizerTol" => 1e-6, "verbose" => false),
        "bootstrap" => Opts(
            "B" => 499, "includeParameterUncertainty" => true, "drawInitialState" => true,
            "startAtOriginalTheta" => true, "ciAlpha" => 0.05, "maxRefitTries" => 2,
            "useParallel" => false, "nWorkers" => Float64[]))
end

# ===========================================================================
# In-estimator bootstrap (used only when opts.bootstrap.B > 0)
# ===========================================================================
function run_bootstrap_local(sample, pointEst, opts, rng)
    bo = opts["bootstrap"]
    B = Int(_f(bo["B"]))
    ciAlpha = _f(bo["ciAlpha"])
    if B <= 0
        return summarize_bootstrap_local(zeros(0, 0), zeros(0, 0), zeros(0, 0), ciAlpha)
    end
    useParallel = _bool(bo["useParallel"])
    nWorkers = isemptyopt(bo["nWorkers"]) ? Threads.nthreads() : Int(_f(bo["nWorkers"]))
    seed = Int(round(_f(opts["seed"])))
    log_printf("  Bootstrapping (%d reps%s%s) ...\n", B,
               _bool(bo["includeParameterUncertainty"]) ? ", re-estimating parameters" :
               ", fixed parameters via simulation smoother", useParallel ? ", parallel" : "")

    if !_bool(bo["includeParameterUncertainty"])
        repsX, repsV, repsA = run_conditional_uncertainty_local(pointEst["thetaHat"], sample, pointEst["setup"],
                                                                opts, rng)
        return summarize_bootstrap_local(repsX, repsV, repsA, ciAlpha)
    end

    repsX = fill(NaN, B, 2); repsV = fill(NaN, B, 2); repsA = fill(NaN, B, 2)
    if useParallel
        # MATLAB parfor draws from unseeded worker streams; here draw b owns
        # stream draw_rng(opts.seed + b) so results do not depend on threads.
        res = parallel_map(b -> run_parameter_bootstrap_rep_local(sample, pointEst, opts, draw_rng(seed + b)),
                           1:B; nworkers=nWorkers)
        for b in 1:B
            repsX[b, :] .= res[b][1]; repsV[b, :] .= res[b][2]; repsA[b, :] .= res[b][3]
        end
    else
        for b in 1:B
            log_printf("    %d / %d\n", b, B)
            xRow, vRow, aRow = run_parameter_bootstrap_rep_local(sample, pointEst, opts, rng)
            repsX[b, :] .= xRow; repsV[b, :] .= vRow; repsA[b, :] .= aRow
        end
    end
    keep(R) = R[vec(all(isfinite.(R); dims=2)), :]
    return summarize_bootstrap_local(keep(repsX), keep(repsV), keep(repsA), ciAlpha)
end

function run_conditional_uncertainty_local(thetaHat, sample, setup, opts, rng)
    bo = opts["bootstrap"]
    B = Int(_f(bo["B"]))
    trailingYears = Int(_f(opts["trailingYears"]))
    ts = tsetup(setup); smp = tsample(sample)
    ws = FilterWS(ts.stateDim, smp.T)
    params = negloglik_core!(ws, numvec(thetaHat), smp, ts, true)[2]
    F = state_transition_local(params, ts)
    alphaSmooth, PSmooth = rts_smoother_core(ws, F)

    repsX = fill(NaN, B, 2); repsV = fill(NaN, B, 2); repsA = fill(NaN, B, 2)
    function one(r)
        alphaDraw = simulation_smoother_draw_core(ws.aFilt, ws.PFilt, ws.aPred, ws.PPred, alphaSmooth, PSmooth, F, r)
        s = scale_estimands_local(make_estimands_local(alphaDraw[1:3, :], trailingYears))
        return ([s["x"]["endpoint"], s["x"]["trailingN"]], [s["v"]["endpoint"], s["v"]["trailingN"]],
                [s["a"]["endpoint"], s["a"]["trailingN"]])
    end
    if _bool(bo["useParallel"])
        seed = Int(round(_f(opts["seed"])))
        nWorkers = isemptyopt(bo["nWorkers"]) ? Threads.nthreads() : Int(_f(bo["nWorkers"]))
        # per-draw streams draw_rng(opts.seed + b) replace unseeded parfor streams
        res = parallel_map(b -> one(draw_rng(seed + b)), 1:B; nworkers=nWorkers)
        for b in 1:B
            repsX[b, :] .= res[b][1]; repsV[b, :] .= res[b][2]; repsA[b, :] .= res[b][3]
        end
    else
        for b in 1:B
            if mod(b, max(1, round(Int, B / 10))) == 0 || b == 1 || b == B
                log_printf("    %d / %d\n", b, B)
            end
            x, v, a = one(rng)
            repsX[b, :] .= x; repsV[b, :] .= v; repsA[b, :] .= a
        end
    end
    return repsX, repsV, repsA
end

function simulate_bootstrap_sample_local(sample, pointEst, opts, rng)
    setup = pointEst["setup"]
    ts = tsetup(setup)
    params = tparams(pointEst["paramsHat"])
    F = state_transition_local(params, ts)
    H = ts.H
    smp = tsample(sample)
    T = smp.T
    m = ts.stateDim
    alpha = fill(NaN, m, T)
    y = fill(NaN, T)
    a1 = pointEst["smoother"]["alphaSmooth"][:, 1]
    P1 = regularize_cov_local(pointEst["smoother"]["PSmooth"][:, :, 1])
    if _bool(opts["bootstrap"]["drawInitialState"])
        alpha[:, 1] = mvnrnd_local(a1, P1, rng)
    else
        alpha[:, 1] = a1
    end
    if smp.yObserved[1]
        y[1] = dot(H, alpha[:, 1]) + dot(smp.W[1, :], params.beta)
    end
    for t in 2:T
        shock = draw_state_noise_local(params, ts, t, rng)
        alpha[:, t] = F * alpha[:, t-1] + shock
        if smp.yObserved[t]
            y[t] = dot(H, alpha[:, t]) + dot(smp.W[t, :], params.beta)
        end
    end
    bsSample = copy(sample)
    bsSample["y"] = y
    bsSample["yObserved"] = .!isnan.(y)
    return bsSample
end

"MATLAB `draw_state_noise_local`: 3 normals for (x,v,a), then one for u."
function draw_state_noise_local(params::TParams, setup::TSetup, t::Int, rng)
    qxva = params.q .* setup.SigmaXVA
    xvaShock = mvnrnd_local(zeros(3), qxva, rng)
    scale = 1.0
    if length(params.delta) >= setup.era[t]
        scale *= exp(params.delta[setup.era[t]])
    end
    Rt = max(params.sig2u * scale, setup.minVariance)
    uShock = sqrt(Rt) * randn(rng)
    return [xvaShock; uShock; uShock]
end

function evaluate_given_theta_local(sample, stateOpts, thetaHat)
    setup = build_setup_local(sample, stateOpts)
    ts = tsetup(setup); smp = tsample(sample)
    ws = FilterWS(ts.stateDim, smp.T)
    _, params = negloglik_core!(ws, numvec(thetaHat), smp, ts, true)
    F = state_transition_local(params, ts)
    alphaSmooth, PSmooth = rts_smoother_core(ws, F)
    return Opts("thetaHat" => thetaHat, "logLik" => NaN, "exitflag" => NaN, "optimizerOutput" => Opts(),
                "filter" => filter_opts(ws), "pred" => Opts("a0" => copy(ws.a0), "P0" => copy(ws.P0)),
                "smoother" => Opts("alphaSmooth" => alphaSmooth, "PSmooth" => PSmooth),
                "paramsHat" => params_opts(params), "setup" => setup)
end

"Simulation-smoother draw from Opts `filt`/`sm` (MATLAB `simulation_smoother_draw_local`)."
function simulation_smoother_draw_local(filt::AbstractDict, sm::AbstractDict, F::AbstractMatrix, rng)
    return simulation_smoother_draw_core(filt["aFilt"], filt["PFilt"], filt["aPred"], filt["PPred"],
                                         sm["alphaSmooth"], sm["PSmooth"], Matrix{Float64}(F), rng)
end

function simulation_smoother_draw_core(aFilt::Matrix{Float64}, PFilt::Array{Float64,3}, aPred::Matrix{Float64},
                                       PPred::Array{Float64,3}, alphaSmooth::Matrix{Float64},
                                       PSmooth::Array{Float64,3}, F::Matrix{Float64}, rng)
    m, T = size(aFilt)
    alphaDraw = fill(NaN, m, T)
    alphaDraw[:, T] = mvnrnd_local(alphaSmooth[:, T], PSmooth[:, :, T], rng)
    for t in T-1:-1:1
        Ptt = regularize_cov_local(PFilt[:, :, t])
        Ptpred = regularize_cov_local(PPred[:, :, t+1])
        Jt = mrdivide_local(Ptt * F', Ptpred)
        mt = aFilt[:, t] + Jt * (alphaDraw[:, t+1] - aPred[:, t+1])
        Ct = Ptt - Jt * Ptpred * Jt'
        Ct = regularize_cov_local(Ct)
        alphaDraw[:, t] = mvnrnd_local(mt, Ct, rng)
    end
    return alphaDraw
end

function run_parameter_bootstrap_rep_local(sample, pointEst, opts, rng)
    xRow = [NaN, NaN]; vRow = [NaN, NaN]; aRow = [NaN, NaN]
    bo = opts["bootstrap"]
    success = false
    thetaStart = pointEst["thetaHat"]
    thetaStar = Float64[]
    for tryNum in 1:Int(_f(bo["maxRefitTries"]))
        bsSample = simulate_bootstrap_sample_local(sample, pointEst, opts, rng)
        try
            thetaStartUse = _bool(bo["startAtOriginalTheta"]) ? thetaStart : nothing
            bsEst = estimate_individual_model_local(bsSample, opts["stateSpace"], thetaStartUse)
            thetaStar = bsEst["thetaHat"]
            success = all(isfinite, thetaStar)
            success && break
        catch
            success = false
        end
    end
    success || return xRow, vRow, aRow
    try
        condEst = evaluate_given_theta_local(sample, opts["stateSpace"], thetaStar)
        F = state_transition_local(tparams(condEst["paramsHat"]), tsetup(condEst["setup"]))
        alphaDraw = simulation_smoother_draw_local(condEst["filter"], condEst["smoother"], F, rng)
        s = scale_estimands_local(make_estimands_local(alphaDraw[1:3, :], Int(_f(opts["trailingYears"]))))
        xRow = [s["x"]["endpoint"], s["x"]["trailingN"]]
        vRow = [s["v"]["endpoint"], s["v"]["trailingN"]]
        aRow = [s["a"]["endpoint"], s["a"]["trailingN"]]
    catch
        # leave NaN rows
    end
    return xRow, vRow, aRow
end

function summarize_bootstrap_local(repsX, repsV, repsA, alpha)
    return Opts("position" => summarize_two_stats_local(repsX, alpha),
                "velocity" => summarize_two_stats_local(repsV, alpha),
                "acceleration" => summarize_two_stats_local(repsA, alpha),
                "replicates" => Opts("position" => repsX, "velocity" => repsV, "acceleration" => repsA))
end

function summarize_two_stats_local(X, alpha)
    empty = Opts("endpoint_ci_low" => NaN, "endpoint_ci_high" => NaN, "endpoint_p" => NaN,
                 "trailingN_ci_low" => NaN, "trailingN_ci_high" => NaN, "trailingN_p" => NaN)
    isempty(X) && return empty
    X = X[vec(all(isfinite.(X); dims=2)), :]
    isempty(X) && return empty
    lo = 100 * (alpha / 2)
    hi = 100 * (1 - alpha / 2)
    endpoint = X[:, 1]
    trailing = X[:, 2]
    return Opts("endpoint_ci_low" => prctile(endpoint, lo), "endpoint_ci_high" => prctile(endpoint, hi),
                "endpoint_p" => empirical_one_sided_p_local(endpoint, 0.0),
                "trailingN_ci_low" => prctile(trailing, lo), "trailingN_ci_high" => prctile(trailing, hi),
                "trailingN_p" => empirical_one_sided_p_local(trailing, 0.0))
end

function empirical_one_sided_p_local(x, nullValue)
    x = x[isfinite.(x)]
    isempty(x) && return NaN
    return (1 + count(<=(nullValue), x)) / (length(x) + 1)
end

function make_table_row_local(datasetName, pointObj, bootObj)
    return Opts("Dataset" => String(datasetName),
                "Endpoint_Est" => pointObj["endpoint"], "Endpoint_CI_Low" => bootObj["endpoint_ci_low"],
                "Endpoint_CI_High" => bootObj["endpoint_ci_high"], "Endpoint_P" => bootObj["endpoint_p"],
                "TrailingN_Est" => pointObj["trailingN"], "TrailingN_CI_Low" => bootObj["trailingN_ci_low"],
                "TrailingN_CI_High" => bootObj["trailingN_ci_high"], "TrailingN_P" => bootObj["trailingN_p"])
end

function scale_estimands_local(raw)
    return Opts("x" => Opts("endpoint" => raw["x_T"], "trailingN" => raw["x_bar"]),
                "v" => Opts("endpoint" => 10 * raw["v_T"], "trailingN" => 10 * raw["v_bar"]),
                "a" => Opts("endpoint" => 100 * raw["a_T"], "trailingN" => 100 * raw["a_bar"]))
end

function make_estimands_local(alphaPath::AbstractMatrix, trailingYears::Integer)
    x = alphaPath[1, :]; v = alphaPath[2, :]; a = alphaPath[3, :]
    n = size(alphaPath, 2)
    L = min(trailingYears, n)
    idx = (n - L + 1):n
    return Opts("x_T" => x[end], "x_bar" => mean(x[idx]), "v_T" => v[end], "v_bar" => mean(v[idx]),
                "a_T" => a[end], "a_bar" => mean(a[idx]))
end

# ===========================================================================
# Data preparation
# ===========================================================================
function prepare_data_local(raw::DataFrame, opts)
    datasets = cellstr(opts["datasets"])
    covNames = cellstr(opts["covariates"]["names"])
    requiredCols = vcat(["year"], datasets, covNames)
    for c in requiredCols
        c in names(raw) || error("Missing required column in CSV: $c")
    end
    data = Opts()
    data["t"] = coerce_numeric_local(raw[!, "year"])
    data["n"] = length(data["t"])
    data["calendarYear"] = data["t"]
    temp = Opts()
    for nm in datasets
        temp[nm] = coerce_numeric_local(raw[!, nm])
    end
    if _bool(opts["rebaseData"])
        temp = rebase_temperature_local(temp, data["t"])
    end
    data["temp"] = temp
    cov = Opts()
    for nm in covNames
        x = coerce_numeric_local(raw[!, nm])
        if _bool(opts["covariates"]["standardize"])
            mu = nanmean_local(x)
            sd = nanstd_local(x)
            (isfinite(sd) && sd > 0) || error("Covariate $nm has zero or undefined standard deviation.")
            cov[nm] = (x .- mu) ./ sd
        else
            cov[nm] = x
        end
    end
    data["covariates"] = cov
    return data
end

"NASA/NOAA/HadCRU/Berk: mean over 1850-1900; ERA5 shifted to the mean-of-four over 1981-2010."
function rebase_temperature_local(temp, t)
    mainFour = ["NASA", "NOAA", "HadCRU", "Berk"]
    mask1850 = (t .>= 1850) .& (t .<= 1900)
    for nm in mainFour
        if haskey(temp, nm)
            mu = nanmean_local(temp[nm][mask1850])
            temp[nm] = temp[nm] .- mu
        end
    end
    if haskey(temp, "ERA5")
        mask8110 = (t .>= 1981) .& (t .<= 2010)
        X = fill(NaN, count(mask8110), length(mainFour))
        for (i, nm) in enumerate(mainFour)
            haskey(temp, nm) && (X[:, i] = temp[nm][mask8110])
        end
        mu4 = nanmean_local(nanmean_rows_local(X))
        muE = nanmean_local(temp["ERA5"][mask8110])
        temp["ERA5"] = temp["ERA5"] .+ (mu4 - muE)
    end
    return temp
end

function build_sample_local(data, datasetName, opts)
    covNames = cellstr(opts["covariates"]["names"])
    lagBasis = build_lag_basis_local(data["covariates"], covNames, numvec(opts["covariates"]["maxLags"]))
    yFull = data["temp"][datasetName]
    validW = vec(all(isfinite.(lagBasis["W"]); dims=2))
    obsY = .!isnan.(yFull)
    idx = findall(validW .& obsY)
    isempty(idx) && error("No valid observations for $datasetName after building lag basis.")
    startIdx, endIdx = idx[1], idx[end]
    use = falses(length(yFull))
    use[startIdx:endIdx] = validW[startIdx:endIdx]

    sample = Opts()
    sample["name"] = String(datasetName)
    sample["y"] = yFull[use]
    sample["W"] = lagBasis["W"][use, :]
    sample["WNames"] = lagBasis["WNames"]
    sample["t"] = data["t"][use]
    sample["era"] = make_era_index_local(data["calendarYear"][use], opts["stateSpace"]["varianceBreakYears"])
    sample["yObserved"] = Vector{Bool}(.!isnan.(sample["y"]))
    sample["T"] = length(sample["y"])
    sample["lagInfo"] = lagBasis
    sample["meta"] = Opts("dataset" => String(datasetName), "startYear" => sample["t"][1],
                          "endYear" => sample["t"][end], "T" => sample["T"],
                          "observedY" => count(sample["yObserved"]),
                          "internalMissingY" => count(!, sample["yObserved"]), "WNames" => sample["WNames"])
    return sample
end

"Free lag basis: for each covariate with maxLag L, columns lag 0..L (no polynomial basis)."
function build_lag_basis_local(covStruct, covNames, maxLags)
    nCov = length(covNames)
    n = length(covStruct[covNames[1]])
    Ls = Int.(round.(maxLags))
    K = sum(Ls .+ 1)
    W = fill(NaN, n, K)
    WNames = Vector{String}(undef, K)
    coeffInfo = Vector{Opts}(undef, nCov)
    k = 0
    for i in 1:nCov
        x = covStruct[covNames[i]]
        L = Ls[i]
        coeffInfo[i] = Opts("covariate" => covNames[i], "maxLag" => L, "lagIndices" => collect(0.0:L))
        for lag in 0:L
            col = fill(NaN, n)
            for t in (L+1):n
                val = x[t-lag]
                isfinite(val) && (col[t] = val)
            end
            k += 1
            W[:, k] = col
            WNames[k] = @sprintf("%s_lag%d", covNames[i], lag)
        end
    end
    return Opts("W" => W, "WNames" => WNames, "coeffInfo" => coeffInfo)
end

function make_era_index_local(calendarYear, breakYears)
    isemptyopt(breakYears) && return ones(length(calendarYear))
    breaks = sort(unique(round.(numvec(breakYears))))
    era = ones(length(calendarYear))
    for (i, b) in enumerate(breaks)
        era[calendarYear .>= b] .= i + 1
    end
    return era
end

# ===========================================================================
# Estimation
# ===========================================================================
function estimate_individual_model_local(sample, stateOpts, thetaStart)
    setup = build_setup_local(sample, stateOpts)
    ts = tsetup(setup)
    smp = tsample(sample)
    if thetaStart === nothing || isemptyopt(thetaStart)
        thetaStart = initial_theta_local(smp, ts)
    end
    thetaHat, logLik, exitflag, out = optimize_local(numvec(thetaStart), smp, ts, stateOpts)
    ws = FilterWS(ts.stateDim, smp.T)
    _, params = negloglik_core!(ws, thetaHat, smp, ts, true)
    F = state_transition_local(params, ts)
    alphaSmooth, PSmooth = rts_smoother_core(ws, F)
    return Opts("thetaHat" => thetaHat, "logLik" => logLik, "exitflag" => exitflag, "optimizerOutput" => out,
                "filter" => filter_opts(ws), "smoother" => Opts("alphaSmooth" => alphaSmooth, "PSmooth" => PSmooth),
                "paramsHat" => params_opts(params), "setup" => setup)
end

filter_opts(ws::FilterWS) = Opts("aPred" => copy(ws.aPred), "PPred" => copy(ws.PPred), "aFilt" => copy(ws.aFilt),
                                 "PFilt" => copy(ws.PFilt), "v" => copy(ws.v), "F" => copy(ws.F),
                                 "K" => copy(ws.K), "vStd" => copy(ws.vStd))

function build_setup_local(sample, o)
    setup = Opts()
    dt = _f(o["dt"])
    setup["dt"] = dt
    setup["T"] = Int(_f(sample["T"]))
    W = sample["W"]
    setup["K"] = size(W, 2)
    setup["era"] = numvec(sample["era"])
    setup["nEra"] = maximum(setup["era"])
    setup["rhoBound"] = _f(o["rhoBound"])
    setup["maBound"] = _f(o["maBound"])
    em = uppercase(String(o["errorModel"]))
    em in ("ARMA11", "AR1", "IID") ||
        error("Unsupported stateSpace.errorModel: $(o["errorModel"]). Use ARMA11, AR1, or IID.")
    setup["errorModel"] = em
    setup["estimateRho"] = em != "IID"
    setup["estimateMA"] = em == "ARMA11"
    setup["jitter"] = _f(o["jitter"])
    setup["minVariance"] = _f(o["minVariance"])
    setup["qLowerBound"] = _f(o["qLowerBound"])
    fq = o["fixedQ"]
    if isemptyopt(fq)
        setup["fixedQ"] = Float64[]
    else
        (length(fq) == 1 || fq isa Number) || error("fixedQ must be a scalar.")
        q = _f(fq)
        (isfinite(q) && q >= 0) || error("fixedQ must be real, finite and nonnegative.")
        setup["fixedQ"] = q
    end
    setup["SigmaXVA"] = [dt^5/20 dt^4/8 dt^3/6;
                         dt^4/8  dt^3/3 dt^2/2;
                         dt^3/6  dt^2/2 dt]
    setup["numGammaFree"] = 0
    setup["numDeltaFree"] = max(Int(setup["nEra"]) - 1, 0)
    setup["stateDim"] = 5
    setup["H"] = [1.0, 0.0, 0.0, 1.0, 0.0]
    return setup
end

function initial_theta_local(smp::TSample, setup::TSetup)
    obs = smp.yObserved
    y = smp.y[obs]
    W = smp.W[obs, :]
    beta0 = W \ y
    u = y - W * beta0
    rho0 = 0.5
    if length(u) > 2
        c = cor(u[2:end], u[1:end-1])
        isfinite(c) && (rho0 = max(min(c, 0.9), -0.9))
    end
    q0 = max(1e-8, 1e-4 * nanvar_local(u))
    sig2u0 = max(1e-6, 0.25 * nanvar_local(u))
    delta0 = zeros(setup.numDeltaFree)
    theta0 = copy(vec(beta0))
    setup.estimateRho && push!(theta0, atanh(rho0 / setup.rhoBound))
    setup.estimateMA && push!(theta0, atanh(0.1 / setup.maBound))
    setup.hasFixedQ || push!(theta0, log(max(q0, 1e-10)))
    push!(theta0, log(max(sig2u0, 1e-10)))
    append!(theta0, delta0)
    return theta0
end

"MATLAB fminunc quasi-Newton (Compat.fminunc stands in; see report for differences)."
function optimize_local(theta0::Vector{Float64}, smp::TSample, setup::TSetup, o)
    ws = FilterWS(setup.stateDim, smp.T)
    obj = th -> negloglik_core!(ws, th, smp, setup, false)[1]
    thetaHat, fval, exitflag, out, _, _ = fminunc(obj, theta0; MaxIterations=Int(_f(o["optimizerMaxIter"])),
                                                  MaxFunctionEvaluations=50000,
                                                  OptimalityTolerance=_f(o["optimizerTol"]), StepTolerance=1e-10)
    return collect(thetaHat), -fval, exitflag, out
end

"Opts-level wrapper with the MATLAB signature: returns `(nll, filt, pred, params)` as Opts."
function negloglik_local(thetaRaw, sample, setup, opts, onlyNll::Bool=false)
    ts = setup isa TSetup ? setup : tsetup(setup)
    smp = sample isa TSample ? sample : tsample(sample)
    ws = FilterWS(ts.stateDim, smp.T)
    nll, params = negloglik_core!(ws, numvec(thetaRaw), smp, ts, !onlyNll)
    onlyNll && return nll, nothing, nothing, params_opts(params)
    return nll, filter_opts(ws), Opts("a0" => copy(ws.a0), "P0" => copy(ws.P0)), params_opts(params)
end

function unpack_params_local(thetaRaw::AbstractVector{<:Real}, setup::TSetup)
    K = setup.K
    beta = Float64[thetaRaw[i] for i in 1:K]
    k = K
    rho = 0.0
    if setup.estimateRho
        rho = setup.rhoBound * tanh(thetaRaw[k+1]); k += 1
    end
    ma = 0.0
    if setup.estimateMA
        ma = setup.maBound * tanh(thetaRaw[k+1]); k += 1
    end
    if setup.hasFixedQ
        q = setup.fixedQ
    elseif setup.qLowerBound > 0
        q = setup.qLowerBound + exp(thetaRaw[k+1]); k += 1
    else
        q = exp(thetaRaw[k+1]); k += 1
    end
    sig2u = exp(thetaRaw[k+1]); k += 1
    nDelta = setup.numDeltaFree
    delta = nDelta > 0 ? vcat(0.0, Float64[thetaRaw[k+i] for i in 1:nDelta]) : [0.0]
    return TParams(beta, rho, ma, q, sig2u, delta)
end

function state_transition_local(params::TParams, setup::TSetup)
    dt = setup.dt
    return [1.0 dt 0.5*dt^2 0.0 0.0;
            0.0 1.0 dt 0.0 0.0;
            0.0 0.0 1.0 0.0 0.0;
            0.0 0.0 0.0 params.rho params.ma;
            0.0 0.0 0.0 0.0 0.0]
end

"Fill `Q` with the state noise covariance at time t (MATLAB `state_noise_local`)."
function state_noise_local!(Q::Matrix{Float64}, params::TParams, setup::TSetup, t::Int)
    fill!(Q, 0.0)
    q = params.q
    @inbounds for j in 1:3, i in 1:3
        Q[i, j] = q * setup.SigmaXVA[i, j]
    end
    scale = 1.0
    e = setup.era[t]
    if length(params.delta) >= e
        scale *= exp(params.delta[e])
    end
    Rt = max(params.sig2u * scale, setup.minVariance)
    @inbounds Q[4, 4] = Rt; Q[4, 5] = Rt; Q[5, 4] = Rt; Q[5, 5] = Rt
    symmetrize_local!(Q)
    return Q
end

"""
    negloglik_core!(ws, thetaRaw, smp, setup, store) -> (nll, params)

Type-stable Kalman filter (MATLAB `negloglik_local`). When `store` is true the filter
arrays in `ws` are (re)filled; otherwise only the likelihood is computed.
"""
function negloglik_core!(ws::FilterWS, thetaRaw::AbstractVector{<:Real}, smp::TSample, setup::TSetup, store::Bool)
    params = unpack_params_local(thetaRaw, setup)
    m = setup.stateDim
    T = smp.T
    y = smp.y
    W = smp.W
    beta = params.beta
    H = setup.H
    jitter = setup.jitter
    Fm = ws.Fm
    Fm .= state_transition_local(params, setup)

    firstObs = findfirst(smp.yObserved)
    firstObs === nothing && error("Sample contains no observed y values.")

    aPrev = ws.aF   # aPrev and aFilt share a buffer, as in the MATLAB assignment aPrev = aFilt
    PPrev = ws.PF
    fill!(aPrev, 0.0)
    aPrev[1] = y[firstObs] - wdot(W, firstObs, beta)
    fill!(PPrev, 0.0)
    for i in 1:m
        PPrev[i, i] = 100.0
    end
    PPrev[4, 4] = 10.0
    PPrev[5, 5] = 10.0
    if store
        fill!(ws.aPred, NaN); fill!(ws.PPred, NaN); fill!(ws.aFilt, NaN); fill!(ws.PFilt, NaN)
        fill!(ws.v, NaN); fill!(ws.F, NaN); fill!(ws.K, NaN); fill!(ws.vStd, NaN)
        ws.a0 .= aPrev
        ws.P0 .= PPrev
    end

    aPred = ws.aP
    PPred = ws.PP
    Kt = ws.Kt
    Q = ws.Q
    tmp = ws.tmp
    nll = 0.0
    log2pi = log(2π)
    @inbounds for t in 1:T
        if t == 1
            copyto!(aPred, aPrev)
            copyto!(PPred, PPrev)
        else
            state_noise_local!(Q, params, setup, t)
            mul!(aPred, Fm, aPrev)
            mul!(tmp, Fm, PPrev)
            mul!(PPred, tmp, Fm')
            PPred .+= Q
        end
        regularize_cov!(PPred, ws.tmp2, ws.eig)

        muObs = dot(H, aPred) + wdot(W, t, beta)
        if smp.yObserved[t]
            vt = y[t] - muObs
            mul!(Kt, PPred, H)                     # PPred * H'
            Ft = dot(H, Kt) + jitter               # H * PPred * H' + jitter
            Ft = max(Ft, jitter)
            Kt ./= Ft
            # aFilt = aPred + Kt * vt ; PFilt = PPred - Kt*Ft*Kt'
            for i in 1:m
                aPrev[i] = aPred[i] + Kt[i] * vt
            end
            for j in 1:m, i in 1:m
                PPrev[i, j] = PPred[i, j] - (Kt[i] * Ft) * Kt[j]
            end
            regularize_cov!(PPrev, ws.tmp2, ws.eig)
            nll += 0.5 * (log2pi + log(Ft) + vt^2 / Ft)
        else
            vt = NaN
            Ft = NaN
            fill!(Kt, 0.0)
            copyto!(aPrev, aPred)
            copyto!(PPrev, PPred)
        end
        if store
            for i in 1:m
                ws.aPred[i, t] = aPred[i]
                ws.aFilt[i, t] = aPrev[i]
                ws.K[i, t] = Kt[i]
            end
            for j in 1:m, i in 1:m
                ws.PPred[i, j, t] = PPred[i, j]
                ws.PFilt[i, j, t] = PPrev[i, j]
            end
            ws.v[t] = vt
            ws.F[t] = Ft
            if isfinite(vt) && isfinite(Ft) && Ft > 0
                ws.vStd[t] = vt / sqrt(Ft)
            end
        end
    end
    isfinite(nll) || (nll = 1e12)
    return nll, params
end

@inline function wdot(W::Matrix{Float64}, t::Int, beta::Vector{Float64})
    s = 0.0
    @inbounds for k in eachindex(beta)
        s += W[t, k] * beta[k]
    end
    return s
end

"RTS smoother on the filter arrays stored in `ws` (MATLAB `rts_smoother_local`)."
function rts_smoother_core(ws::FilterWS, F::Matrix{Float64})
    return rts_smoother_arrays(ws.aFilt, ws.PFilt, ws.aPred, ws.PPred, F)
end

function rts_smoother_arrays(aFilt::Matrix{Float64}, PFilt::Array{Float64,3}, aPred::Matrix{Float64},
                             PPred::Array{Float64,3}, F::Matrix{Float64})
    m, T = size(aFilt)
    alphaSmooth = fill(NaN, m, T)
    PSmooth = fill(NaN, m, m, T)
    alphaSmooth[:, T] = aFilt[:, T]
    PSmooth[:, :, T] = PFilt[:, :, T]
    for t in T-1:-1:1
        Ptt = regularize_cov_local(PFilt[:, :, t])
        Ptpred = regularize_cov_local(PPred[:, :, t+1])
        Jt = mrdivide_local(Ptt * F', Ptpred)
        alphaSmooth[:, t] = aFilt[:, t] + Jt * (alphaSmooth[:, t+1] - aPred[:, t+1])
        Ps = Ptt + Jt * (PSmooth[:, :, t+1] - Ptpred) * Jt'
        PSmooth[:, :, t] = regularize_cov_local(Ps)
    end
    return alphaSmooth, PSmooth
end

"Opts-level smoother with the MATLAB signature."
function rts_smoother_local(filt::AbstractDict, pred, F::AbstractMatrix)
    a, P = rts_smoother_arrays(filt["aFilt"], filt["PFilt"], filt["aPred"], filt["PPred"], Matrix{Float64}(F))
    return Opts("alphaSmooth" => a, "PSmooth" => P)
end

"""
MATLAB `A / B` for square symmetric `B`: like MATLAB's `mrdivide`, try a Cholesky
factorisation first (B symmetric with positive diagonal) and fall back to LU.
"""
function mrdivide_local(A::Matrix{Float64}, B::Matrix{Float64})
    At = Matrix(A')
    if issymmetric(B) && all(>(0), diag(B))
        C = cholesky(Symmetric(B, :U); check=false)
        issuccess(C) && return Matrix((C \ At)')
    end
    return Matrix((lu(B) \ At)')
end

"Symmetrise and clip eigenvalues at 1e-10 (MATLAB `regularize_cov_local`)."
function regularize_cov_local(S::AbstractMatrix)
    out = Matrix{Float64}(S)
    regularize_cov!(out, similar(out))
    return out
end

function regularize_cov!(S::Matrix{Float64}, buf::Matrix{Float64}, ews::SymEigWS=SymEigWS(size(S, 1)))
    symmetrize_local!(S)
    all(isfinite, S) || error("Input to EIG must not contain NaN or Inf.")
    symeig!(ews, S)
    d = ews.w
    V = ews.Z
    @inbounds for i in eachindex(d)
        isfinite(d[i]) || (d[i] = 0.0)
        d[i] = max(d[i], 1e-10)
    end
    # S = V * diag(d) * V'
    n = size(S, 1)
    @inbounds for j in 1:n, i in 1:n
        buf[i, j] = V[i, j] * d[j]
    end
    mul!(S, buf, V')
    symmetrize_local!(S)
    return S
end

function symmetrize_local!(A::Matrix{Float64})
    n = size(A, 1)
    @inbounds for j in 1:n, i in 1:j
        s = 0.5 * (A[i, j] + A[j, i])
        A[i, j] = s
        A[j, i] = s
    end
    return A
end

symmetrize_local(A) = 0.5 .* (A .+ A')

# ===========================================================================
# Small utilities
# ===========================================================================
coerce_numeric_local(x::AbstractVector{<:Real}) = Float64.(collect(x))
coerce_numeric_local(x::AbstractVector{Bool}) = Float64.(collect(x))
function coerce_numeric_local(x::AbstractVector)
    return Float64[v isa Real ? Float64(v) : something(tryparse(Float64, string(v)), NaN) for v in x]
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

function nanmean_rows_local(X::AbstractMatrix)
    m = fill(NaN, size(X, 1))
    for i in axes(X, 1)
        xi = X[i, :]
        xi = xi[isfinite.(xi)]
        m[i] = isempty(xi) ? NaN : mean(xi)
    end
    return m
end

"MATLAB `mvnrnd_local`: regularise, lower Cholesky, `mu + C*randn(n,1)`."
function mvnrnd_local(mu::AbstractVector, Sigma::AbstractMatrix, rng)
    S = regularize_cov_local(Sigma)
    C = cholesky(Symmetric(S, :L)).L      # throws PosDefException like MATLAB chol errors
    return vec(mu) .+ C * randn(rng, length(mu))
end

end # module EstimateAnnualStateSpace
