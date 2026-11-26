"""
    BootstrapAnnualStateSpace

Port of `matlab/engines/empirical/bootstrap_annual_state_space.m`.

    record = bootstrap_annual_state_space("record", input, o, pointEstimate, name, seed, inputSHA)
    z      = bootstrap_annual_state_space("run", record, B, nWorkers, folder, batchSize)

Bootstrap of the estimation error of the annual state-space smoother, conditional on
the fixed diffusion variance (`opts.stateSpace.fixedQ`). Each draw simulates a
pseudo-truth from the posterior (simulation smoother) with fresh AR/IID noise,
re-estimates the nuisance parameters with a GLS-profiled likelihood (Nelder-Mead from
two deterministic starts) and records smoothed-minus-true errors.

Files in `folder`: `checkpoint.jls` (MATLAB `checkpoint.mat`), `BootstrapDiagnostics.csv`,
`AnnualSS_Intervals.csv`, `AnnualSS_PathBands.csv`, `SS_Annual_Table{1,2,3}_*.csv`,
`AnnualSS_Bootstrap_Output.jls` (MATLAB `.mat`).

The MATLAB file carries a frozen copy of the annual likelihood helpers; that copy is
textually identical to the one in `estimate_annual_state_space.m`, so the Julia port
reuses the typed helpers of `EstimateAnnualStateSpace`.
"""
module BootstrapAnnualStateSpace

using ..Compat
using ..EstimateAnnualStateSpace: TSetup, TSample, TParams, FilterWS, tsetup, tsample, tparams,
    prepare_data_local, build_sample_local, negloglik_core!, negloglik_local, rts_smoother_core,
    rts_smoother_local, state_transition_local, simulation_smoother_draw_core, draw_state_noise_local,
    unpack_params_local
using LinearAlgebra, Statistics, Random, DataFrames, Printf

export bootstrap_annual_state_space

function bootstrap_annual_state_space(action::AbstractString, args...)
    if action == "record"
        return make_record(args...)
    elseif action == "run"
        return run_record(args...)
    else
        error("Unknown action")
    end
end

_f(x) = Float64(scalar(x))

function make_record(input::AbstractString, opts, est, dataset::AbstractString, seed, inputSHA)
    sample = build_sample_local(prepare_data_local(readtable(input), opts), dataset, opts)
    t = sample["t"]
    rebase = opts["rebaseData"]
    @assert !Bool(rebase isa AbstractArray ? first(rebase) : rebase) && t[end] == 2025 && t[end-10] == 2015
    fq = _f(opts["stateSpace"]["fixedQ"])
    @assert _f(est["paramsHat"]["q"]) == fq && _f(est["setup"]["fixedQ"]) == fq
    nll, filt, pred, params = negloglik_local(est["thetaHat"], sample, est["setup"], opts["stateSpace"], false)
    sm = rts_smoother_local(filt, pred, state_transition_local(tparams(params), tsetup(est["setup"])))
    @assert abs(nll + _f(est["logLik"])) < 1e-5 &&
            maximum(abs.(vec(sm["alphaSmooth"]) .- vec(est["smoother"]["alphaSmooth"]))) < 1e-7
    return Opts("dataset" => String(dataset), "sample" => sample, "pointEst" => est,
                "stateOpts" => opts["stateSpace"], "sigma" => sqrt(fq), "seed" => seed, "source" => inputSHA)
end

function run_record(record, B::Real, nWorkers::Real, outputDir::AbstractString, batchSize::Real)
    B = Int(B); nWorkers = Int(nWorkers); batchSize = Int(batchSize)
    ds = record["dataset"]
    folder = outputDir
    mkpath_if(folder)
    config = Opts("version" => 1, "B" => B, "ciAlpha" => 0.10,
                  "method" => "posteriorResidual-bootstrapError-fixedSigma")
    checkpoint = joinpath(folder, "checkpoint.jls")
    T = Int(_f(record["sample"]["T"]))
    if isfile(checkpoint)
        c = load_checkpoint(checkpoint)
        @assert(isequaln_opts(c["config"], config) && isequaln_opts(c["record"], record),
                "Checkpoint inputs/settings differ. Use a new output directory.")
        errors = c["errors"]; pathErrors = c["pathErrors"]; done = c["done"]; messages = c["messages"]
    else
        errors = fill(NaN, B, 7); pathErrors = fill(NaN, T, 3, B); done = falses(B); messages = fill("", B)
    end
    # Typed inputs for the draws, extracted once.
    ctx = DrawContext(record)
    pending = findall(.!done)
    for first in 1:batchSize:length(pending)
        ids = pending[first:min(first + batchSize - 1, length(pending))]
        res = if nWorkers > 0
            parallel_map(b -> one_draw(ctx, b), ids; nworkers=nWorkers)
        else
            [one_draw(ctx, b) for b in ids]
        end
        for (j, b) in enumerate(ids)
            e, p, msg = res[j]
            errors[b, :] = e
            pathErrors[:, :, b] = p
            messages[b] = msg
            done[b] = true
        end
        save_checkpoint(checkpoint, Opts("config" => config, "record" => record, "errors" => errors,
                                         "pathErrors" => pathErrors, "done" => done, "messages" => messages))
        log_printf("%s: completed %d/%d; successful %d\n", ds, count(done), B,
                   count(vec(all(isfinite.(errors); dims=2))))
    end
    valid = vec(all(isfinite.(errors); dims=2)) .& [all(isfinite, @view pathErrors[:, :, b]) for b in 1:B]
    failures = DataFrame("Replication" => collect(1.0:B), "Success" => collect(valid), "Message" => messages)
    writetable(failures, joinpath(folder, "BootstrapDiagnostics.csv"))
    @assert count(valid) >= ceil(0.95 * B) "Fewer than 95% successful draws; inspect BootstrapDiagnostics.csv."

    point = stats(record["pointEst"]["smoother"]["alphaSmooth"], record["sample"]["t"])
    ev = errors[valid, :]
    q = prctile(ev, [95, 5]; dims=1)                 # 2 x 7
    ci = point' .- q
    se = std_cols_local(ev)
    labels = ["Level", "Rate", "Acceleration", "Trailing5Level", "Trailing5Rate", "Trailing5Acceleration",
              "AverageAcceleration2015"]
    units = ["deg C", "deg C/decade", "deg C/decade^2", "deg C", "deg C/decade", "deg C/decade^2", "deg C/decade^2"]
    sigma = _f(record["sigma"])
    nvalid = Float64(count(valid))
    summary = DataFrame("Dataset" => fill(String(ds), 7), "Estimand" => labels, "Units" => units,
                        "Estimate" => point, "SE" => se, "CI_Low" => ci[1, :], "CI_High" => ci[2, :],
                        "FixedSigma" => fill(sigma, 7), "SuccessfulDraws" => fill(nvalid, 7),
                        "RequestedDraws" => fill(Float64(B), 7))
    writetable(summary, joinpath(folder, "AnnualSS_Intervals.csv"))

    tvec = Float64.(vec(record["sample"]["t"]))
    pointPath = record["pointEst"]["smoother"]["alphaSmooth"][1:3, :]' .* [1 10 100]
    quant = prctile(pathErrors[:, :, valid], [5, 95]; dims=3)   # T x 3 x 2
    low = pointPath .- quant[:, :, 2]
    high = pointPath .- quant[:, :, 1]
    paths = DataFrame("Year" => tvec, "Level" => pointPath[:, 1], "Level_Low" => low[:, 1], "Level_High" => high[:, 1],
                      "Rate" => pointPath[:, 2], "Rate_Low" => low[:, 2], "Rate_High" => high[:, 2],
                      "Acceleration" => pointPath[:, 3], "Acceleration_Low" => low[:, 3],
                      "Acceleration_High" => high[:, 3])
    writetable(paths, joinpath(folder, "AnnualSS_PathBands.csv"))
    # Table-9-compatible endpoint/trailing estimates; all intervals are 90%.
    tabNames = ["SS_Annual_Table1_Position.csv", "SS_Annual_Table2_Velocity.csv", "SS_Annual_Table3_Acceleration.csv"]
    for k in 1:3
        tab = DataFrame("Dataset" => [String(ds)], "Endpoint_Est" => [point[k]], "Endpoint_SE" => [se[k]],
                        "Endpoint_CI_Low" => [ci[1, k]], "Endpoint_CI_High" => [ci[2, k]],
                        "TrailingN_Est" => [point[k+3]], "TrailingN_SE" => [se[k+3]],
                        "TrailingN_CI_Low" => [ci[1, k+3]], "TrailingN_CI_High" => [ci[2, k+3]])
        writetable(tab, joinpath(folder, tabNames[k]))
    end
    out = Opts("summary" => summary, "paths" => paths, "config" => config, "fixedSigma" => sigma,
               "conditionalOnMonthlySigma" => true)
    save_checkpoint(joinpath(folder, "AnnualSS_Bootstrap_Output.jls"),
                    Opts("out" => out, "record" => record, "errors" => errors, "pathErrors" => pathErrors,
                         "valid" => valid))
    show(stdout, summary; allcols=true, summary=false, eltypes=false); println()
    return out
end

"MATLAB `std(X,0,1)`: n-1 normalisation, 0 for a single row, NaN for no rows."
function std_cols_local(X::AbstractMatrix)
    n = size(X, 1)
    n == 0 && return fill(NaN, size(X, 2))
    n == 1 && return zeros(size(X, 2))
    return vec(std(X; dims=1))
end

# ---------------------------------------------------------------------------
# One bootstrap draw
# ---------------------------------------------------------------------------

"Typed, read-only inputs shared by all draws of one record."
struct DrawContext
    seed::Int
    T::Int
    tvec::Vector{Float64}
    smp::TSample
    setup::TSetup
    params::TParams
    fixedQ::Float64
    stateFixedQ::Float64
    F::Matrix{Float64}
    aFilt::Matrix{Float64}
    PFilt::Array{Float64,3}
    aPred::Matrix{Float64}
    PPred::Array{Float64,3}
    alphaSmooth::Matrix{Float64}
    PSmooth::Array{Float64,3}
end

function DrawContext(record)
    point = record["pointEst"]
    setup = tsetup(point["setup"])
    params = tparams(point["paramsHat"])
    filt = point["filter"]; sm = point["smoother"]
    fq = record["stateOpts"]["fixedQ"]
    return DrawContext(Int(round(_f(record["seed"]))), Int(_f(record["sample"]["T"])),
                       Float64.(vec(record["sample"]["t"])), tsample(record["sample"]), setup, params,
                       isemptyopt(fq) ? NaN : _f(fq), setup.fixedQ, state_transition_local(params, setup),
                       filt["aFilt"], filt["PFilt"], filt["aPred"], filt["PPred"], sm["alphaSmooth"], sm["PSmooth"])
end

"""
    one_draw(ctx, b) -> (e::Vector (7), p::Matrix (T x 3), message::String)

Draw `b` uses its own stream `draw_rng(record.seed + b)` (MATLAB: `rng(record.seed+b,'twister')`).
"""
function one_draw(ctx::DrawContext, b::Integer)
    T = ctx.T
    e = fill(NaN, 7); p = fill(NaN, T, 3); message = ""
    rng = draw_rng(ctx.seed + b)
    try
        truth, y = simulate_truth_local(ctx, rng)
        e, p = refit_draw_local(ctx, truth, y)
    catch err
        e = fill(NaN, 7); p = fill(NaN, T, 3)
        message = err isa AssertionError ? err.msg : sprint(showerror, err)
    end
    return e, p, message
end

"Pseudo-truth and pseudo-observations for one draw (same draw order as MATLAB)."
function simulate_truth_local(ctx::DrawContext, rng)
    setup = ctx.setup; params = ctx.params; T = ctx.T
    @assert setup.fixedQ == ctx.fixedQ && params.q == ctx.fixedQ
    F = ctx.F
    H = setup.H
    truth = simulation_smoother_draw_core(ctx.aFilt, ctx.PFilt, ctx.aPred, ctx.PPred, ctx.alphaSmooth,
                                          ctx.PSmooth, F, rng)
    for t in 2:T
        shock = draw_state_noise_local(params, setup, t, rng)
        truth[4:end, t] = F[4:end, 4:end] * truth[4:end, t-1] + shock[4:end]
    end
    y = fill(NaN, T)
    for t in 1:T
        if ctx.smp.yObserved[t]
            y[t] = dot(H, truth[:, t]) + dot(ctx.smp.W[t, :], params.beta)
        end
    end
    return truth, y
end

"""
    refit_draw_local(ctx, truth, y) -> (e, p)

Profile-likelihood refit on one pseudo-sample: Nelder-Mead from two deterministic
starts, keep the best converged run (never replace a failed draw).
"""
function refit_draw_local(ctx::DrawContext, truth::Matrix{Float64}, y::Vector{Float64})
    setup = ctx.setup; params = ctx.params; T = ctx.T
    smp = TSample(y, ctx.smp.W, ctx.smp.yObserved, T)
    starts = if setup.estimateRho
        [atanh(params.rho / setup.rhoBound) log(params.sig2u);
         0.0 log(params.sig2u)]
    else
        reshape([log(params.sig2u), log(params.sig2u) + 1], 2, 1)
    end
    ws = FilterWS(setup.stateDim, T)
    pw = ProfileWS(setup.stateDim, setup.K, T)
    best = Inf
    bestZ = Float64[]
    obj = z -> profile_objective!(ws, pw, z, ctx.fixedQ, smp, setup)[1]
    # Retry optimization on the SAME pseudo-sample; never replace a failed draw.
    for j in 1:size(starts, 1)
        z, nll, flag, _ = fminsearch(obj, starts[j, :]; MaxIter=1200, MaxFunEvals=4000, TolX=2e-7, TolFun=1e-9)
        if flag > 0 && isfinite(nll) && nll < best
            best = nll; bestZ = z
        end
    end
    @assert !isempty(bestZ) "Both nuisance optimizations failed"
    _, theta = profile_objective!(ws, pw, bestZ, ctx.fixedQ, smp, setup)
    check, pr = negloglik_core!(ws, theta, smp, setup, true)
    @assert pr.q == ctx.fixedQ && abs(check - best) < 1e-6
    sm, _ = rts_smoother_core(ws, state_transition_local(pr, setup))
    e = stats(sm, ctx.tvec) .- stats(truth, ctx.tvec)
    p = (sm[1:3, :]' .- truth[1:3, :]') .* [1 10 100]
    @assert all(isfinite, e) && all(isfinite, p)
    return e, Matrix{Float64}(p)
end

function stats(alpha::AbstractMatrix, t)
    t = vec(t)
    scaled = alpha[1:3, :]' .* [1 10 100]
    i0 = findfirst(>=(2015), t)
    @assert i0 !== nothing && t[i0] == 2015 && t[end] > 2015
    n = size(scaled, 1)
    av = (scaled[n, 2] - scaled[i0, 2]) / ((t[end] - t[i0]) / 10)
    tr = vec(mean(scaled[max(1, n - 4):n, :]; dims=1))
    return vcat(vec(scaled[n, :]), tr, av)
end

struct ProfileWS
    Bm::Matrix{Float64}
    Btmp::Matrix{Float64}
    X::Matrix{Float64}
    theta::Vector{Float64}
end
ProfileWS(m::Int, K::Int, T::Int) = ProfileWS(zeros(m, K), zeros(m, K), zeros(T, K), zeros(0))

"""
    profile_objective!(ws, pw, z, q, smp, setup) -> (nll, theta)

For fixed covariance parameters the innovations are linear in beta; GLS concentrates
beta exactly, including the beta-dependent initial state mean. `theta` is empty when
`z` is out of range (MATLAB returns `[]`).
"""
function profile_objective!(ws::FilterWS, pw::ProfileWS, z::AbstractVector{<:Real}, q::Float64,
                            smp::TSample, setup::TSetup)
    if any(!isfinite, z) || any(x -> abs(x) > 35, z) || !isfinite(q) || q > 1 || q < 0
        return 1e10 + sum(abs2, z), Float64[]
    end
    # setup.fixedQ = q
    su = TSetup(setup.dt, setup.T, setup.K, setup.era, setup.nEra, setup.rhoBound, setup.maBound,
                setup.estimateRho, setup.estimateMA, setup.jitter, setup.minVariance, setup.qLowerBound,
                true, q, setup.SigmaXVA, setup.numDeltaFree, setup.stateDim, setup.H)
    K = su.K
    theta = vcat(zeros(K), Float64.(z))
    _, params = negloglik_core!(ws, theta, smp, su, true)
    F = ws.Fm
    H = su.H
    m = su.stateDim
    T = smp.T
    W = smp.W
    Bm = pw.Bm; Btmp = pw.Btmp; X = pw.X
    fill!(Bm, 0.0)
    @inbounds for k in 1:K
        Bm[1, k] = -W[1, k]
    end
    @inbounds for t in 1:T
        if t > 1
            mul!(Btmp, F, Bm)
            copyto!(Bm, Btmp)
        end
        for k in 1:K
            s = 0.0
            for i in 1:m
                s += H[i] * Bm[i, k]
            end
            X[t, k] = W[t, k] + s
        end
        if smp.yObserved[t]
            for k in 1:K, i in 1:m
                Bm[i, k] -= ws.K[i, t] * X[t, k]
            end
        end
    end
    use = smp.yObserved
    Fu = ws.F[use]
    sd = sqrt.(Fu)
    Xw = X[use, :] ./ sd
    yw = ws.v[use] ./ sd
    beta = Xw \ yw
    res = yw - Xw * beta
    nll = 0.5 * sum(log(2π) .+ log.(Fu) .+ res .^ 2)
    theta[1:K] = beta
    return nll, theta
end

end # module BootstrapAnnualStateSpace
