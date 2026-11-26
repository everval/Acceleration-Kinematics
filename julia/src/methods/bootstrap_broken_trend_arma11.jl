"""
    BootstrapBrokenTrendArma11

Port of `engines/methods/bootstrap_broken_trend_arma11.m`: parametric percentile
bootstrap of the entire OLS break search. The empirical design and covariates stay
fixed; ALL regression coefficients are refit and the breakpoint is reselected in every
draw. ARMA(1,1) (or AR(1)) is a bootstrap noise model only. No null-break test.

Random numbers: replication `b` uses `draw_rng(opts.seed + b)` (MATLAB:
`RandStream('mt19937ar','Seed',opts.seed+b)`), via `simulate_arma11_stationary`.
"""
module BootstrapBrokenTrendArma11
using ..Compat
using ..FitBrokenTrendGrid: fit_broken_trend_grid
using ..FitArma11BootstrapNoise: fit_arma11_bootstrap_noise
using ..FitAr1BootstrapNoise: fit_ar1_bootstrap_noise
using ..SimulateArma11Stationary: simulate_arma11_stationary
using LinearAlgebra, Statistics, DataFrames
export bootstrap_broken_trend_arma11

"""
    bootstrap_broken_trend_arma11(E, opts) -> Opts

`E` is `fit["detail"][name]` from `estimate_broken_trend_benchmark`; `opts` has
`noiseModel` ("AR1" or "ARMA11"), `B` (>= 19), `alpha`, `seed`, `windowT0`,
`windowNames`.
"""
function bootstrap_broken_trend_arma11(E::AbstractDict, opts::AbstractDict)
    sample = E["sample"]
    t = Float64.(vec(sample["t"])); Z = Float64.(sample["Z"]); y = Float64.(vec(sample["y"]))
    n = length(t)
    B = Int(scalar(opts["B"]))
    @assert B >= 19 && all(isfinite, t) && all(isfinite, y) && all(isfinite, Z)
    cand = Float64.(vec(E["candidateBreakDates"]))
    Ecoeff = Float64.(vec(E["coeff"]))
    EbreakDate = Float64(E["breakDate"])
    point = fit_broken_trend_grid(t, Z, y, cand)
    (abs(point["breakDate"][1] - EbreakDate) < 1e-8 && maximum(abs.(point["coeff"][:, 1] - Ecoeff)) < 1e-8) ||
        error("Point estimator mismatch.")
    s = t .- Float64(E["tRef"])
    X = hcat(ones(n), s, max.(t .- EbreakDate, 0.0), Z)
    mu = X * Ecoeff
    u = y - mu
    @assert maximum(abs.(u - vec(E["resid"]))) < 1e-8
    noiseModel = String(opts["noiseModel"])
    noise = if noiseModel == "AR1"
        fit_ar1_bootstrap_noise(u)
    elseif noiseModel == "ARMA11"
        fit_arma11_bootstrap_noise(u)
    else
        error("Unsupported bootstrap noise model")
    end
    seed0 = Int(round(Float64(scalar(opts["seed"]))))
    seeds = seed0 .+ collect(1:B)
    U = simulate_arma11_stationary(noise, n, seeds)
    Y = mu .+ U
    fitted = fit_broken_trend_grid(t, Z, Y, cand)
    b = fitted["coeff"]::Matrix{Float64}
    tau = fitted["breakDate"]::Vector{Float64}
    # Independent reference enumerations guard the optimized projection/search.
    checks = unique([1, min(7, B), B])
    for k in checks
        best = Inf; bc = Float64[]; tc = NaN
        XX = hcat(ones(n), s, zeros(n), Z)
        for j in eachindex(cand)
            tj = cand[j]
            XX[:, 3] = max.(t .- tj, 0.0)
            bb = XX \ Y[:, k]
            ss = sum(abs2, Y[:, k] - XX * bb)
            if ss < best
                best = ss; bc = bb; tc = tj
            end
        end
        (abs(tc - tau[k]) < 1e-8 && maximum(abs.(bc - b[:, k])) < 1e-8) ||
            error("Search disagrees with independent enumeration.")
    end
    est = [Float64(E["position"]["endpoint"]), Float64(E["velocity"]["endpoint"]), 0.0]
    T = t[end]
    draws = hcat(b[1, :] .+ b[2, :] .* s[end] .+ b[3, :] .* (T .- tau),
                 10 .* (b[2, :] .+ b[3, :]), zeros(B))
    # Use right-hand slopes at a break: a break exactly at T0 is excluded.
    windowT0 = numvec(opts["windowT0"])
    windowNames = cellstr(opts["windowNames"])
    nw = length(windowT0)
    @assert nw == length(windowNames) && all(windowT0 .< T) && all(windowT0 .>= t[1])
    wd = zeros(B, nw)
    we = zeros(nw)
    for j in 1:nw
        t0 = windowT0[j]
        wd[:, j] = 100 .* b[3, :] .* (Float64.(T .>= tau) .- Float64.(t0 .>= tau)) ./ (T - t0)
        we[j] = 100 * Ecoeff[3] * (Float64(T >= EbreakDate) - Float64(t0 >= EbreakDate)) / (T - t0)
    end
    alpha = Float64(scalar(opts["alpha"]))
    pcts = 100 .* [alpha / 2, 1 - alpha / 2]
    allDraws = hcat(draws, wd[:, 1])
    ci = permutedims(prctile(allDraws, pcts; dims=1))   # 4 x 2
    ci[3, :] .= NaN
    W = DataFrame("Window" => windowNames, "ActualT0" => windowT0, "EndTime" => fill(T, nw),
                  "Estimate" => we, "CILow" => vec(prctile(wd, pcts[1]; dims=1)),
                  "CIHigh" => vec(prctile(wd, pcts[2]; dims=1)),
                  "BreakAfterStartFraction" => [mean(tau .> w0) for w0 in windowT0],
                  "ValidDraws" => fill(B, nw))
    # Paired fixed-break bootstrap, for diagnosing the effect of selection itself.
    bfixed = X \ Y
    fixed = hcat(bfixed[1, :] .+ bfixed[2, :] .* s[end] .+ bfixed[3, :] .* (T - EbreakDate),
                 10 .* (bfixed[2, :] .+ bfixed[3, :]))
    slope = 10 .* b[3, :]
    result = Opts("options" => opts, "point" => E, "noise" => noise, "estimates" => vcat(est, we[1]),
                  "intervals" => ci, "draws" => allDraws, "allWindowDraws" => wd, "windows" => W,
                  "coefficients" => b, "breakDates" => tau, "seeds" => seeds, "fixedBreakDraws" => fixed,
                  "fixedBreakIntervals" => permutedims(prctile(fixed, pcts; dims=1)),
                  "slopeChangeDraws" => slope, "slopeChangeInterval" => prctile(slope, pcts),
                  "breakDateInterval" => prctile(tau, pcts), "validDraws" => B,
                  "referenceSearchChecks" => length(checks))
    @assert all(isfinite, allDraws) && all(isfinite, b)
    return result
end

end # module
