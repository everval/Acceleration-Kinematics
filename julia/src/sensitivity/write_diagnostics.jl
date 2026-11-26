"""
    WriteDiagnostics

Port of `matlab/engines/sensitivity/write_diagnostics.m`: innovation diagnostics
(moments, Jarque–Bera, AR(1) test, Durbin–Watson, Ljung–Box on levels and squares,
ARCH-LM) of the standardized Kalman innovations of the five monthly state-space point
fits, written to one CSV (`ResidualDiagnostics.csv` in the pipeline).
"""
module WriteDiagnostics

using ..Compat
using LinearAlgebra, Statistics, DataFrames
using SpecialFunctions: gamma_inc
using MAT: matread

export write_diagnostics

"""
    write_diagnostics(input, outFile)

`input` is either a path to a `.jls` checkpoint holding `Opts("detail"=>..., "opts"=>...)`
(as written by `save_checkpoint`), a `.mat` file with variable `detail` (read with
MAT.jl), or an in-memory `Opts` with key `"detail"`. Consumes only
`detail[name]["pointEstimate"]["filter"]["vStd"]` for the five datasets
NASA, NOAA, HadCRU, Berk, ERA5 (fixed order, as in MATLAB). Writes `outFile` and
returns the table.
"""
function write_diagnostics(input, outFile::AbstractString)
    detail = load_detail_local(input)
    names = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"]
    T = DataFrame()
    for i in 1:5
        vStd = numvec(detail[names[i]]["pointEstimate"]["filter"]["vStd"])
        d = innovation_diagnostics_local(vStd, (lbLags=[1, 2, 6, 12, 24], archLags=12))
        cols = Pair{String,Any}["Dataset" => names[i], "InnovMean" => d["mean"], "InnovStd" => d["std"],
            "InnovSkew" => d["skew"], "InnovKurt" => d["kurt"], "JB_p" => d["JB_p"],
            "AR1_Coeff" => d["AR1_coeff"], "AR1_p" => d["AR1_p"], "DW" => d["DW"]]
        for h in [1, 2, 6, 12, 24], prefix in ("LB", "LBsq")
            key = "$(prefix)$(h)_p"
            push!(cols, key => d[key])
        end
        push!(cols, "ARCH_p" => d["ARCH_p"])
        T = vcat_tables(T, DataFrame(cols))
    end
    writetable(T, outFile)
    return T
end

"Accept an in-memory Opts, a `.jls` checkpoint or a `.mat` file; return `detail`."
function load_detail_local(input)
    if input isa AbstractDict
        return input["detail"]
    end
    file = String(input)
    isfile(file) || error("Input file not found: $file")
    S = endswith(lowercase(file), ".mat") ? matread(file) : load_checkpoint(file)
    return S["detail"]
end

function innovation_diagnostics_local(x::Vector{Float64}, diagOpts)
    xObs = x[isfinite.(x)]
    out = Opts()
    out["nObserved"] = length(xObs)
    out["mean"] = nanmean_local(xObs)
    out["std"] = nanstd_local(xObs)
    out["skew"] = skewness_local(xObs)
    out["kurt"] = kurtosis_local(xObs)
    out["JB_stat"], out["JB_p"] = jarque_bera_local(xObs)
    out["AR1_coeff"], out["AR1_p"] = ar1_test_local(x)
    out["DW"] = durbin_watson_local(x)
    for h in diagOpts.lbLags
        Q, p = ljung_box_local(x, h)
        out["LB$(h)_stat"] = Q
        out["LB$(h)_p"] = p
        Q2, p2 = ljung_box_local(x .^ 2, h)
        out["LBsq$(h)_stat"] = Q2
        out["LBsq$(h)_p"] = p2
    end
    out["ARCH_stat"], out["ARCH_p"] = arch_lm_local(x, diagOpts.archLags)
    return out
end

function jarque_bera_local(x)
    x = x[isfinite.(x)]
    n = length(x)
    n < 8 && return NaN, NaN
    s = skewness_local(x)
    k = kurtosis_local(x)
    stat = n / 6 * (s^2 + 0.25 * (k - 3)^2)
    return stat, 1 - chi2cdf_local(stat, 2)
end

function ar1_test_local(x)
    x0 = x[1:end-1]
    x1 = x[2:end]
    idx = isfinite.(x0) .& isfinite.(x1)
    y = x1[idx]
    z = x0[idx]
    n = length(y)
    n < 10 && return NaN, NaN
    X = [ones(n) z]
    b = X \ y
    e = y - X * b
    s2 = sum(e .^ 2) / max(n - size(X, 2), 1)
    XXinv = pinv(X' * X)
    se = sqrt.(diag(s2 * XXinv))
    phi = b[2]
    zstat = phi / max(se[2], eps())
    return phi, 2 * (1 - normcdf(abs(zstat)))
end

function durbin_watson_local(x)
    idx = isfinite.(x[2:end]) .& isfinite.(x[1:end-1])
    d = x[2:end] - x[1:end-1]
    num = sum(d[idx] .^ 2)
    den = sum(x[isfinite.(x)] .^ 2)
    return den <= 0 ? NaN : num / den
end

function ljung_box_local(x, m::Integer)
    xObs = x[isfinite.(x)]
    n = length(xObs)
    n <= m + 1 && return NaN, NaN
    rho = fill(NaN, m)
    mu = mean(xObs)
    for h in 1:m
        xLead = x[1+h:end]
        xLag = x[1:end-h]
        idx = isfinite.(xLead) .& isfinite.(xLag)
        sum(idx) < 3 && continue
        a = xLead[idx] .- mu
        b = xLag[idx] .- mu
        den = sqrt(sum(a .^ 2) * sum(b .^ 2))
        if den > 0
            rho[h] = sum(a .* b) / den
        end
    end
    good = isfinite.(rho)
    any(good) || return NaN, NaN
    hVec = collect(1:m)
    Q = n * (n + 2) * sum((rho[good] .^ 2) ./ max.(n .- hVec[good], 1))
    return Q, 1 - chi2cdf_local(Q, sum(good))
end

function arch_lm_local(x, q::Integer)
    y = x .^ 2
    Y, X = build_lag_matrix_local(y, q)
    nEff = size(Y, 1)
    nEff <= q + 5 && return NaN, NaN
    b = X \ Y
    e = Y - X * b
    sse = sum(e .^ 2)
    sst = sum((Y .- mean(Y)) .^ 2)
    sst <= 0 && return NaN, NaN
    R2 = 1 - sse / sst
    lmStat = nEff * R2
    return lmStat, 1 - chi2cdf_local(lmStat, q)
end

function build_lag_matrix_local(x, q::Integer)
    n = length(x)
    rows = falses(n)
    Xfull = fill(NaN, n, q + 1)
    for t in (q+1):n
        vals = x[(t-q):t]
        if all(isfinite, vals)
            rows[t] = true
            Xfull[t, :] = [1.0; x[t-1:-1:t-q]]
        end
    end
    return x[rows], Xfull[rows, :]
end

nanmean_local(x) = (x = x[isfinite.(x)]; isempty(x) ? NaN : mean(x))
nanstd_local(x) = (x = x[isfinite.(x)]; length(x) < 2 ? NaN : std(x))

function skewness_local(x)
    x = x[isfinite.(x)]
    length(x) < 3 && return NaN
    mu = mean(x); sd = std(x)
    sd <= 0 && return NaN
    return mean(((x .- mu) ./ sd) .^ 3)
end

function kurtosis_local(x)
    x = x[isfinite.(x)]
    length(x) < 4 && return NaN
    mu = mean(x); sd = std(x)
    sd <= 0 && return NaN
    return mean(((x .- mu) ./ sd) .^ 4)
end

"MATLAB `gammainc(max(x,0)/2, k/2, 'lower')`: regularized lower incomplete gamma."
chi2cdf_local(x, k) = gamma_inc(k / 2, max(x, 0) / 2)[1]

end # module WriteDiagnostics
