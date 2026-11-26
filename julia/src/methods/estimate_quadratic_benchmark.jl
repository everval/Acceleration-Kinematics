"""
    EstimateQuadraticBenchmark

Port of `engines/methods/estimate_quadratic_benchmark.m`: parametric quadratic time
trend with Almon distributed-lag climate covariates and Newey-West HAC inference.

    y_t = alpha + gamma1*ttilde + gamma2*ttilde^2 + beta'z_t + u_t

Writes `Quadratic_Table{1_Position,2_Velocity,3_Acceleration}.csv` and
`Quadratic_Benchmark_Output.jls` (MATLAB: `.mat`) into `opts["outputDir"]`.
"""
module EstimateQuadraticBenchmark
using ..Compat
using LinearAlgebra, Statistics, DataFrames, Printf
using SpecialFunctions: erfinv
export estimate_quadratic_benchmark

function estimate_quadratic_benchmark(dataFile::AbstractString, userOpts=Opts())
    !isempty(dataFile) || error("Provide the path to the analysis panel.")
    opts = merge_opts(default_options_local(), userOpts)
    isfile(dataFile) || error(@sprintf("Data file not found: %s", dataFile))
    mkpath_if(String(opts["outputDir"]))

    raw = readtable(dataFile)
    data = prepare_base_data_local(raw, opts)

    datasets = cellstr(opts["datasets"])
    nD = length(datasets)
    posRows = Vector{Opts}(undef, nD)
    velRows = Vector{Opts}(undef, nD)
    accRows = Vector{Opts}(undef, nD)
    detail = Opts()

    q = opts["quadratic"]
    log_printf("Quadratic benchmark: t0=%.0f, HAC L=%d\n", Float64(scalar(q["windowStartYear"])),
               Int(scalar(q["hacLagMonths"])))
    for i in 1:nD
        datasetName = datasets[i]
        sample = build_sample_local(data, datasetName, opts)
        est = fit_quadratic_model_local(sample, opts)
        log_printf("  %s: x(T)=%.4f v(T)=%.4f a(T)=%.4f\n", datasetName,
                   est["position"]["endpoint"], est["velocity"]["endpoint"], est["acceleration"]["endpoint"])
        posRows[i] = make_row_local(datasetName, est["position"])
        velRows[i] = make_row_local(datasetName, est["velocity"])
        accRows[i] = make_row_local(datasetName, est["acceleration"])
        detail[datasetName] = est
    end

    posTable = rows_to_table_local(posRows)
    velTable = rows_to_table_local(velRows)
    accTable = rows_to_table_local(accRows)
    outDir = String(opts["outputDir"])
    writetable(posTable, joinpath(outDir, "Quadratic_Table1_Position.csv"))
    writetable(velTable, joinpath(outDir, "Quadratic_Table2_Velocity.csv"))
    writetable(accTable, joinpath(outDir, "Quadratic_Table3_Acceleration.csv"))
    save_checkpoint(joinpath(outDir, "Quadratic_Benchmark_Output.jls"), Opts("detail" => detail, "opts" => opts))

    return Opts("options" => opts, "positionTable" => posTable, "velocityTable" => velTable,
                "accelerationTable" => accTable, "detail" => detail)
end

# ==========================================================================
function default_options_local()
    return Opts(
        "outputDir" => joinpath(pwd(), "results_quadratic_benchmark"),
        "datasets" => ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"],
        "rebaseData" => true,
        "covariates" => Opts("names" => ["NINO34", "volc2", "ssn"], "standardize" => true,
                             "maxLags" => [12, 12, 12], "almonDegrees" => [2, 1, 1]),
        "quadratic" => Opts("windowStartYear" => 2005, "trailingMonths" => 60, "hacLagMonths" => 24),
        "inference" => Opts("ciLevel" => 0.95))
end

# ==========================================================================
function prepare_base_data_local(raw::DataFrame, opts)
    data = Opts()
    data["t"] = coerce_numeric_column_local(raw, "t")
    temp = Opts()
    names_ = cellstr(opts["datasets"])
    for nm in names_
        temp[nm] = coerce_numeric_column_local(raw, nm)
    end
    if Bool(scalar(opts["rebaseData"]))
        temp = rebase_temperature_series_local(temp, names_, data["t"])
    end
    data["temp"] = temp
    cov = Opts()
    covNames = cellstr(opts["covariates"]["names"])
    standardize = Bool(scalar(opts["covariates"]["standardize"]))
    for nm in covNames
        x = coerce_numeric_column_local(raw, nm)
        if standardize
            mu = nanmean_local(x)
            sd = nanstd_local(x)
            if !(isfinite(sd) && sd > 0)
                sd = 1.0
            end
            cov[nm] = (x .- mu) ./ sd
        else
            cov[nm] = x
        end
    end
    data["covariates"] = cov
    return data
end

# ==========================================================================
function build_sample_local(data, datasetName::AbstractString, opts)
    y = data["temp"][datasetName]::Vector{Float64}
    t = data["t"]::Vector{Float64}
    Z, zNames = build_almon_design_local(data["covariates"], cellstr(opts["covariates"]["names"]),
                                         numvec(opts["covariates"]["maxLags"]),
                                         numvec(opts["covariates"]["almonDegrees"]))
    startYear = Float64(scalar(opts["quadratic"]["windowStartYear"]))
    valid = isfinite.(y) .& vec(all(isfinite.(Z); dims=2)) .& (t .>= startYear)
    idx = findall(valid)
    isempty(idx) && error(@sprintf("No valid observations for dataset %s in quadratic window.", datasetName))
    use = idx[1]:idx[end]
    sample = Opts("name" => String(datasetName), "t" => t[use], "y" => y[use], "Z" => Z[use, :],
                  "ZNames" => zNames, "n" => length(use))
    tm = Int(scalar(opts["quadratic"]["trailingMonths"]))
    if sample["n"] < tm
        error(@sprintf("Quadratic sample too short for trailing %d months in dataset %s.", tm, datasetName))
    end
    return sample
end

# ==========================================================================
function build_almon_design_local(covStruct, names_::Vector{String}, maxLags::Vector{Float64},
                                  degrees::Vector{Float64})
    nCov = length(names_)
    if length(maxLags) != nCov || length(degrees) != nCov
        error("maxLags and almonDegrees must have one entry per covariate.")
    end
    n = length(covStruct[names_[1]])
    totalCols = Int(sum(degrees .+ 1))
    Z = fill(NaN, n, totalCols)
    zNames = Vector{String}(undef, totalCols)
    k = 0
    for i in 1:nCov
        x = covStruct[names_[i]]::Vector{Float64}
        L = Int(maxLags[i])
        d = Int(degrees[i])
        lagged = fill(NaN, n, L + 1)
        for ell in 0:L
            lagged[:, ell+1] = lag_series_local(x, ell)
        end
        lagIdx = Float64.(0:L)
        for p in 0:d
            k += 1
            Z[:, k] = lagged * (lagIdx .^ p)
            zNames[k] = @sprintf("%s_AlmonDeg%d", names_[i], p)
        end
    end
    return Z, zNames
end

function lag_series_local(x::Vector{Float64}, L::Integer)
    L == 0 && return copy(x)
    xLag = fill(NaN, length(x))
    xLag[(L+1):end] = x[1:(end-L)]
    return xLag
end

# ==========================================================================
function fit_quadratic_model_local(sample, opts)
    t = sample["t"]::Vector{Float64}
    y = sample["y"]::Vector{Float64}
    Zs = sample["Z"]::Matrix{Float64}
    n = sample["n"]::Int
    tbar = mean(t)
    ttil = t .- tbar
    X = hcat(ones(n), ttil, ttil .^ 2, Zs)
    b = X \ y
    u = y - X * b
    Vhac = newey_west_local(X, u, Int(scalar(opts["quadratic"]["hacLagMonths"])))

    tT = ttil[end]
    tm = Int(scalar(opts["quadratic"]["trailingMonths"]))
    tTail = ttil[(n-tm+1):n]
    kz = size(Zs, 2)
    zz = zeros(kz)
    g_xT = vcat(1.0, tT, tT^2, zz)
    g_xbar = vcat(1.0, mean(tTail), mean(tTail .^ 2), zz)
    g_vT = vcat(0.0, 1.0, 2 * tT, zz)
    g_vbar = vcat(0.0, 1.0, 2 * mean(tTail), zz)
    g_a = vcat(0.0, 0.0, 2.0, zz)

    ciLevel = Float64(scalar(opts["inference"]["ciLevel"]))
    est = Opts("sample" => sample, "coeff" => b, "resid" => u, "Vhac" => Vhac)
    est["position"] = summarize_delta_local(b, Vhac, g_xT, g_xbar, 1, 1, ciLevel)
    est["velocity"] = summarize_delta_local(b, Vhac, g_vT, g_vbar, 10, 10, ciLevel)
    est["acceleration"] = summarize_delta_local(b, Vhac, g_a, g_a, 100, 100, ciLevel)
    return est
end

# ==========================================================================
function summarize_delta_local(b, V, gEndpoint, gTrailing, endpointScale, trailingScale, ciLevel)
    zCrit = zcrit_from_level_local(ciLevel)
    estE = endpointScale * dot(gEndpoint, b)
    varE = endpointScale^2 * dot(gEndpoint, V * gEndpoint)
    seE = sqrt(max(varE, 0))
    estT = trailingScale * dot(gTrailing, b)
    varT = trailingScale^2 * dot(gTrailing, V * gTrailing)
    seT = sqrt(max(varT, 0))
    return Opts("endpoint" => estE, "endpoint_ci_low" => estE - zCrit * seE,
                "endpoint_ci_high" => estE + zCrit * seE, "endpoint_p" => one_sided_p_local(estE, seE),
                "trailing60" => estT, "trailing60_ci_low" => estT - zCrit * seT,
                "trailing60_ci_high" => estT + zCrit * seT, "trailing60_p" => one_sided_p_local(estT, seT))
end

zcrit_from_level_local(ciLevel) = sqrt(2) * erfinv(2 * (1 - (1 - ciLevel) / 2) - 1)

function one_sided_p_local(est, se)
    (isfinite(se) && se > 0) || return NaN
    return 1 - normcdf(est / se)
end

# ==========================================================================
"Newey-West HAC covariance with Bartlett weights 1 - l/(L+1) (literal sums, vectorised)."
function newey_west_local(X::Matrix{Float64}, u::Vector{Float64}, L::Integer)
    n, k = size(X)
    XXinv = inv(X' * X)
    S = X' * (u .^ 2 .* X)
    for ell in 1:L
        w = 1 - ell / (L + 1)
        G = X[(ell+1):n, :]' * ((u[(ell+1):n] .* u[1:(n-ell)]) .* X[1:(n-ell), :])
        S = S + w * (G + G')
    end
    V = XXinv * S * XXinv
    return 0.5 * (V + V')
end

# ==========================================================================
function make_row_local(datasetName, s)
    return Opts("Dataset" => String(datasetName), "Endpoint_Est" => s["endpoint"],
                "Endpoint_CI_Low" => s["endpoint_ci_low"], "Endpoint_CI_High" => s["endpoint_ci_high"],
                "Endpoint_P" => s["endpoint_p"], "Trailing60_Est" => s["trailing60"],
                "Trailing60_CI_Low" => s["trailing60_ci_low"], "Trailing60_CI_High" => s["trailing60_ci_high"],
                "Trailing60_P" => s["trailing60_p"])
end

const ROW_COLUMNS = ["Dataset", "Endpoint_Est", "Endpoint_CI_Low", "Endpoint_CI_High", "Endpoint_P",
                     "Trailing60_Est", "Trailing60_CI_Low", "Trailing60_CI_High", "Trailing60_P"]

"`struct2table(vertcat(rows{:}))` with MATLAB column order."
rows_to_table_local(rows) = DataFrame([c => [r[c] for r in rows] for c in ROW_COLUMNS])

# ==========================================================================
function coerce_numeric_column_local(raw::DataFrame, name::AbstractString)
    name in names(raw) || error("Unrecognized table variable name '$name'.")
    x = raw[!, name]
    if eltype(x) <: Union{Missing,Real}
        return Float64[ismissing(v) ? NaN : Float64(v) for v in x]
    end
    return Float64[(v isa Real ? Float64(v) : something(tryparse(Float64, string(v)), NaN)) for v in x]
end

"Foster-Rahmstorf translation: each dataset shifted so its 1991-2020 mean is 0.88 degC."
function rebase_temperature_series_local(temp, names_, t)
    targetMean = 0.88
    maskRef = (t .>= 1991) .& (t .< 2021)
    for nm in names_
        mu = nanmean_local(temp[nm][maskRef])
        isfinite(mu) || error(@sprintf("Cannot rebase %s: no finite values over 1991-2020.", nm))
        temp[nm] = temp[nm] .+ (targetMean - mu)
    end
    return temp
end

function nanmean_local(x)
    x = x[isfinite.(x)]
    return isempty(x) ? NaN : mean(x)
end

function nanstd_local(x)
    x = x[isfinite.(x)]
    return length(x) < 2 ? NaN : std(x)
end

end # module
