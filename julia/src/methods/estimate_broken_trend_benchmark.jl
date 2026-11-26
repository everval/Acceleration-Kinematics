"""
    EstimateBrokenTrendBenchmark

Port of `engines/methods/estimate_broken_trend_benchmark.m`: parametric broken-trend
benchmark with a grid-searched single changepoint,

    y_t = alpha + beta*ttil + dBeta*max(ttil - tc_ttil, 0) + gamma'z_t + u_t,

tc minimising the SSE over the admissible grid; Newey-West HAC inference conditional
on the selected break. Writes `BrokenTrend_Table{1_Position,2_Velocity,3_SlopeChange,
4_BreakDate}.csv` and `BrokenTrend_Benchmark_Output.jls` (MATLAB: `.mat`).
"""
module EstimateBrokenTrendBenchmark
using ..Compat
using LinearAlgebra, Statistics, DataFrames, Printf
using SpecialFunctions: erfinv
export estimate_broken_trend_benchmark

function estimate_broken_trend_benchmark(dataFile::AbstractString, userOpts=Opts())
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
    jumpRows = Vector{Opts}(undef, nD)
    breakRows = Vector{Opts}(undef, nD)
    detail = Opts()

    br = opts["broken"]
    log_printf("Broken-trend benchmark: start=%.0f, minSeg=%d, step=%d, HAC L=%d\n",
               Float64(scalar(br["windowStartYear"])), Int(scalar(br["minSegmentMonths"])),
               Int(scalar(br["candidateStepMonths"])), Int(scalar(br["hacLagMonths"])))
    for i in 1:nD
        datasetName = datasets[i]
        sample = build_sample_local(data, datasetName, opts)
        est = fit_broken_trend_model_local(sample, opts)
        log_printf("  %s: break=%s x(T)=%.4f v(T)=%.4f dv=%.4f\n", datasetName, est["breakDateString"],
                   est["position"]["endpoint"], est["velocity"]["endpoint"], est["slopeChange"]["estimate"])
        posRows[i] = make_row_local(datasetName, est["position"])
        velRows[i] = make_row_local(datasetName, est["velocity"])
        jumpRows[i] = make_jump_row_local(datasetName, est["slopeChange"])
        breakRows[i] = make_break_row_local(datasetName, est)
        detail[datasetName] = est
    end

    posTable = rows_to_table_local(posRows, ROW_COLUMNS)
    velTable = rows_to_table_local(velRows, ROW_COLUMNS)
    jumpTable = rows_to_table_local(jumpRows, ["Dataset", "SlopeChange_Est", "SlopeChange_CI_Low", "SlopeChange_CI_High"])
    breakTable = rows_to_table_local(breakRows, ["Dataset", "BreakDate_DecimalYear", "BreakDate_YearMonth", "SSE_At_Break"])
    outDir = String(opts["outputDir"])
    writetable(posTable, joinpath(outDir, "BrokenTrend_Table1_Position.csv"))
    writetable(velTable, joinpath(outDir, "BrokenTrend_Table2_Velocity.csv"))
    writetable(jumpTable, joinpath(outDir, "BrokenTrend_Table3_SlopeChange.csv"))
    writetable(breakTable, joinpath(outDir, "BrokenTrend_Table4_BreakDate.csv"))
    save_checkpoint(joinpath(outDir, "BrokenTrend_Benchmark_Output.jls"), Opts("detail" => detail, "opts" => opts))

    return Opts("options" => opts, "positionTable" => posTable, "velocityTable" => velTable,
                "slopeChangeTable" => jumpTable, "breakTable" => breakTable, "detail" => detail)
end

# ==========================================================================
function default_options_local()
    return Opts(
        "outputDir" => joinpath(pwd(), "results_broken_trend_benchmark"),
        "datasets" => ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"],
        "rebaseData" => true,
        "covariates" => Opts("names" => ["NINO34", "volc2", "ssn"], "standardize" => true,
                             "maxLags" => [12, 12, 12], "almonDegrees" => [2, 1, 1]),
        "broken" => Opts("windowStartYear" => 1970,   # more natural for a broken-trend benchmark
                         "trailingMonths" => 60, "hacLagMonths" => 24,
                         "minSegmentMonths" => 60,    # minimum observations on each side of break
                         "candidateStepMonths" => 1), # search every month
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
function build_sample_local(data, datasetName::AbstractString, opts)
    y = data["temp"][datasetName]::Vector{Float64}
    t = data["t"]::Vector{Float64}
    Z, zNames = build_almon_design_local(data["covariates"], cellstr(opts["covariates"]["names"]),
                                         numvec(opts["covariates"]["maxLags"]),
                                         numvec(opts["covariates"]["almonDegrees"]))
    startYear = Float64(scalar(opts["broken"]["windowStartYear"]))
    valid = isfinite.(y) .& vec(all(isfinite.(Z); dims=2)) .& (t .>= startYear)
    idx = findall(valid)
    isempty(idx) && error(@sprintf("No valid observations for dataset %s in broken-trend window.", datasetName))
    use = idx[1]:idx[end]
    sample = Opts("name" => String(datasetName), "t" => t[use], "y" => y[use], "Z" => Z[use, :],
                  "ZNames" => zNames, "n" => length(use))
    tm = Int(scalar(opts["broken"]["trailingMonths"]))
    minSeg = Int(scalar(opts["broken"]["minSegmentMonths"]))
    if sample["n"] < max(tm, 2 * minSeg + 1)
        error(@sprintf("Broken-trend sample too short for dataset %s.", datasetName))
    end
    return sample
end

# ==========================================================================
function fit_broken_trend_model_local(sample, opts)
    t = sample["t"]::Vector{Float64}
    y = sample["y"]::Vector{Float64}
    Zs = sample["Z"]::Matrix{Float64}
    n = sample["n"]::Int
    tRef = mean(t)
    ttil = t .- tRef
    minSeg = Int(scalar(opts["broken"]["minSegmentMonths"]))
    step = Int(scalar(opts["broken"]["candidateStepMonths"]))
    candIdx = collect((minSeg+1):step:(n-minSeg))
    nCand = length(candIdx)
    nCand < 1 && error(@sprintf("No admissible candidate break dates for dataset %s.", sample["name"]))

    sse = fill(NaN, nCand)
    bAll = Vector{Vector{Float64}}(undef, nCand)
    X = hcat(ones(n), ttil, zeros(n), Zs)
    for j in 1:nCand
        tcTil = ttil[candIdx[j]]
        @inbounds for r in 1:n
            X[r, 3] = max(0.0, ttil[r] - tcTil)
        end
        b = X \ y
        u = y - X * b
        sse[j] = sum(abs2, u)
        bAll[j] = b
    end

    jStar = argmin(sse)   # first minimum, as MATLAB min
    idxStar = candIdx[jStar]
    tc = t[idxStar]
    tcTil = ttil[idxStar]
    X = hcat(ones(n), ttil, max.(0.0, ttil .- tcTil), Zs)
    b = X \ y
    u = y - X * b
    Vhac = newey_west_local(X, u, Int(scalar(opts["broken"]["hacLagMonths"])))

    tT = ttil[end]
    tm = Int(scalar(opts["broken"]["trailingMonths"]))
    tTail = ttil[(n-tm+1):n]
    hingeT = max(0.0, tT - tcTil)
    hingeTail = max.(0.0, tTail .- tcTil)
    zz = zeros(size(Zs, 2))
    g_xT = vcat(1.0, tT, hingeT, zz)
    g_xbar = vcat(1.0, mean(tTail), mean(hingeTail), zz)
    # v(t) = beta + dBeta * 1{t > tc}
    iT = Float64(tT > tcTil)
    iTail = Float64.(tTail .> tcTil)
    g_vT = vcat(0.0, 1.0, iT, zz)
    g_vbar = vcat(0.0, 1.0, mean(iTail), zz)
    # Discrete slope change Delta v = dBeta
    g_jump = vcat(0.0, 0.0, 1.0, zz)

    ciLevel = Float64(scalar(opts["inference"]["ciLevel"]))
    est = Opts("sample" => sample, "tRef" => tRef, "breakIndex" => idxStar, "breakDate" => tc,
               "breakDateString" => decimal_year_to_string_local(tc),
               "candidateBreakDates" => t[candIdx], "sseProfile" => sse,
               "coeff" => b, "resid" => u, "Vhac" => Vhac)
    est["position"] = summarize_delta_local(b, Vhac, g_xT, g_xbar, 1, 1, ciLevel)
    est["velocity"] = summarize_delta_local(b, Vhac, g_vT, g_vbar, 10, 10, ciLevel)
    est["slopeChange"] = summarize_jump_local(b, Vhac, g_jump, 10, ciLevel)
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
                "endpoint_ci_high" => estE + zCrit * seE, "endpoint_se" => seE,
                "trailing60" => estT, "trailing60_ci_low" => estT - zCrit * seT,
                "trailing60_ci_high" => estT + zCrit * seT, "trailing60_se" => seT)
end

function summarize_jump_local(b, V, g, scale, ciLevel)
    zCrit = zcrit_from_level_local(ciLevel)
    est = scale * dot(g, b)
    se = sqrt(max(scale^2 * dot(g, V * g), 0))
    return Opts("estimate" => est, "ci_low" => est - zCrit * se, "ci_high" => est + zCrit * se, "se" => se)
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

zcrit_from_level_local(ciLevel) = sqrt(2) * erfinv(2 * (1 - (1 - ciLevel) / 2) - 1)

# ==========================================================================
function make_row_local(datasetName, s)
    return Opts("Dataset" => String(datasetName), "Endpoint_Est" => s["endpoint"],
                "Endpoint_CI_Low" => s["endpoint_ci_low"], "Endpoint_CI_High" => s["endpoint_ci_high"],
                "Trailing60_Est" => s["trailing60"], "Trailing60_CI_Low" => s["trailing60_ci_low"],
                "Trailing60_CI_High" => s["trailing60_ci_high"])
end

const ROW_COLUMNS = ["Dataset", "Endpoint_Est", "Endpoint_CI_Low", "Endpoint_CI_High",
                     "Trailing60_Est", "Trailing60_CI_Low", "Trailing60_CI_High"]

function make_jump_row_local(datasetName, s)
    return Opts("Dataset" => String(datasetName), "SlopeChange_Est" => s["estimate"],
                "SlopeChange_CI_Low" => s["ci_low"], "SlopeChange_CI_High" => s["ci_high"])
end

function make_break_row_local(datasetName, est)
    # Literal port: MATLAB indexes sseProfile(breakIndex - candidateIndex), which is
    # minSegmentMonths when the step is 1 (not the SSE at the selected break).
    shift = opts_index_shift_local(est)
    isnan(shift) && error("Index exceeds the number of array elements.")
    return Opts("Dataset" => String(datasetName), "BreakDate_DecimalYear" => est["breakDate"],
                "BreakDate_YearMonth" => est["breakDateString"],
                "SSE_At_Break" => est["sseProfile"][est["breakIndex"] - Int(shift)])
end

"Helper to map breakIndex back to the candidate-break vector index."
function opts_index_shift_local(est)
    idx0 = findfirst(abs.(est["candidateBreakDates"] .- est["breakDate"]) .< 1e-10)
    return idx0 === nothing ? NaN : Float64(idx0)
end

"`struct2table(vertcat(rows{:}))` with MATLAB column order."
rows_to_table_local(rows, cols) = DataFrame([c => [r[c] for r in rows] for c in cols])

function decimal_year_to_string_local(t)
    yr = floor(t)
    mo = floor((t - yr) * 12) + 1
    mo = max(1, min(12, mo))
    return @sprintf("%04d-%02d", Int(yr), Int(mo))
end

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
