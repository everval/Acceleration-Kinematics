"""
    EstimateLocalQuadratic

Port of `engines/methods/estimate_local_quadratic.m`: trend-aware partially linear
local-quadratic (tricube by default) estimator with a trend-preserving moving-block
bootstrap and percentile intervals.

  * local polynomial regression of degree 2;
  * smooth time trends are partialled out of BOTH y and Z before estimating beta;
  * beta is re-estimated in every bootstrap draw (fixed-design linear map);
  * endpoint and trailing-average x(t), v(t), a(t), plus the average acceleration
    since `kernel.averageStartYear`.

Writes `Kernel_Table{1_Position,2_Velocity,3_Acceleration}.csv`,
`Kernel_AverageAccelerationSince2015.csv` and `Kernel_Benchmark_Output.jls`
(MATLAB: `.mat`) into `opts["outputDir"]`.

Random numbers: MATLAB seeds the global stream once with `rng(opts.seed,'twister')`
and the serial bootstrap loop draws from it across all datasets in order. The port
keeps that: one `draw_rng(opts.seed)` stream shared, in order, by the serial loops.
With `bootstrap.useParallel = true` (a `parfor` in MATLAB, not reproducible there)
draw `b` uses its own stream `draw_rng(opts.seed + b)`, so results do not depend on
the number of threads.
"""
module EstimateLocalQuadratic
using ..Compat
using LinearAlgebra, Statistics, DataFrames, Printf, Random
export estimate_local_quadratic

function estimate_local_quadratic(dataFile::AbstractString, userOpts=Opts())
    !isempty(dataFile) || error("Provide the path to the analysis panel.")
    opts = merge_opts(default_options_local(), userOpts)
    ciAlpha = opts["bootstrap"]["ciAlpha"]
    (ciAlpha isa Real || (ciAlpha isa AbstractArray && length(ciAlpha) == 1)) ||
        error("Expected input to be a scalar.")
    ciAlpha = Float64(scalar(ciAlpha))
    (isfinite(ciAlpha) && 0 < ciAlpha < 1) || error("Expected input to be in the open interval (0, 1).")
    isfile(dataFile) || error(@sprintf("Data file not found: %s", dataFile))
    mkpath_if(String(opts["outputDir"]))

    rng = draw_rng(scalar(opts["seed"]))   # rng(opts.seed,'twister')
    # parpool management dropped in the Julia port (threads via parallel_map)

    raw = readtable(dataFile)
    data = prepare_base_data_local(raw, opts)

    datasets = cellstr(opts["datasets"])
    nD = length(datasets)
    posRows = Vector{Opts}(undef, nD)
    velRows = Vector{Opts}(undef, nD)
    accRows = Vector{Opts}(undef, nD)
    detail = Opts()

    k = opts["kernel"]; bs = opts["bootstrap"]
    log_printf("Kernel benchmark: h=%.3f years, %s, B=%d, block=%d, CI %.1f%%, parallel=%s\n",
               Float64(scalar(k["bandwidthYears"])), String(k["name"]), Int(scalar(bs["B"])),
               Int(scalar(bs["blockLengthMonths"])), 100 * (1 - ciAlpha),
               tf_to_yesno_local(Bool(scalar(bs["useParallel"]))))
    for i in 1:nD
        datasetName = datasets[i]
        sample = build_sample_local(data, datasetName, opts)
        est = fit_kernel_model_local(sample, opts, rng)
        log_printf("  %s: x(T)=%.4f v(T)=%.4f a(T)=%.4f\n", datasetName,
                   est["position"]["endpoint"], est["velocity"]["endpoint"], est["acceleration"]["endpoint"])
        posRows[i] = make_row_local(datasetName, est["position"], ciAlpha)
        velRows[i] = make_row_local(datasetName, est["velocity"], ciAlpha)
        accRows[i] = make_row_local(datasetName, est["acceleration"], ciAlpha)
        detail[datasetName] = est
    end

    posTable = rows_to_table_local(posRows, ROW_COLUMNS)
    velTable = rows_to_table_local(velRows, ROW_COLUMNS)
    accTable = rows_to_table_local(accRows, ROW_COLUMNS)
    outDir = String(opts["outputDir"])
    writetable(posTable, joinpath(outDir, "Kernel_Table1_Position.csv"))
    writetable(velTable, joinpath(outDir, "Kernel_Table2_Velocity.csv"))
    writetable(accTable, joinpath(outDir, "Kernel_Table3_Acceleration.csv"))
    averageTable = DataFrame(
        "Dataset" => datasets,
        "ActualT0" => [detail[d]["actualT0"] for d in datasets],
        "EndTime" => [detail[d]["sample"]["t"][end] for d in datasets],
        "Estimate" => [detail[d]["averageAcceleration"]["estimate"] for d in datasets],
        "CI_Low" => [detail[d]["averageAcceleration"]["ci_low"] for d in datasets],
        "CI_High" => [detail[d]["averageAcceleration"]["ci_high"] for d in datasets],
        "CILevel" => fill(1 - ciAlpha, nD))
    writetable(averageTable, joinpath(outDir, "Kernel_AverageAccelerationSince2015.csv"))
    save_checkpoint(joinpath(outDir, "Kernel_Benchmark_Output.jls"), Opts("detail" => detail, "opts" => opts))

    return Opts("options" => opts, "positionTable" => posTable, "velocityTable" => velTable,
                "accelerationTable" => accTable, "detail" => detail,
                "averageAccelerationTable" => averageTable)
end

# ==========================================================================
function default_options_local()
    return Opts(
        "seed" => 12345,
        "outputDir" => joinpath(pwd(), "results_local_quadratic"),
        "datasets" => ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"],
        "rebaseData" => true,
        "covariates" => Opts("names" => ["NINO34", "volc2", "ssn"], "standardize" => true,
                             "maxLags" => [12, 12, 12], "almonDegrees" => [2, 1, 1]),
        "kernel" => Opts("bandwidthYears" => 25, "name" => "tricube", "degree" => 2,
                         "trailingMonths" => 60, "averageStartYear" => 2015),
        "bootstrap" => Opts("B" => 2000, "blockLengthMonths" => 24, "centerResiduals" => true,
                            "ciAlpha" => 0.10, "useParallel" => false, "nWorkers" => Float64[],
                            "verboseEvery" => 250))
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
    valid = isfinite.(y) .& vec(all(isfinite.(Z); dims=2))
    idx = findall(valid)
    isempty(idx) && error(@sprintf("No valid observations for dataset %s.", datasetName))
    use = idx[1]:idx[end]
    sample = Opts("name" => String(datasetName), "t" => t[use], "y" => y[use], "Z" => Z[use, :],
                  "ZNames" => zNames, "n" => length(use))
    tail = Int(scalar(opts["kernel"]["trailingMonths"]))
    if sample["n"] < tail
        error(@sprintf("Sample too short for trailing %d months in dataset %s.", tail, datasetName))
    end
    return sample
end

# ==========================================================================
function fit_kernel_model_local(sample, opts, rng::AbstractRNG)
    t = sample["t"]::Vector{Float64}
    y = sample["y"]::Vector{Float64}
    Zs = sample["Z"]::Matrix{Float64}
    n = sample["n"]::Int
    kopt = opts["kernel"]; bopt = opts["bootstrap"]
    tail = Int(scalar(kopt["trailingMonths"]))
    h = Float64(scalar(kopt["bandwidthYears"]))
    kname = String(kopt["name"])
    degree = Int(scalar(kopt["degree"]))
    B = Int(scalar(bopt["B"]))
    blockLen = Int(scalar(bopt["blockLengthMonths"]))
    ciAlpha = Float64(scalar(bopt["ciAlpha"]))
    useParallel = Bool(scalar(bopt["useParallel"]))
    verboseEvery = Int(scalar(bopt["verboseEvery"]))

    targetIdx = (n-tail+1):n
    startIdx = findfirst(t .>= Float64(scalar(kopt["averageStartYear"])))
    (startIdx !== nothing && startIdx < n) || error("Average acceleration window is empty.")
    targets = vcat(t[targetIdx], t[startIdx])

    # S(j,:) = projFull{j}.A(1,:)  (rows built one target at a time to save memory)
    S = smoother_matrix_local(t, h, kname, degree)
    # beta = argmin ||(I-S)(y-Z*beta)||^2. Columns are scaled for stability.
    Ztilde = Zs - S * Zs
    scale = sqrt.(vec(sum(Ztilde .^ 2; dims=1)))
    all(scale .> 0) || error("Covariates are unidentified after smoothing over time.")
    Zscaled = Ztilde ./ scale'
    rank_local(Zscaled) == size(Zscaled, 2) || error("Residualized covariates are rank deficient.")
    F = qr(Zscaled)
    Q = Matrix(F.Q)
    R = UpperTriangular(Matrix(F.R))
    betaMap = (R \ (Q' - Q' * S)) ./ scale
    betaHat = betaMap * y
    yAdj = y - Zs * betaHat
    xFull = S * yAdj

    proj = precompute_local_poly_projections_local(t, targets, h, kname, degree)
    m = length(targets)
    L = zeros(3 * m, n)
    for j in 1:m
        A = proj[j]["A"]::Matrix{Float64}
        A = A - (A * Zs) * betaMap
        L[j, :] = A[1, :]; L[m+j, :] = 10 .* A[2, :]; L[2*m+j, :] = 200 .* A[3, :]
    end
    theta = L * y
    xTail = theta[1:tail]; vTail = theta[m.+(1:tail)]; aTail = theta[2*m.+(1:tail)]
    point = build_estimands_local(xTail, vTail, aTail)
    dt = t[end] - t[startIdx]
    # v is degC/decade; multiply its change/year by 10 for degC/decade^2.
    avgL = 10 .* (L[m+tail, :] - L[2*m, :]) ./ dt
    statsL = vcat(L[tail, :]', mean(L[1:tail, :]; dims=1),
                  L[m+tail, :]', mean(L[m.+(1:tail), :]; dims=1),
                  L[2*m+tail, :]', mean(L[2*m.+(1:tail), :]; dims=1), avgL')
    fitted = xFull + Zs * betaHat
    resid = y - fitted
    if Bool(scalar(bopt["centerResiduals"]))
        resid = resid .- mean(resid)
    end
    # statsL incorporates betaMap: applying it to yStar refits BOTH stages.
    bootStats = fill(NaN, B, 7)
    if useParallel
        nw = isemptyopt(bopt["nWorkers"]) ? Threads.nthreads() : Int(scalar(bopt["nWorkers"]))
        seed = Int(round(Float64(scalar(opts["seed"]))))
        # parfor draws in MATLAB are not reproducible; draw b gets its own stream seed+b.
        rows = parallel_map(1:B; nworkers=nw) do b
            statsL * (fitted + moving_block_bootstrap_local(resid, blockLen, draw_rng(seed + b)))
        end
        for b in 1:B
            bootStats[b, :] = rows[b]
        end
    else
        ystar = similar(fitted)
        row = zeros(7)
        for b in 1:B
            ystar .= fitted .+ moving_block_bootstrap_local(resid, blockLen, rng)
            mul!(row, statsL, ystar)
            bootStats[b, :] = row
            if verboseEvery > 0 && mod(b, verboseEvery) == 0
                log_printf("  Bootstrap %d / %d\n", b, B)
            end
        end
    end
    est = Opts("sample" => sample, "betaHat" => betaHat, "yAdj" => yAdj, "xFull" => xFull,
               "tailTargets" => t[targetIdx], "xTail" => xTail, "vTail" => vTail, "aTail" => aTail,
               "bootstrapStats" => bootStats[:, 1:6], "actualT0" => t[startIdx])
    est["adjustment"] = "partially linear: residualize both y and Z on smooth time"
    est["diagnostics"] = Opts("residualizedDesignCondition" => cond(Zscaled),
                              "betaNormalEquation" => norm(Ztilde' * (yAdj - S * yAdj), Inf))
    est["position"] = summarize_bootstrap_estimand_local(point["position"], bootStats[:, 1], bootStats[:, 2], ciAlpha)
    est["velocity"] = summarize_bootstrap_estimand_local(point["velocity"], bootStats[:, 3], bootStats[:, 4], ciAlpha)
    est["acceleration"] = summarize_bootstrap_estimand_local(point["acceleration"], bootStats[:, 5], bootStats[:, 6], ciAlpha)
    est["averageAcceleration"] = Opts("estimate" => dot(avgL, y),
                                      "ci_low" => quantile_local(bootStats[:, 7], ciAlpha / 2),
                                      "ci_high" => quantile_local(bootStats[:, 7], 1 - ciAlpha / 2),
                                      "bootstrap" => bootStats[:, 7])
    # Keep small maps for independent validation and alternative contrasts.
    est["betaMap"] = betaMap
    est["statsMap"] = statsL
    return est
end

# ==========================================================================
"Local-quadratic projection for one target: rows give level, slope/yr, curvature/yr^2."
function local_poly_projection_local(t::Vector{Float64}, tau::Float64, h::Float64, kernelName::String)
    n = length(t)
    u = (t .- tau) ./ h
    w = kernel_weights_local(u, kernelName)
    use = w .> 0
    sw = sqrt.(w[use])
    uu = u[use]
    X = hcat(ones(length(uu)), uu, uu .^ 2)
    Xw = X .* sw
    rank_local(Xw) == 3 || error("Insufficient local support for quadratic fit.")
    F = qr(Xw)
    Q = Matrix(F.Q)
    R = UpperTriangular(Matrix(F.R))
    A = zeros(3, n)
    A[:, use] = (R \ Q') .* sw'
    A[2, :] ./= h
    A[3, :] ./= h^2
    return A
end

function precompute_local_poly_projections_local(t, targets, h, kernelName, degree)
    degree != 2 && error("This implementation currently expects local polynomial degree = 2.")
    return [Opts("target" => tau, "A" => local_poly_projection_local(t, Float64(tau), h, kernelName))
            for tau in targets]
end

"Rows of the full-sample smoother, `S(j,:) = projFull{j}.A(1,:)`."
function smoother_matrix_local(t, h, kernelName, degree)
    degree != 2 && error("This implementation currently expects local polynomial degree = 2.")
    n = length(t)
    S = zeros(n, n)
    for j in 1:n
        S[j, :] = view(local_poly_projection_local(t, t[j], h, kernelName), 1, :)
    end
    return S
end

function kernel_weights_local(u::Vector{Float64}, kernelName::AbstractString)
    k = lowercase(strip(kernelName))
    if k == "gaussian"
        return exp.(-0.5 .* u .^ 2)
    elseif k == "epanechnikov"
        return 0.75 .* max.(1 .- u .^ 2, 0)
    elseif k == "tricube"
        return [abs(x) < 1 ? (1 - abs(x)^3)^3 : 0.0 for x in u]
    else
        error(@sprintf("Unknown kernel: %s", kernelName))
    end
end

"MATLAB `rank`: singular values above max(size(A))*eps(norm(A))."
function rank_local(A::AbstractMatrix)
    s = svdvals(A)
    isempty(s) && return 0
    tol = maximum(size(A)) * eps(maximum(s))
    return count(>(tol), s)
end

function build_estimands_local(xTail, vTail, aTail)
    return Opts("position" => Opts("endpoint" => xTail[end], "trailing60" => mean(xTail)),
                "velocity" => Opts("endpoint" => vTail[end], "trailing60" => mean(vTail)),
                "acceleration" => Opts("endpoint" => aTail[end], "trailing60" => mean(aTail)))
end

function summarize_bootstrap_estimand_local(pointStruct, endpointBoot, trailingBoot, alpha)
    return Opts("endpoint" => pointStruct["endpoint"], "trailing60" => pointStruct["trailing60"],
                "endpoint_ci_low" => quantile_local(endpointBoot, alpha / 2),
                "endpoint_ci_high" => quantile_local(endpointBoot, 1 - alpha / 2),
                "endpoint_p" => (1 + count(<=(0), endpointBoot)) / (length(endpointBoot) + 1),
                "trailing60_ci_low" => quantile_local(trailingBoot, alpha / 2),
                "trailing60_ci_high" => quantile_local(trailingBoot, 1 - alpha / 2),
                "trailing60_p" => (1 + count(<=(0), trailingBoot)) / (length(trailingBoot) + 1))
end

function make_row_local(datasetName, s, ciAlpha)
    return Opts("Dataset" => String(datasetName), "Endpoint_Est" => s["endpoint"],
                "Endpoint_CI_Low" => s["endpoint_ci_low"], "Endpoint_CI_High" => s["endpoint_ci_high"],
                "Endpoint_P" => s["endpoint_p"], "Trailing60_Est" => s["trailing60"],
                "Trailing60_CI_Low" => s["trailing60_ci_low"], "Trailing60_CI_High" => s["trailing60_ci_high"],
                "Trailing60_P" => s["trailing60_p"], "CILevel" => 1 - ciAlpha)
end

const ROW_COLUMNS = ["Dataset", "Endpoint_Est", "Endpoint_CI_Low", "Endpoint_CI_High", "Endpoint_P",
                     "Trailing60_Est", "Trailing60_CI_Low", "Trailing60_CI_High", "Trailing60_P", "CILevel"]

"`struct2table(vertcat(rows{:}))` with MATLAB column order."
rows_to_table_local(rows, cols) = DataFrame([c => [r[c] for r in rows] for c in cols])

"Trend-preserving moving-block bootstrap: `randi(numel(starts))` -> `rand(rng, 1:nStarts)`."
function moving_block_bootstrap_local(x::Vector{Float64}, blockLen::Int, rng::AbstractRNG)
    n = length(x)
    nStarts = n - blockLen + 1
    nBlocks = cld(n, blockLen)
    draw = Vector{Int}(undef, nBlocks)
    for i in 1:nBlocks
        draw[i] = rand(rng, 1:nStarts)
    end
    xStar = Vector{Float64}(undef, n)
    k = 0
    @inbounds for i in 1:nBlocks
        for r in 0:(blockLen-1)
            k += 1
            k > n && break
            xStar[k] = x[draw[i]+r]
        end
    end
    return xStar
end

"Linear-interpolation quantile (type-7) on finite values; NaN when none."
function quantile_local(x, p)
    x = sort(x[isfinite.(x)])
    isempty(x) && return NaN
    n = length(x)
    pos = 1 + (n - 1) * p
    lo = floor(Int, pos)
    hi = ceil(Int, pos)
    lo == hi && return x[lo]
    w = pos - lo
    return (1 - w) * x[lo] + w * x[hi]
end

tf_to_yesno_local(tf) = tf ? "yes" : "no"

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
