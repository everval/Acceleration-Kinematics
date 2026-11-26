# Independent numerical checks (Julia port of validation/check_numerics.py).
#
# Run from any directory:
#     julia --project=<package root>/julia <package root>/julia/audit/check_numerics.jl
#
# Like the Python audit, this deliberately does not use the replication engines: it
# refits the quadratic, changepoint and local-quadratic estimators from scratch on
# the frozen monthly inputs and checks them, the saved fit paths, crossing dates and
# simulation summaries against outputs/saved.

using CSV, DataFrames, LinearAlgebra, Statistics, Printf

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const SAVED = joinpath(ROOT, "outputs", "saved")
const EMP = joinpath(SAVED, "empirical")
const METHODS = ["ss", "kernel", "quadratic", "changepoint"]
const OBJECTS = ["x", "v", "a", "average_a"]
const RECORDS = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5", "Mean"]

# --- helpers ------------------------------------------------------------------

"Read a CSV with numeric missing values as NaN (pandas semantics)."
function read_csv(path)
    df = CSV.read(path, DataFrame; missingstring=["", "NaN", "NA"], stringtype=String)
    for name in names(df)
        T = nonmissingtype(eltype(df[!, name]))
        if T <: Real
            df[!, name] = Float64[ismissing(v) ? NaN : Float64(v) for v in df[!, name]]
        end
    end
    return df
end

"numpy.testing.assert_allclose(actual, expected, rtol=0, atol=atol), NaNs equal."
function check_close(actual, expected; atol=1e-8)
    a = collect(Float64, vcat(actual))
    e = collect(Float64, vcat(expected))
    length(a) == length(e) || error("Shape mismatch: $(length(a)) vs $(length(e))")
    for (x, y) in zip(a, e)
        (isnan(x) && isnan(y)) && continue
        abs(x - y) <= atol || error(@sprintf("Not close: %.15g vs %.15g (atol %.1e)", x, y, atol))
    end
    return true
end

"pandas Series.std(): sample standard deviation ignoring NaN."
nanstd(x) = std(filter(!isnan, x))
nanmean(x) = mean(filter(!isnan, x))

"pandas shift(j): lag by j with NaN fill."
shift(v, j) = j == 0 ? copy(v) : vcat(fill(NaN, j), v[1:end-j])

lstsq(X, y) = X \ y   # QR least squares; matches numpy lstsq for full-rank X

# --- estimators (independent re-implementations) --------------------------------

function refit_benchmarks(t, y, z)
    mask = t .>= 1970
    t, y, z = t[mask], y[mask], z[mask, :]
    u = t .- mean(t)
    n = length(t)
    base = hcat(ones(n), u, z)
    quadratic = hcat(base, u .^ 2)
    b = lstsq(quadratic, y)
    q = [b[1] + b[2] * u[end] + b[end] * u[end]^2, 10 * (b[2] + 2 * b[end] * u[end]), 200 * b[end], 200 * b[end]]
    # Residualize each candidate hinge against the shared regressors.
    knots = t[61:end-60]
    hinges = max.(t .- knots', 0.0)
    basis = Matrix(qr(base).Q)[:, 1:size(base, 2)]
    residual = hinges .- basis * (basis' * hinges)
    k = argmax(vec((residual' * y) .^ 2 ./ sum(residual .^ 2; dims=1)'))
    b = lstsq(hcat(base, hinges[:, k]), y)
    c = [b[1] + b[2] * u[end] + b[end] * hinges[end, k], 10 * (b[2] + b[end]), 0.0,
         10 * b[end] * (knots[k] > t[end-120])]
    return q, c, knots[k]
end

function local_quadratic(t, values)
    n, m = size(values)
    fitted = Array{Float64}(undef, n, 3, m)
    for i in 1:n
        u = (t .- t[i]) ./ 25
        keep = abs.(u) .< 1
        u = u[keep]
        w = sqrt.((1 .- abs.(u) .^ 3) .^ 3)
        X = hcat(ones(length(u)), u, u .* u) .* w
        fitted[i, :, :] = lstsq(X, values[keep, :] .* w)
    end
    return fitted
end

# --- checks ----------------------------------------------------------------------

function target(fit, record, method)
    rows = fit[(fit.Dataset .== record) .& (fit.Method .== method), :]
    return rows[[findfirst(==(o), rows.Object) for o in OBJECTS], :]
end

function check_empirical()
    raw = read_csv(joinpath(ROOT, "data", "Monthly_HadISST.csv"))
    allfit = read_csv(joinpath(EMP, "Empirical_Results.csv"))
    fit = allfit[allfit.Specification .== "monthly", :]
    @assert nrow(fit) == 96 && !any(nonunique(fit, [:Dataset, :Method, :Object]))

    base = (raw.t .>= 1991) .& (raw.t .< 2021)
    values = Dict(r => raw[!, r] .- nanmean(raw[base, r]) .+ 0.88 for r in RECORDS)
    mean_of(rs, i) = mean(values[r][i] for r in rs)          # skipna=False
    meanrec = [raw.t[i] >= 1940 ? mean_of(RECORDS[1:5], i) : mean_of(RECORDS[1:4], i) for i in 1:nrow(raw)]
    check_close(meanrec, values["Mean"])

    cols = Vector{Vector{Float64}}()
    for (name, degree) in [("NINO34", 2), ("volc2", 1), ("ssn", 1)]
        v = (raw[!, name] .- nanmean(raw[!, name])) ./ nanstd(raw[!, name])
        lags = hcat((shift(v, j) for j in 0:12)...)
        for power in 0:degree
            push!(cols, lags * ((collect(0:12) ./ 12) .^ power))
        end
    end
    z = hcat(cols...)

    for record in RECORDS
        keep = isfinite.(values[record]) .& vec(all(isfinite.(z); dims=2))
        t, y, reg = raw.t[keep], values[record][keep], z[keep, :]
        q, c, knot = refit_benchmarks(t, y, reg)
        check_close(q, target(fit, record, "quadratic").Estimate)
        check_close(c, target(fit, record, "changepoint").Estimate)
        check_close(knot, target(fit, record, "changepoint").BreakDate[1])

        stacked = hcat(y, reg)
        smooth = local_quadratic(t, stacked)
        partial = stacked .- smooth[:, 1, :]
        beta = lstsq(partial[:, 2:end], partial[:, 1])
        coeff = smooth[:, :, 1] .- reshape(sum(smooth[:, :, 2:end] .* reshape(beta, 1, 1, :); dims=3), :, 3)
        level, rate, accel = coeff[:, 1], coeff[:, 2] .* 10 ./ 25, coeff[:, 3] .* 200 ./ 25^2
        check_close([level[end], rate[end], accel[end], rate[end] - rate[end-120]], target(fit, record, "kernel").Estimate)

        for m in METHODS
            sub = m == "ss" ? "validated_monthly" : "reporting"
            path = read_csv(joinpath(EMP, sub, "$(record)_$(m)_paths.csv"))
            check_close(path.t[end], t[end])
            check_close([path.x[end], path.v[end], path.a[end], path.v[end] - path.v[end-120]], target(fit, record, m).Estimate)
        end
        rates = fit[(fit.Dataset .== record) .& (fit.Object .== "v"), :]
        rate(m) = rates.Estimate[findfirst(==(m), rates.Method)]
        @assert min(rate("ss"), rate("kernel")) > max(rate("quadratic"), rate("changepoint"))
    end

    velocity = read_csv(joinpath(EMP, "reporting", "VelocityModel_Comparison.csv"))
    @assert nrow(velocity) == 5
    for m in ["quadratic", "changepoint"]
        for (d, alt) in zip(velocity.Dataset, velocity.AlternativeRate)
            r = fit[(fit.Method .== m) .& (fit.Object .== "v") .& (fit.Dataset .== d), :Estimate]
            @assert alt > only(r)
        end
    end
    check_close(mean(velocity.AlternativeRate), 0.389; atol=0.0005)

    meanfit = fit[fit.Dataset .== "Mean", :]
    endpoint = only(unique(meanfit.EndTime))
    est(m, o) = only(meanfit[(meanfit.Method .== m) .& (meanfit.Object .== o), :Estimate])
    for (threshold, expected) in [(1.5, [2030.9, 2028.7, 2028.5, 2028.4, 2027.5, 2027.5]),
                                  (2.0, [2046.7, 2042.9, 2039.7, 2037.5, 2037.5, 2035.7])]
        for (mode, m, date) in zip(["fit", "fit", "flat", "fit", "flat", "fit"],
                                   ["quadratic", "changepoint", "ss", "ss", "kernel", "kernel"], expected)
            x, v = est(m, "x"), est(m, "v")
            a = mode == "flat" ? 0.0 : est(m, "a")
            gap = threshold - x
            year = endpoint + 20 * gap / (v + sqrt(v^2 + 2 * a * gap))
            check_close(year, date; atol=0.05)
        end
    end
    println("PASS: 18 independent monthly fits, all 24 path endpoints and paired decade contrasts, lower-order smoother, 12 crossing dates.")
end

function check_simulations()
    sim = joinpath(SAVED, "simulations")
    accuracy = read_csv(joinpath(sim, "accuracy", "AccuracySummary.csv"))
    @assert nrow(accuracy) == 80 && all(accuracy.Valid .== 1000)
    wins = combine(groupby(accuracy, [:DGP, :Estimand]), sdf -> sdf[argmin(sdf.RMSE), :])
    @assert count(==("ss"), wins.Method) == 16
    @assert all(wins[wins.Estimand .== "v_T", :Method] .== "ss")

    for (folder, methods) in [("smooth_coverage", METHODS), ("reference_coverage", ["quadratic", "changepoint"])]
        dir = joinpath(sim, folder)
        if folder == "smooth_coverage"
            rows = read_csv(joinpath(dir, "CoverageReplications.csv"))
            summary = read_csv(joinpath(dir, "CoverageSummary.csv"))
            tails = ["LowerMiss", "UpperMiss"]
        else
            rows = vcat([read_csv(joinpath(dir, "$(m)_truth.csv")) for m in methods]...; cols=:union)
            summary = read_csv(joinpath(dir, "Summary.csv"))
            tails = ["LowerAboveTruth", "UpperBelowTruth"]
        end
        @assert nrow(rows) == 400 * 4 * length(methods) && nrow(summary) == 4 * length(methods)
        for s in eachrow(summary)
            g = rows[(rows.Method .== s.Method) .& (rows.Estimand .== s.Estimand), :]
            @assert Set(g.Replication) == Set(1.0:400.0) && all(g.Success .== 1)
            if s.Method == "changepoint" && s.Estimand == "a_T"
                @assert all(isnan, g.Low) && all(isnan, g.High) && isnan(s.Coverage)
                continue
            end
            @assert all(isfinite, Matrix(g[:, [:Truth, :Low, :High]])) && all(g.Low .<= g.High)
            left, right = g.Truth .< g.Low, g.Truth .> g.High
            p = mean(.!(left .| right))
            check_close([p, sqrt(p * (1 - p) / 400), mean(left), mean(right)],
                        [s.Coverage, s.CoverageMCSE, s[tails[1]], s[tails[2]]])
        end
    end
    println("PASS: accuracy ranking and coverage, sampling errors and both tails reconstructed from 9,600 estimator/estimand/replication rows.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_empirical()
    check_simulations()
end
