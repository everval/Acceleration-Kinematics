# Numerical tables and display panels shared by saved and re-estimated modes
# (port of matlab/private/{paper_table,continuation_results}.m).
#
# A display panel is `(title, headers, cells)`: `cells` is a Matrix{String} of
# already formatted entries; a leading `*` marks a bold cell.

const DS = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"]
const MS = ["ss", "kernel", "quadratic", "changepoint"]
const OB = ["x", "v", "a", "average_a"]
const OT = ["Warming level (degrees C)", "Warming rate (degrees C / decade)",
            "Acceleration (degrees C / decade^2)",
            "Past-decade average acceleration (degrees C / decade^2)"]

const Panel = Tuple{String,Vector{String},Matrix{String}}

method_name(m) = Dict("ss" => "Semiparametric", "kernel" => "Nonparametric",
                      "quadratic" => "Quadratic", "changepoint" => "Changepoint")[m]
dataset_name(d) = Dict("NASA" => "NASA", "NOAA" => "NOAA", "HadCRU" => "HadCRUT5",
                       "Berk" => "Berkeley Earth", "ERA5" => "ERA5", "Mean" => "Arithmetic mean")[d]

"MATLAB `round(v,d)` (ties away from zero)."
mround(v::Real, d::Integer) = round(v, RoundNearestTiesAway; digits=d)

"Fixed-point text with `d` decimals; non-finite values become `--` (MATLAB `fmt`)."
function fmt(v::Real, d::Integer=3)
    isfinite(v) || return "--"
    v = mround(v, d)
    v == 0 && (v = 0.0)                       # no negative zero
    return Printf.format(Printf.Format("%.$(d)f"), v)
end

sci(v::Real) = @sprintf("%.3e", v)
"Format like MATLAB `string(x)` for the short numbers used in headers (0.75, 1, 1950)."
gstr(x::Real) = @sprintf("%g", x)

"Exactly one matching row (MATLAB `assert(height(z)==1)`)."
function one(df::AbstractDataFrame, mask)
    z = df[mask, :]
    nrow(z) == 1 || error("Expected exactly one row, found $(nrow(z)).")
    return z[1, :]
end

"Format every cell of a table: numbers to `d` decimals, text as is."
function tabcells(T::AbstractDataFrame, d::Integer)
    rows = Matrix{String}(undef, nrow(T), ncol(T))
    for j in 1:nrow(T), k in 1:ncol(T)
        v = T[j, k]
        rows[j, k] = v isa Real ? fmt(v, d) : string(v)
    end
    return rows
end

function method_header(ms)
    heads = ["Dataset"]
    for m in ms
        push!(heads, method_name(m) * " estimate", method_name(m) * " 90% interval")
    end
    return heads
end

function interval(z)
    (isfinite(z.CILow) && isfinite(z.CIHigh)) || return "--"
    lo = fmt(z.CILow); hi = fmt(z.CIHigh)
    0 < abs(z.CILow) < 0.0005 && (lo = fmt(z.CILow, 4))
    0 < abs(z.CIHigh) < 0.0005 && (hi = fmt(z.CIHigh, 4))
    return "[$lo, $hi]"
end

function method_rows(T::AbstractDataFrame, names, ms, cross::Bool)
    rows = fill("", length(names) + cross, 1 + 2 * length(ms))
    for (j, name) in enumerate(names)
        rows[j, 1] = dataset_name(name)
        for (k, m) in enumerate(ms)
            z = one(T, (T.Dataset .== name) .& (T.Method .== m))
            rows[j, 2k] = fmt(z.Estimate)
            rows[j, 2k+1] = interval(z)
        end
    end
    if cross
        rows[end, 1] = "Cross-dataset mean"
        for (k, m) in enumerate(ms)
            z = T[(T.Method .== m) .& in.(T.Dataset, Ref(DS)), :]
            nrow(z) == 5 || error("Cross-dataset mean needs five records.")
            rows[end, 2k] = fmt(mean(z.Estimate))
            rows[end, 2k+1] = "--"
        end
    end
    return rows
end

"""
    continuation_results(empirical, threshold) -> DataFrame

Conditional crossing of `threshold` by the mean record, starting at each model's own
endpoint (constant acceleration, or constant rate where the label says so).
"""
function continuation_results(empirical::AbstractString, threshold::Real)
    fit = readtable(joinpath(empirical, "Empirical_Results.csv"))
    fit = fit[(fit.Specification .== "monthly") .& (fit.Dataset .== "Mean"), :]
    methods = ["quadratic", "changepoint", "ss", "ss", "kernel", "kernel"]
    labels = ["Quadratic continuation", "Changepoint continuation",
              "Semiparametric, constant rate", "Semiparametric, constant acceleration",
              "Nonparametric, constant rate", "Nonparametric, constant acceleration"]
    r = DataFrame(Continuation=labels, Method=methods, Endpoint=NaN, Level=NaN,
                  Rate=NaN, Acceleration=NaN, CrossingYear=NaN)
    for j in 1:nrow(r)
        rows = fit[fit.Method .== methods[j], :]
        (nrow(rows) == 4 && length(unique(rows.Object)) == 4 && length(unique(rows.EndTime)) == 1) ||
            error("Unexpected endpoint rows for $(methods[j]).")
        get(o) = only(rows.Estimate[rows.Object .== o])
        x, v, a = get("x"), get("v"), get("a")
        endswith(labels[j], "constant rate") && (a = 0.0)
        endpoint = rows.EndTime[1]
        gap = threshold - x
        disc = v^2 + 2a * gap
        year = NaN
        if gap <= 0
            year = endpoint
        elseif disc >= 0 && v + sqrt(disc) > 0
            year = endpoint + 20gap / (v + sqrt(disc))
        end
        r[j, [:Endpoint, :Level, :Rate, :Acceleration, :CrossingYear]] = (endpoint, x, v, a, year)
    end
    return r
end

"""
    paper_table(item, source) -> (values::DataFrame, panels::Vector{Panel})

Build the numerical table (`values`, written unrounded to CSV) and the display
panels of a supplementary table from a results folder laid out like `outputs/saved`.
"""
function paper_table(item::AbstractString, source::AbstractString)
    n = parse(Int, item[7:end])
    e = joinpath(source, "empirical")
    rd(parts...) = readtable(joinpath(parts...))
    P = Panel[]
    local r::DataFrame
    if n in (1, 9, 16)
        ms = MS; names = [DS; "Mean"]
        if n == 1
            r = rd(e, "Empirical_Results.csv"); r = r[r.Specification .== "monthly", :]
        elseif n == 9
            r = rd(e, "Annual_Results.csv"); names = DS
        else
            r = rd(source, "no_covariates", "Endpoint_Summary.csv"); ms = ["ss"]
        end
        for k in 1:4
            z = r[r.Object .== OB[k], :]
            push!(P, (OT[k], method_header(ms), method_rows(z, names, ms, n != 16)))
        end
    elseif n in (2, 3)
        r = continuation_results(e, n == 2 ? 1.5 : 2.0)
        z = r[:, [:Continuation, :Level, :Rate, :Acceleration, :CrossingYear]]
        rows = tabcells(z, 3)
        rows[:, 5] .= fmt.(z.CrossingYear, 1)
        push!(P, ("", ["Continuation", "Level", "Rate", "Acceleration", "Crossing year"], rows))
    elseif n == 4
        r = rd(source, "simulations", "accuracy", "DGPTruth.csv")
        push!(P, ("", ["DGP", "Level", "Rate", "Acceleration", "Average acceleration"], tabcells(r, 3)))
    elseif n in (5, 6)
        r = rd(source, "simulations", "accuracy", "AccuracySummary.csv")
        all(r.Valid .== 1000) || error("Accuracy table requires all 1000 replications per DGP.")
        keys = ["x_T", "v_T", "a_T", "average_a_past_decade"]
        dgps = ["zero", "ramp", "NASA_smoothed", "NASA_quadratic", "NASA_changepoint"]
        for k in 1:4
            rows = fill("", 5, 5)
            for (j, dgp) in enumerate(dgps)
                rows[j, 1] = dgp
                v = r[(r.DGP .== dgp) .& (r.Estimand .== keys[k]), :]
                for m in 1:4
                    z = one(v, v.Method .== MS[m])
                    if n == 5
                        rows[j, m+1] = fmt(z.RMSE)
                        z.RMSE == minimum(v.RMSE) && (rows[j, m+1] = "*" * rows[j, m+1])
                    else
                        rows[j, m+1] = fmt(z.Bias) * " (" * fmt(z.BiasMCSE) * ")"
                    end
                end
            end
            push!(P, (OT[k], ["DGP", "Semiparametric", "Nonparametric", "Quadratic", "Changepoint"], rows))
        end
    elseif n in (7, 8)
        if n == 7
            r = rd(source, "simulations", "smooth_coverage", "CoverageSummary.csv")
            (all((r.Returned .== 400) .& (r.B .== 399)) && nrow(r) == 16) || error("Incomplete Table S7 inputs.")
            count = r.ValidIntervals; methods = MS
            lo, hi = "LowerMiss", "UpperMiss"
        else
            r = rd(source, "simulations", "reference_coverage", "Summary.csv")
            (all((r.Returned .== 400) .& (r.Failed .== 0)) && nrow(r) == 8) || error("Incomplete Table S8 inputs.")
            count = r.Intervals; methods = ["quadratic", "changepoint"]
            lo, hi = "LowerAboveTruth", "UpperBelowTruth"
            r = r[:, ["Design", "Method", "Estimand", "Returned", "Failed", "Intervals",
                      "Coverage", "CoverageMCSE", lo, hi]]
        end
        structural = (r.Method .== "changepoint") .& (r.Estimand .== "a_T")
        (sum(structural) == 1 && all(count[.!structural] .== 400) && all(count[structural] .== 0)) ||
            error("Unexpected interval counts.")
        for m in methods
            z = r[r.Method .== m, ["Estimand", "Coverage", "CoverageMCSE", lo, hi]]
            (nrow(z) == 4 && length(unique(z.Estimand)) == 4) || error("Unexpected estimands.")
            push!(P, (method_name(m), ["Estimand", "Coverage", "MC s.e.", "Below", "Above"], tabcells(z, 3)))
        end
    elseif n in 10:13
        r = rd(e, "Sensitivity_Results.csv")
        if n == 10
            m = "quadratic"; vals = [1950, 1960, 1970, 1980, 1990]; prefix = "start_"; objs = ["x", "v", "a"]
        elseif n == 11
            m = "changepoint"; vals = [1950, 1960, 1970, 1980, 1990]; prefix = "start_"; objs = ["x", "v", "slope", "break"]
        elseif n == 12
            m = "kernel"; vals = [15, 20, 25, 30, 35]; prefix = "bandwidth_"; objs = OB
        else
            m = "ss"; vals = [0.5, 0.75, 1, 1.5, 2]; prefix = "sigma_"; objs = OB
        end
        heads = gstr.(vals); variants = prefix .* heads
        cols = ["Dataset", "Method", "Object", "Estimate", "Variant"]
        r = r[r.Method .== m, cols]
        if n == 11
            r = vcat(r, rd(e, "ChangepointSensitivity.csv")[:, cols])
        end
        r = r[in.(r.Object, Ref(objs)), :]
        for obj in objs
            cross = obj != "break"
            rows = fill("", 5 + cross, 6)
            for (j, d) in enumerate(DS)
                rows[j, 1] = dataset_name(d)
                for h in 1:5
                    z = one(r, (r.Dataset .== d) .& (r.Object .== obj) .& (r.Variant .== variants[h]))
                    if cross
                        rows[j, h+1] = fmt(z.Estimate)
                    else
                        y = floor(z.Estimate)
                        mo = round(Int, (z.Estimate - y) * 12 + 0.5, RoundNearestTiesAway)
                        rows[j, h+1] = @sprintf("%d-%02d", y, mo)
                    end
                end
            end
            if cross
                rows[6, 1] = "Cross-dataset mean"
                for h in 1:5
                    rows[6, h+1] = fmt(mean(r.Estimate[(r.Object .== obj) .& (r.Variant .== variants[h])]))
                end
            end
            title = obj in OB ? OT[findfirst(==(obj), OB)] : obj
            push!(P, (title, ["Dataset"; heads], rows))
        end
    elseif n == 14
        r = rd(e, "reporting", "VelocityModel_Comparison.csv")
        all(r.OptimizerExitFlag .> 0) || error("Velocity alternative did not converge.")
        X = Matrix{Float64}(r[:, 2:5])
        rows = fill("", 6, 5)
        for j in 1:5
            rows[j, :] = [dataset_name(r.Dataset[j]); fmt.(X[j, :])]
        end
        rows[6, :] = ["Cross-dataset mean"; fmt.(vec(mean(X; dims=1)))]
        push!(P, ("", ["Dataset", "Baseline level", "Alternative level", "Baseline rate", "Alternative rate"], rows))
    elseif n == 15
        r = rd(e, "reporting", "AlternativeWindows_AllMethods.csv")
        for year in (2010, 2012, 2014, 2015, 2016, 2018, 2020)
            push!(P, ("Starting January $year", method_header(MS), method_rows(r[r.Year .== year, :], DS, MS, true)))
        end
    elseif n in 17:22
        p = joinpath(e, "validated_monthly", "parameters")
        if n == 17
            r = rd(p, "SS_ParameterAppendix_Dynamics.csv")
            z = r[:, ["Dataset", "q", "MonthlyAccelerationShockSD_decade2", "ARMA_AR1", "ARMA_MA1",
                      "BaseResidualVariance", "BaseResidualSD"]]
            heads = ["Dataset", "sigma squared", "Monthly shock SD", "AR(1)", "MA(1)", "Residual variance", "Residual SD"]
            rows = tabcells(z, 4)
            rows[:, 2] .= sci.(z.q); rows[:, 6] .= sci.(z.BaseResidualVariance)
        elseif n in (18, 21)
            r = rd(p, "SS_ParameterAppendix_" * (n == 18 ? "BetaBasis" : "ImpliedLagWeights") * ".csv")
            z = r[:, ["Label"; DS]]
            heads = ["Parameter"; DS]
            rows = tabcells(z, 4)
            for j in 1:nrow(z), k in 2:ncol(z)
                x = z[j, k]
                0 < abs(x) < 0.00005 && (rows[j, k] = sci(x))
            end
        elseif n in (19, 20)
            r = rd(p, "SS_ParameterAppendix_MonthlyVarianceScales.csv")
            suffix, digits = n == 19 ? ("_VarianceScale", 3) : ("_ResidualVariance", 4)
            z = r[:, ["MonthName"; DS .* suffix]]
            heads = ["Month"; DS]
            rows = tabcells(z, digits)
        else
            r = rd(p, "ResidualDiagnostics.csv")
            heads = ["Dataset", "InnovMean", "InnovStd", "InnovSkew", "InnovKurt", "JB_p", "AR1_Coeff", "AR1_p", "DW",
                     "LB1_p", "LB2_p", "LB6_p", "LB12_p", "LB24_p", "LBsq1_p", "LBsq2_p", "LBsq6_p", "LBsq12_p",
                     "LBsq24_p", "ARCH_p"]
            z = r[:, heads]
            rows = tabcells(z, 3)
            for j in 1:nrow(z), k in 2:ncol(z)
                endswith(heads[k], "_p") && z[j, k] < 1e-4 && (rows[j, k] = "<0.0001")
            end
        end
        push!(P, ("", heads, rows))
    elseif n == 23
        r = rd(e, "Changepoint_Diagnostics.csv")
        for kind in ("monthly", "annual")
            z = r[r.Specification .== kind, :]
            rows = fill("", nrow(z), 6)
            for j in 1:nrow(z)
                rows[j, :] = [dataset_name(z.Dataset[j]), fmt(z.AR1[j]), fmt(z.MA1[j]), fmt(z.InnovationSD[j]),
                              "[" * fmt(z.BreakDateLow[j], 2) * ", " * fmt(z.BreakDateHigh[j], 2) * "]",
                              fmt(100 * z.BreakInsideDecadeFraction[j], 1)]
            end
            push!(P, (kind, ["Dataset", "AR(1)", "MA(1)", "Innovation SD", "90% breakpoint range", "Inside decade (%)"], rows))
        end
    else
        error("Unknown table: $item")
    end
    return r, P
end
