# Export fresh fits to the numerical interface used by reporting
# (matlab/private/{merge_rows, collect_empirical, collect_robustness,
#  collect_windows, collect_reference_coverage, make_design}.m)

"Replace rows of `file` whose `keys` match rows of `T`, then append `T`."
function merge_rows(file::AbstractString, T::DataFrame, keys::Vector{String})
    if isfile(file)
        old = readtable(file)
        newkeys = Set(Tuple(string(r[k]) for k in keys) for r in eachrow(T))
        remove = [Tuple(string(r[k]) for k in keys) in newkeys for r in eachrow(old)]
        T = vcat(old[.!remove, :], T; cols=:union)
    end
    writetable(T, file)
end

"""
    collect_empirical(work, dest, kind, name, methods, B=1999)

Export the fitted records of one dataset to `dest/empirical/` exactly as
`outputs/saved/empirical` is laid out (results tables, changepoint diagnostics and
monthly fitted paths).
"""
function collect_empirical(work::AbstractString, dest::AbstractString, kind::AbstractString, name::AbstractString,
                           methods, B::Integer=1999)
    engine = engine_dir(work, "empirical")
    out = joinpath(dest, "empirical")
    paths = joinpath(out, "reporting")
    ssdir = joinpath(out, "validated_monthly")
    foreach(mkpath_if, (out, paths, ssdir))
    for m in methods
        folder = joinpath(engine, "results", kind, name, @sprintf("%s_B%d", m, B))
        R = readtable(joinpath(folder, "Summary.csv"))
        merge_rows(joinpath(out, "Empirical_Results.csv"), R, ["Dataset", "Method", "Specification"])
        kind == "annual" && merge_rows(joinpath(out, "Annual_Results.csv"), R, ["Dataset", "Method"])
        sub = (m == "changepoint" || (m == "ss" && kind == "annual")) ? "point" : ""
        L = load_checkpoint(joinpath(folder, sub, "CompletedFit.jls"))["fit"]
        E = L["detail"][name]
        if m == "changepoint"
            z = load_checkpoint(joinpath(folder, "Bootstrap.jls"))["result"]
            bd = vec(z["breakDates"])
            q = prctile(bd, [5, 95])
            T0 = R.ActualT0[1]; Tend = R.EndTime[1]
            diag = DataFrame(Specification=kind, Dataset=name, ValidDraws=z["validDraws"], AR1=z["noise"]["phi"],
                             MA1=z["noise"]["theta"], InnovationSD=sqrt(z["noise"]["innovationVariance"]),
                             NoiseExitFlag=z["noise"]["optimizerExitFlag"], BreakDateLow=q[1], BreakDateHigh=q[2],
                             BreakInsideDecadeFraction=mean((bd .> T0) .& (bd .< Tend)))
            diag.RateIntervalWidthRatio = [diff(z["intervals"][2, :])[1] / diff(z["fixedBreakIntervals"][2, :])[1]]
            merge_rows(joinpath(out, "Changepoint_Diagnostics.csv"), diag, ["Specification", "Dataset"])
        end
        kind == "monthly" || continue
        if m == "ss"
            t = vec(E["sampleData"]["t"]); y = vec(E["sampleData"]["y"])
            v = kinematic_path_values(E["pointEstimate"]["smoother"]["alphaSmooth"])
            lo = E["bootstrap"]["pathBands"]["low"]; hi = E["bootstrap"]["pathBands"]["high"]
            Z = DataFrame(t=t, y=y, x=v[:, 1], v=v[:, 2], a=v[:, 3], average_a=v[:, 4], xLow=lo[:, 1], xHigh=hi[:, 1],
                          vLow=lo[:, 2], vHigh=hi[:, 2], aLow=lo[:, 3], aHigh=hi[:, 3])
            writetable(Z, joinpath(ssdir, "$(name)_ss_paths.csv"))
        else
            t = vec(E["sample"]["t"])
            if m == "kernel"
                h = Float64(L["options"]["kernel"]["bandwidthYears"])
                y = vec(E["yAdj"])
                v = zeros(length(t), 3)
                for k in eachindex(t)
                    u = (t .- t[k]) ./ h
                    ix = abs.(u) .< 1
                    u = u[ix]
                    w = sqrt.((1 .- abs.(u) .^ 3) .^ 3)
                    X = hcat(ones(length(u)), u, u .^ 2)
                    b = (X .* w) \ (y[ix] .* w)
                    v[k, :] = [b[1], 10 * b[2] / h, 200 * b[3] / h^2]
                end
                maximum(abs.(v[:, 1] .- vec(E["xFull"]))) < 1e-8 || error("Kernel path mismatch.")
            else
                b = vec(E["coeff"])
                if m == "quadratic"
                    tt = t .- mean(t)
                    v = hcat(b[1] .+ b[2] .* tt .+ b[3] .* tt .^ 2, 10 .* (b[2] .+ 2 * b[3] .* tt), fill(200 * b[3], length(t)))
                else
                    tt = t .- E["tRef"]
                    bd = E["breakDate"]
                    v = hcat(b[1] .+ b[2] .* tt .+ b[3] .* max.(t .- bd, 0), 10 .* (b[2] .+ b[3] .* (t .>= bd)), zeros(length(t)))
                end
            end
            for (k, obj) in enumerate(("x", "v", "a"))
                @assert abs(v[end, k] - only(R.Estimate[R.Object .== obj])) < 1e-8
            end
            writetable(DataFrame(t=t, x=v[:, 1], v=v[:, 2], a=v[:, 3]), joinpath(paths, "$(name)_$(m)_paths.csv"))
        end
    end
end

"Tables S10–S14 sensitivity exports and the velocity-model comparison."
function collect_robustness(work::AbstractString, dest::AbstractString)
    rob = engine_dir(work, "sensitivity")
    out = joinpath(dest, "empirical")
    S = DataFrame(); Cp = DataFrame(); V = DataFrame()
    for name in RECORD_NAMES[1:5]
        folder = joinpath(rob, "results_robustness", name)
        S = vcat_tables(S, readtable(joinpath(folder, "Summary.csv")))
        for year in (1950, 1960, 1970, 1980, 1990)
            E = load_checkpoint(joinpath(folder, "changepoint_start$year", "CompletedFit.jls"))["fit"]["detail"][name]
            Cp = vcat_tables(Cp, DataFrame(Dataset=name, Method="changepoint", Object=["slope", "break"],
                                           Estimate=[10 * vec(E["coeff"])[3], E["breakDate"]], Variant="start_$year"))
        end
        base = load_baseline_fit(work, name, "ss")["detail"][name]["pointEstimate"]["smoother"]["alphaSmooth"]
        E = load_checkpoint(joinpath(folder, "velocity_rw", "CompletedFit.jls"))["fit"]["detail"][name]
        a = E["estimate"]["smoother"]["alphaSmooth"]
        E["estimate"]["exitflag"] > 0 || error("Velocity alternative optimizer did not converge.")
        V = vcat_tables(V, DataFrame(Dataset=name, BaselineLevel=base[1, end], AlternativeLevel=a[1, end],
                                     BaselineRate=10 * base[2, end], AlternativeRate=10 * a[2, end],
                                     OptimizerExitFlag=E["estimate"]["exitflag"]))
    end
    writetable(S, joinpath(out, "Sensitivity_Results.csv"))
    writetable(Cp, joinpath(out, "ChangepointSensitivity.csv"))
    writetable(V, joinpath(mkpath_if(joinpath(out, "reporting")), "VelocityModel_Comparison.csv"))
end

"Table S15: average acceleration since alternative start years, all four methods."
function collect_windows(work::AbstractString, dest::AbstractString)
    rob = engine_dir(work, "sensitivity")
    emp = engine_dir(work, "empirical")
    R = DataFrame()
    for name in RECORD_NAMES[1:5]
        s = joinpath(emp, "results", "monthly", name)
        W = readtable(joinpath(s, "ss_B1999", "AverageAcceleration_Windows.csv"))
        K = readtable(joinpath(rob, "AlternativeWindows_Kernel_$name.csv"))
        Q = readtable(joinpath(s, "quadratic_B1999", "Summary.csv"))
        Q = Q[Q.Object .== "a", :]
        Cw = readtable(joinpath(s, "changepoint_B1999", "AverageAcceleration_Windows.csv"))
        for year in (2010, 2012, 2014, 2015, 2016, 2018, 2020), m in 1:4
            z = m == 1 ? W[W.Window .== "since_$year", :] :
                m == 2 ? K[K.RequestedT0 .== year, :] :
                m == 3 ? Q : Cw[Cw.Window .== "since_$year", :]
            @assert nrow(z) == 1
            R = vcat_tables(R, DataFrame(Dataset=name, Method=ALL_METHODS[m], Object="average_a", Year=year,
                                         Estimate=z.Estimate[1], CILow=z.CILow[1], CIHigh=z.CIHigh[1]))
        end
    end
    writetable(R, joinpath(mkpath_if(joinpath(dest, "empirical", "reporting")), "AlternativeWindows_AllMethods.csv"))
end

"""
    collect_reference_coverage(study, ids) -> DataFrame

Table S8 columns from the two independent sets of intervals.
"""
function collect_reference_coverage(study::AbstractString, ids)
    estimands = ["x_T", "v_T", "a_T", "average_a_past_decade"]
    @assert !isempty(ids) && allunique(ids)
    summary = DataFrame()
    for m in 1:2
        design = REFERENCE_METHODS[m] * "_truth"
        below = falses(length(ids), 4); above = falses(length(ids), 4)
        hasInterval = trues(length(ids), 4)
        m == 2 && (hasInterval[:, 3] .= false)
        for (k, id) in enumerate(ids)
            r = load_checkpoint(joinpath(study, design, "results", @sprintf("rep_%04d", id), "Results.jls"))
            @assert r["rep"] == id && r["B"] == 399 && r["success"][m] && r["testedMethod"] == m
            lo = r["low"][m, :]; hi = r["high"][m, :]; truth = vec(r["truth"])
            @assert (isfinite.(lo) .& isfinite.(hi)) == hasInterval[k, :] && all(isfinite, truth)
            @assert all(lo[hasInterval[k, :]] .<= hi[hasInterval[k, :]])
            below[k, :] = truth .< lo
            above[k, :] = truth .> hi
        end
        for j in 1:4
            n = count(hasInterval[:, j])
            p = se = left = right = NaN
            if n > 0
                left = mean(below[:, j]); right = mean(above[:, j])
                p = mean(.!below[:, j] .& .!above[:, j]); se = sqrt(p * (1 - p) / n)
            end
            summary = vcat_tables(summary, DataFrame(Design=design, Method=REFERENCE_METHODS[m], Estimand=estimands[j],
                Returned=length(ids), Failed=0, Intervals=n, Coverage=p, CoverageMCSE=se,
                LowerAboveTruth=left, UpperBelowTruth=right))
        end
    end
    return summary
end

"""
    make_design(work, dest)

Regenerate the deterministic latent paths and truths of the five simulation designs
from the frozen calibration (Table S4, Figure S10).
"""
function make_design(work::AbstractString, dest::AbstractString)
    _, _, C, _ = prepare_accuracy(work)
    out = mkpath_if(joinpath(dest, "simulations", "accuracy"))
    truth = DataFrame()
    for d in C["selected"]
        s = simulate_temperature_record(C, d, 1)
        a = s["alpha"]
        writetable(DataFrame(t=C["sample"]["t"], x=a[1, :], v=10 .* a[2, :], a=100 .* a[3, :]),
                   joinpath(out, "DGP_$(C["scenarios"][d]).csv"))
        tr = s["truth"]
        truth = vcat_tables(truth, DataFrame(DGP=C["scenarios"][d], x_T=tr[1], v_T=tr[2], a_T=tr[3],
                                             average_a_past_decade=tr[4]))
    end
    writetable(truth, joinpath(out, "DGPTruth.csv"))
end
