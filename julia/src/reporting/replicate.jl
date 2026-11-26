# Entry points (port of matlab/{run_all,validate_package}.m and
# matlab/private/replicate_item.m).

"""
    replicate(item; mode="saved", run_id=nothing, workers=1, root=PACKAGE_ROOT) -> output

Reproduce one manuscript item (`"figure1"`–`"figure3"`, `"FigureS1"`–`"FigureS10"`,
`"TableS1"`–`"TableS23"`).

* `mode="saved"` (default) renders from the archived estimates in `outputs/saved`
  and writes to `outputs/reproduced/julia/saved`. This takes seconds.
* `mode="reestimate"` first fits every model the item needs from the frozen `data/`
  into `outputs/reestimated/<run_id>/results`, then renders from those results into
  `outputs/reestimated/<run_id>/reproduced`. Reuse `run_id` to share fits between
  items and to resume an interrupted run. Start Julia with `--threads=N` and pass
  `workers=N` to parallelise bootstrap draws and Monte Carlo replications.

Figures are written as PDF and PNG. Tables are written as CSV (unrounded), HTML and
LaTeX, and the function returns the numerical table as a `DataFrame`.
"""
function replicate(item::AbstractString; mode::AbstractString="saved", run_id=nothing,
                   workers::Integer=1, root::AbstractString=PACKAGE_ROOT)
    items, titles = item_catalog()
    ix = findfirst(==(item), items)
    ix === nothing && error("Unknown item $item. See KinematicsReplication.item_catalog().")
    mode in ("saved", "reestimate") || error("mode must be \"saved\" or \"reestimate\".")
    workers >= 1 || error("workers must be a positive integer.")
    if mode == "saved"
        source = joinpath(root, "outputs", "saved")
        out = joinpath(root, "outputs", "reproduced", "julia", "saved")
    else
        run_id === nothing && (run_id = "run_" * Dates.format(now(), "yyyymmdd_HHMMSS_sss"))
        occursin(r"^[A-Za-z0-9_-]+$", run_id) ||
            error("RunID may contain letters, numbers, underscores and hyphens only.")
        run = joinpath(root, "outputs", "reestimated", run_id)
        println("Re-estimation run: $run")
        estimate_item(root, run, item; workers=workers)
        source = joinpath(run, "results")
        out = joinpath(run, "reproduced")
    end
    mkpath_if(out)
    if startswith(item, "Table")
        values, panels = paper_table(item, source)
        emit_table(item, titles[ix], values, panels, out)
        result = values
    else
        fig = paper_figure(item, source, joinpath(root, "data"))
        save(joinpath(out, item * ".pdf"), fig)
        save(joinpath(out, item * ".png"), fig; px_per_unit=2)
        result = joinpath(out, item * ".pdf")
    end
    open(joinpath(out, item * "_provenance.txt"), "w") do f
        println(f, "Item: ", item)
        println(f, "Title: ", titles[ix])
        println(f, "Mode: ", mode)
        println(f, "Source: ", source)
        println(f, "Julia: ", VERSION)
        println(f, "KinematicsReplication: ", pkgversion(@__MODULE__) === nothing ? "dev" : pkgversion(@__MODULE__))
        println(f, "Created: ", Dates.format(now(Dates.UTC), "yyyy-mm-dd HH:MM:SS"), " UTC")
    end
    println("$item reproduced: $out")
    return result
end

"""
    run_all(mode="saved"; run_id=nothing, workers=1)

Reproduce all 13 figures and 23 supplementary tables. `run_all("saved")` takes about
a minute. `run_all("reestimate")` is the full research workload (days on one core);
a single run is shared across items so no model is fitted twice.
"""
function run_all(mode::AbstractString="saved"; run_id=nothing, workers::Integer=1,
                 root::AbstractString=PACKAGE_ROOT)
    if mode == "reestimate" && run_id === nothing
        run_id = "all_" * Dates.format(now(), "yyyymmdd_HHMMSS_sss")
    end
    items, _ = item_catalog()
    for item in items
        replicate(item; mode=mode, run_id=run_id, workers=workers, root=root)
    end
end

"""
    validate_package(mode="saved")

* `"saved"`: verify the snapshot checksums, render all 36 items from `outputs/saved`,
  check that every export exists and check numerical anchors printed in the
  manuscript.
* `"smoke"`: also stage a clean workspace, rebuild the simulation designs and run
  fresh kernel and quadratic fits with three bootstrap draws (point estimates must
  match the paper; the three-draw intervals are not production intervals), the DGP 3
  construction and one replication of each parametric reference design.
"""
function validate_package(mode::AbstractString="saved"; root::AbstractString=PACKAGE_ROOT)
    mode in ("saved", "smoke") || error("mode must be \"saved\" or \"smoke\".")
    verify_snapshot(; root=root)
    if mode == "saved"
        run_all("saved"; root=root)
        out = joinpath(root, "outputs", "reproduced", "julia", "saved")
        items, _ = item_catalog()
        for item in items
            formats = startswith(item, "Table") ? ("csv", "tex", "html") : ("pdf", "png")
            for ext in formats
                file = joinpath(out, "$item.$ext")
                isfile(file) && filesize(file) > 0 || error("Missing output for $item ($ext).")
            end
        end
        # Independent manuscript values at their printed precision.
        dates = [2030.9 2028.7 2028.5 2028.4 2027.5 2027.5; 2046.7 2042.9 2039.7 2037.5 2037.5 2035.7]
        for k in 2:3
            T = readtable(joinpath(out, "TableS$k.csv"))
            maximum(abs.(T.CrossingYear .- dates[k-1, :])) < 0.05 || error("TableS$k crossing dates differ from the paper.")
        end
        expected = [0 0.495; 0.79 0.8475]
        for k in 7:8
            T = readtable(joinpath(out, "TableS$k.csv"))
            rate = T[T.Estimand .== "v_T", :]
            for (j, m) in enumerate(("quadratic", "changepoint"))
                abs(only(rate.Coverage[rate.Method .== m]) - expected[k-6, j]) < 1e-10 ||
                    error("TableS$k coverage differs from the paper.")
            end
        end
    else
        run_id = "validation_" * Dates.format(now(), "yyyymmdd_HHMMSS_sss")
        for item in ("FigureS1", "FigureS10", "TableS4")
            replicate(item; mode="reestimate", run_id=run_id, root=root)
        end
        run = joinpath(root, "outputs", "reestimated", run_id)
        work = stage_workspace(run; root=root)
        R = run_empirical(work, 5, 3, 1, ["quadratic", "kernel"])
        collect_empirical(work, joinpath(run, "smoke_exports"), "monthly", "ERA5", ["quadratic", "kernel"], 3)
        saved = readtable(joinpath(root, "outputs", "saved", "empirical", "Empirical_Results.csv"))
        for r in eachrow(R)
            z = one(saved, (saved.Dataset .== r.Dataset) .& (saved.Method .== r.Method) .&
                           (saved.Object .== r.Object) .& (saved.Specification .== "monthly"))
            abs(z.Estimate - r.Estimate) < 1e-7 || error("Fresh point estimate does not match paper.")
        end
        a = readtable(joinpath(run, "results", "simulations", "accuracy", "DGPTruth.csv"))
        b = readtable(joinpath(root, "outputs", "saved", "simulations", "accuracy", "DGPTruth.csv"))
        (a.DGP == b.DGP && maximum(abs.(Matrix(a[:, 2:5]) .- Matrix(b[:, 2:5]))) < 1e-10) ||
            error("DGP truth mismatch.")
        validate_smooth_design(work)
        for design in ("quadratic_truth", "changepoint_truth")
            run_parametric_reference_study(work, design, 1:1, 1)
        end
        reference = collect_reference_coverage(joinpath(work, "reference_coverage"), 1:1)
        (nrow(reference) == 8 && sum(reference.Intervals) == 7) || error("Reference design smoke check failed.")
        println("SMOKE PASS: both fixed parametric paths and DGP 3 construction.")
        println("SMOKE PASS: clean setup, deterministic designs, and fresh kernel/quadratic point estimates.")
        println("Three-draw smoke intervals are not production intervals.")
    end
    println("VALIDATION PASS: $mode")
end
