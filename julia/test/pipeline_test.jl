# Pipeline smoke tests: staging and manifests, simulation designs, the empirical
# runner and collectors (benchmarks only, to stay fast), one replication of each
# parametric reference design, and the accuracy study in smoke mode.
using Test, DataFrames, Statistics
using KinematicsReplication
const P = KinematicsReplication.Pipeline
const CP = KinematicsReplication.Compat

const SAVED = joinpath(P.PACKAGE_ROOT, "outputs", "saved")
const RUN = mktempdir()
const WORK = P.stage_workspace(RUN)
const DEST = joinpath(RUN, "results")

@testset "staging and manifest" begin
    snap = P.verify_engine_inputs(WORK)
    @test length(snap) == 64
    @test P.stage_workspace(RUN) == WORK                 # same release: reused
    f = joinpath(WORK, "data", "Annual_Baseline_Offsets.csv")
    orig = read(f)
    write(f, vcat(orig, UInt8['\n']))
    @test_throws ErrorException P.verify_engine_inputs(WORK)
    write(f, orig)
    @test P.verify_engine_inputs(WORK) == snap
end

@testset "simulation designs (Table S4, Figure S10)" begin
    P.make_design(WORK, DEST)
    mine = CP.readtable(joinpath(DEST, "simulations", "accuracy", "DGPTruth.csv"))
    ref = CP.readtable(joinpath(SAVED, "simulations", "accuracy", "DGPTruth.csv"))
    @test mine.DGP == ref.DGP
    @test maximum(abs.(Matrix(mine[:, 2:5]) .- Matrix(ref[:, 2:5]))) < 1e-12
    for d in mine.DGP
        a = CP.readtable(joinpath(DEST, "simulations", "accuracy", "DGP_$d.csv"))
        b = CP.readtable(joinpath(SAVED, "simulations", "accuracy", "DGP_$d.csv"))
        x, y = Matrix(a), Matrix(b)
        @test isequal(isnan.(x), isnan.(y))
        @test maximum(abs.(filter(!isnan, x .- y))) < 1e-12
    end
    P.validate_smooth_design(WORK)
    @test isfile(joinpath(WORK, "smooth_coverage", "validation", "FixedDGP3Truth.csv"))
end

@testset "empirical runner and collector (benchmarks, B=19)" begin
    for job in (5, 6, 11)       # ERA5 monthly, Mean monthly, ERA5 annual
        S = P.run_empirical(WORK, job, 19, 1, ["quadratic", "changepoint"])
        @test nrow(S) == 8
        name = job == 6 ? "Mean" : "ERA5"
        P.collect_empirical(WORK, DEST, job > 6 ? "annual" : "monthly", name, ["quadratic", "changepoint"], 19)
    end
    mine = CP.readtable(joinpath(DEST, "empirical", "Empirical_Results.csv"))
    ref = CP.readtable(joinpath(SAVED, "empirical", "Empirical_Results.csv"))
    j = innerjoin(mine, ref; on=[:Dataset, :Method, :Object, :Specification], makeunique=true)
    @test nrow(j) == nrow(mine) == 24
    @test maximum(abs.(j.Estimate .- j.Estimate_1)) < 1e-8
    @test all(j.BreakDate[j.Method .== "changepoint"] .== j.BreakDate_1[j.Method .== "changepoint"])
    q = j[j.Method .== "quadratic", :]
    @test maximum(abs.(vcat(q.CILow .- q.CILow_1, q.CIHigh .- q.CIHigh_1))) < 1e-8   # HAC: deterministic
    for name in ("ERA5", "Mean"), m in ("quadratic", "changepoint")
        a = CP.readtable(joinpath(DEST, "empirical", "reporting", "$(name)_$(m)_paths.csv"))
        b = CP.readtable(joinpath(SAVED, "empirical", "reporting", "$(name)_$(m)_paths.csv"))
        @test maximum(abs.(Matrix(a) .- Matrix(b))) < 1e-8
    end
    @test isfile(joinpath(DEST, "empirical", "Changepoint_Diagnostics.csv"))
    # A second call reuses the completed fits and bootstrap.
    S2 = P.run_empirical(WORK, 5, 19, 1, ["quadratic", "changepoint"])
    @test isequal(S2, P.run_empirical(WORK, 5, 19, 1, ["quadratic", "changepoint"]))
end

@testset "parametric reference designs (one replication each)" begin
    for design in ("quadratic_truth", "changepoint_truth")
        P.run_parametric_reference_study(WORK, design, [1], 1)
    end
    S = P.collect_reference_coverage(joinpath(WORK, "reference_coverage"), [1])
    @test nrow(S) == 8
    @test all(S.Intervals[(S.Method .== "changepoint") .& (S.Estimand .== "a_T")] .== 0)
    @test all(x -> x in (0.0, 1.0), filter(!isnan, S.Coverage))
    # The outer truth of replication 1 matches the archived per-replication truth.
    for m in ("quadratic", "changepoint")
        ref = CP.readtable(joinpath(SAVED, "simulations", "reference_coverage", "$(m)_truth.csv"))
        r = CP.load_checkpoint(joinpath(WORK, "reference_coverage", "$(m)_truth", "results", "rep_0001", "Results.jls"))
        want = [only(ref.Truth[(ref.Replication .== 1) .& (ref.Estimand .== e)]) for e in ("x_T", "v_T", "a_T", "average_a_past_decade")]
        # x_T includes the rebasing shift of the simulated noise, which differs from
        # MATLAB's draws; the slope truths are deterministic.
        @test maximum(abs.(r["truth"][2:4] .- want[2:4])) < 1e-10
    end
end

@testset "accuracy study (smoke mode)" begin
    P.run_accuracy(WORK, 1, 1, 1, "smoke")
    out = P.collect_accuracy(WORK, "smoke")
    @test out["accuracyComplete"]
    S = CP.readtable(joinpath(WORK, "accuracy", "validation", "summary", "AccuracySummary.csv"))
    @test nrow(S) == 80 && all(S.Valid .== 1)
end

rm(RUN; recursive=true, force=true)
