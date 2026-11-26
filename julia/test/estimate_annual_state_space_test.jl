# Tests for the Julia ports of
#   matlab/engines/empirical/estimate_annual_state_space.m
#   matlab/engines/empirical/bootstrap_annual_state_space.m
#
# Reference numbers were produced with MATLAB R2026b running the original engines on
# data/Annual_HadISST.csv with the options C.annual.<NAME>.ss from data/Configuration.mat
# (o.datasets={name}, o.bootstrap.B=0, o.bootstrap.useParallel=false). No MATLAB needed.
#
# Run:  julia --project=julia julia/test/estimate_annual_state_space_test.jl
# (or include it after `using KinematicsReplication` once the full package loads).

using Test, MAT, DataFrames

const _JROOT = dirname(abspath(@__DIR__))
const _ROOT = dirname(_JROOT)

if !isdefined(Main, :KinematicsReplication)
    @eval module KRAnnualTest
    include(joinpath($_JROOT, "src", "compat.jl"))
    include(joinpath($_JROOT, "src", "empirical", "estimate_annual_state_space.jl"))
    include(joinpath($_JROOT, "src", "empirical", "bootstrap_annual_state_space.jl"))
    end
    const _KR = KRAnnualTest
else
    const _KR = Main.KinematicsReplication
end
using ._KR.Compat
const EA = _KR.EstimateAnnualStateSpace
const BA = _KR.BootstrapAnnualStateSpace
const estimate_annual_state_space = EA.estimate_annual_state_space
const bootstrap_annual_state_space = BA.bootstrap_annual_state_space

const INPUT = joinpath(_ROOT, "data", "Annual_HadISST.csv")
const CFG = matread(joinpath(_ROOT, "data", "Configuration.mat"))["C"]

function annual_opts(name, outdir)
    o = deepcopy(CFG["annual"][name]["ss"])
    o["datasets"] = [name]; o["outputDir"] = outdir
    o["bootstrap"]["B"] = 0; o["bootstrap"]["useParallel"] = false
    return o
end

# --- MATLAB R2026b reference values -------------------------------------------------
# thetaHat/logLik: MATLAB fminunc point estimate. stats: [x(T), v(T), a(T), mean of last
# 5 years of x, v, a, average acceleration since 2015] in degC, degC/decade, degC/decade^2,
# from MATLAB's smoothed states. profNLL/profZ: MATLAB fminsearch profile refit on the
# observed data (bootstrap code path) from the two deterministic starts.
const REF = Dict(
    "NASA" => (d=1, years=(1881, 2025),
        theta=[0.06344754636395356, -0.040593977053438264, 0.0008633307294583514, 0.46496623872554965, -5.48852276990903],
        logLik=148.32621069016145,
        stats=[1.4173612347210855, 0.4533632990239684, 0.18045980877851284, 1.3320999574195866, 0.4173072485412993,
               0.17998631907625312, 0.17283199297501345],
        alphaT=[1.4173612347210855, 0.04533632990239684, 0.0018045980877851283, 0.03137698139165855, 0.01784395440057826],
        alpha1=[0.130894201848401, -0.003912966327092954, -0.0003273036952507191, -0.001724088676233096, 0.0],
        profNLL=[-148.32621069069734, -148.3262106906925],
        profZ=[0.46496221777179814 0.46496195230752646; -5.488523338761783 -5.4885231589126064],
        p0=[-148.3262106901751, -138.03530539048847],
        # outputs/saved/empirical/Annual_Results.csv (Method ss): x, v, a, average_a
        archived=[1.41736124723383, 0.453363612918642, 0.180460190668012, 0.172832339926221]),
    "ERA5" => (d=5, years=(1940, 2025),
        theta=[0.0729183626238349, -0.04109589940358115, 0.020010478137504038, -5.383566887180448],
        logLik=73.58085269985413,
        stats=[1.4299816003895396, 0.41400840010933604, 0.1243482617493918, 1.3509097683816154, 0.38914794805270025,
               0.12422617463299757, 0.122138034544645],
        alphaT=[1.4299816003895396, 0.0414008400109336, 0.001243482617493918, 0.019479552490040575, 0.019479552065780305],
        alpha1=[0.18778735384141676, 0.0016328916022630047, -5.6197207943721017e-5, -0.09884518962124476, 0.0],
        profNLL=[-73.58085269987019, -73.58085269986057],
        profZ=reshape([-5.383566887180448, -5.3835670381947], 1, 2),
        p0=[-73.58085269987019, -59.2370097660852],
        archived=[1.4299815953748, 0.414008429778199, 0.124348292987018, 0.122138065104101]),
)

tmp = mktempdir()

@testset "estimate_annual_state_space ($name)" for name in ["NASA", "ERA5"]
    ref = REF[name]
    o = annual_opts(name, joinpath(tmp, name, "point"))
    t = collect(Float64, ref.years[1]:ref.years[2])

    # 1. Kalman filter/smoother at MATLAB's thetaHat reproduces MATLAB to rounding.
    sample = EA.build_sample_local(EA.prepare_data_local(readtable(INPUT), o), name, o)
    @test sample["t"] == t
    ev = EA.evaluate_given_theta_local(sample, o["stateSpace"], ref.theta)
    nll = EA.negloglik_local(ref.theta, sample, ev["setup"], o["stateSpace"], true)[1]
    @test isapprox(-nll, ref.logLik; atol=1e-9)
    a = ev["smoother"]["alphaSmooth"]
    @test size(a) == (5, length(t))
    @test isapprox(a[:, end], ref.alphaT; atol=1e-10)
    @test isapprox(a[:, 1], ref.alpha1; atol=1e-10)
    @test isapprox(BA.stats(a, t), ref.stats; atol=1e-9)

    # 2. Full estimation (fminunc). Compat.fminunc converges at least as far as MATLAB
    #    (MATLAB stops ~5e-10 short in logLik for NASA), so the ML quantities agree to
    #    optimizer tolerance: logLik 1e-8, estimands 1e-6 (MATLAB and archived).
    fit = estimate_annual_state_space(INPUT, o)
    pe = fit["detail"][name]["pointEstimate"]
    @test pe["exitflag"] > 0
    @test pe["logLik"] >= ref.logLik - 1e-9
    @test isapprox(pe["logLik"], ref.logLik; atol=1e-8)
    @test isapprox(pe["thetaHat"], ref.theta; atol=1e-5)
    s = BA.stats(pe["smoother"]["alphaSmooth"], t)
    @test isapprox(s, ref.stats; atol=1e-6)
    @test isapprox(s[[1, 2, 3, 7]], ref.archived; atol=1e-6)
    @test pe["paramsHat"]["q"] == scalar(o["stateSpace"]["fixedQ"])
    @test fit["accelerationTable"].Endpoint_Est[1] == fit["detail"][name]["pointEstimandsScaled"]["a"]["endpoint"]
    @test names(fit["positionTable"]) == ["Dataset", "Endpoint_Est", "Endpoint_CI_Low", "Endpoint_CI_High", "Endpoint_P",
                                          "TrailingN_Est", "TrailingN_CI_Low", "TrailingN_CI_High", "TrailingN_P"]
    for f in ["SS_Annual_Table1_Position.csv", "SS_Annual_Table2_Velocity.csv", "SS_Annual_Table3_Acceleration.csv",
              "SS_Annual_Table_Bootstrap_Output.jls"]
        @test isfile(joinpath(tmp, name, "point", f))
    end

    # 3. Bootstrap refit machinery: profile likelihood + fminsearch on the observed data
    #    from MATLAB's deterministic starts (record built on MATLAB's point estimate).
    ev["logLik"] = ref.logLik
    rec = bootstrap_annual_state_space("record", INPUT, o, ev, name, 20261008 + 100000 * ref.d, "test")
    ctx = BA.DrawContext(rec)
    ws = EA.FilterWS(5, ctx.T); pw = BA.ProfileWS(5, ctx.setup.K, ctx.T)
    obj = z -> BA.profile_objective!(ws, pw, z, ctx.fixedQ, ctx.smp, ctx.setup)[1]
    starts = ctx.setup.estimateRho ?
        [atanh(ctx.params.rho / ctx.setup.rhoBound) log(ctx.params.sig2u); 0.0 log(ctx.params.sig2u)] :
        reshape([log(ctx.params.sig2u), log(ctx.params.sig2u) + 1], 2, 1)
    for j in 1:2
        @test isapprox(obj(starts[j, :]), ref.p0[j]; atol=1e-9)
        z, f, flag, _ = fminsearch(obj, starts[j, :]; MaxIter=1200, MaxFunEvals=4000, TolX=2e-7, TolFun=1e-9)
        @test flag == 1
        @test isapprox(f, ref.profNLL[j]; atol=1e-10)
        @test isapprox(z, ref.profZ[:, j]; atol=2e-6)
    end

    # 4. Bootstrap 'run' smoke test (draws are statistically, not numerically, equivalent).
    folder = joinpath(tmp, name, "boot")
    z = bootstrap_annual_state_space("run", rec, 3, 0, folder, 2)
    S = z["summary"]
    @test size(S) == (7, 10)
    @test names(S) == ["Dataset", "Estimand", "Units", "Estimate", "SE", "CI_Low", "CI_High", "FixedSigma",
                       "SuccessfulDraws", "RequestedDraws"]
    @test all(S.SuccessfulDraws .== 3) && all(S.RequestedDraws .== 3)
    @test isapprox(S.Estimate, ref.stats; atol=1e-9)
    @test all(isfinite, S.SE) && all(S.SE .> 0) && all(S.CI_Low .<= S.CI_High)
    @test all(S.CI_High .- S.CI_Low .< [0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 2.0])
    @test size(z["paths"]) == (length(t), 10)
    @test rec["sample"]["t"] == t
    for f in ["checkpoint.jls", "BootstrapDiagnostics.csv", "AnnualSS_Intervals.csv", "AnnualSS_PathBands.csv",
              "SS_Annual_Table1_Position.csv", "SS_Annual_Table2_Velocity.csv", "SS_Annual_Table3_Acceleration.csv",
              "AnnualSS_Bootstrap_Output.jls"]
        @test isfile(joinpath(folder, f))
    end
    # resume from the checkpoint, and a threaded run in a new folder, reproduce the result
    @test isequal(bootstrap_annual_state_space("run", rec, 3, 0, folder, 2)["summary"], S)
    @test isequal(bootstrap_annual_state_space("run", rec, 3, 2, joinpath(tmp, name, "boot2"), 3)["summary"], S)
    # a checkpoint with different settings is refused
    @test_throws AssertionError bootstrap_annual_state_space("run", rec, 4, 0, folder, 2)
end

rm(tmp; recursive=true, force=true)
