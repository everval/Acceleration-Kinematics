# Tests for the Julia port of estimate_monthly_state_space.m, kinematic_path_values.m
# and bootstrap_path_intervals.m. Reference numbers were computed with MATLAB R2026b
# (matlab/engines/methods, Configuration.mat C.monthly.<NAME>.ss, B=0, T0 as in
# run_empirical.m) and pasted below; MATLAB is not needed to run this file.
#
#   julia --project=julia julia/test/estimate_monthly_state_space_test.jl      (~2 min)

const JL = normpath(joinpath(@__DIR__, ".."))
const ROOT = normpath(joinpath(JL, ".."))

module KRTestMSS
include(joinpath(Main.JL, "src", "compat.jl"))
include(joinpath(Main.JL, "src", "methods", "kinematic_path_values.jl"))
include(joinpath(Main.JL, "src", "methods", "bootstrap_path_intervals.jl"))
include(joinpath(Main.JL, "src", "methods", "estimate_monthly_state_space.jl"))
end

using .KRTestMSS.Compat
using .KRTestMSS.EstimateMonthlyStateSpace
using .KRTestMSS.KinematicPathValues
using .KRTestMSS.BootstrapPathIntervals
using Test, MAT
const M = KRTestMSS.EstimateMonthlyStateSpace

# --- MATLAB reference (estimate_monthly_state_space, B=0) ----------------------------
const REF = Dict(
    "NASA" => (
        logLik = 1563.8738319594133,
        theta = [0.02016240100861441, -0.05854254852931188, 0.04719167385180288, -0.004127263380437717, -1.3412646940015539e-5, 0.004662368716603141, -0.00903809147657059, 0.898452356028444, -0.2838144582824465, -15.188317257019788, -4.686075835543097, 0.8571090785372028, 0.5748497631951107, 0.634404665431315, -0.20290264338456152, -0.44168802619430403, -0.39329049228351715, -0.6614797589570865, -0.39780711656678347, -0.49680598991868447, -0.124244575282344, 0.07450803238775526],
        xva_end = [1.436879144441509, 0.5044827222417119, 0.22945550787801228],
        xva_first = [0.12276906959469333, 0.06302113770263909, -0.1211655802666799],
        avg = 0.22065475311122262, T = 1748, T0 = 2016.625,
        # outputs/saved/empirical/Empirical_Results.csv (ss, monthly): x, v, a, average_a
        archive = [1.43687903891385, 0.504482441822118, 0.229455162723774, 0.220654442820561]),
    "ERA5" => (
        logLik = 930.9107101560938,
        theta = [0.021909289090551835, -0.06088613130716805, 0.049340387563717475, -0.00578936753157649, 0.0039177132850650095, 0.007134444259706234, -0.011159902967754555, 0.9120662801529933, -0.2606599505163452, -16.846111141348725, -4.698506925264921, 0.41082244474697754, 0.46731276180275305, 0.4413999865223187, -0.36346361010499373, -0.007814988278928202, -0.4532390635167103, -0.4537992328960641, -0.2538569486378637, -0.07753489440176128, 0.16974948559617323, -0.014823650059767744],
        xva_end = [1.4572859282414106, 0.426982436943379, 0.13157156578622106],
        xva_first = [0.19313415913844081, 0.027418640198995977, -0.009248345380871577],
        avg = 0.12990870195934884, T = 1040, T0 = 2016.625,
        archive = [1.45728473296866, 0.426980098225617, 0.131569731559751, 0.129906889963069]),
)

const INPUT = joinpath(ROOT, "data", "Monthly_HadISST.csv")
const CONFIG = matread(joinpath(ROOT, "data", "Configuration.mat"))["C"]

"Options as run_empirical.m builds them (o = C.monthly.<name>.ss + overrides)."
function empirical_opts(name, outdir; B=0)
    o = deepcopy(CONFIG["monthly"][name]["ss"])
    raw = readtable(INPUT)
    last = findlast(isfinite, raw[!, name])
    o["datasets"] = [name]
    o["outputDir"] = outdir
    o["bootstrap"]["B"] = B
    o["bootstrap"]["useParallel"] = false
    o["averageAcceleration"]["T0"] = raw.t[last-120]
    return o
end
quiet(f) = redirect_stdout(f, devnull)

@testset "kinematic_path_values / bootstrap_path_intervals" begin
    T = 130
    alpha = vcat(collect(1.0:T)', fill(0.1, 1, T), fill(0.01, 1, T), zeros(2, T))
    alpha[2, :] .= range(0.0, 0.13; length=T)
    P = kinematic_path_values(alpha)
    @test size(P) == (T, 4)
    @test P[:, 1] == alpha[1, :] && P[:, 2] ≈ 10 .* alpha[2, :] && all(P[:, 3] .≈ 1.0)
    @test all(isnan, P[1:120, 4]) && P[121, 4] ≈ P[121, 2] - P[1, 2]
    errs = zeros(T, 4, 5)
    for b in 1:5
        errs[:, :, b] .= b - 3      # errors -2..2
    end
    errs[1:120, 4, :] .= NaN       # undefined window, must not invalidate draws
    bands = bootstrap_path_intervals(alpha, errs, 0.1)
    @test bands["validDraws"] == 5 && bands["requestedDraws"] == 5 && bands["ciLevel"] ≈ 0.9
    @test size(bands["velocityErrors"]) == (T, 5) && bands["validPathDraws"] == trues(5)
    # prctile midpoint rule on -2:2 at 5% / 95%: -2 and 2
    @test bands["low"][end, 2] ≈ P[end, 2] - 2 && bands["high"][end, 2] ≈ P[end, 2] + 2
    @test all(isnan, bands["low"][1:120, 4]) && isfinite(bands["low"][121, 4])
end

@testset "filter/smoother at MATLAB theta (exact port)" begin
    for name in ("NASA", "ERA5")
        r = REF[name]
        o = merge_opts(M.default_options_local(), empirical_opts(name, mktempdir()))
        data = M.prepare_data_local(readtable(INPUT), o)
        s, sd = M.build_sample_local(data, name, o)
        @test s.T == r.T && sd["T"] == r.T
        setup = M.build_setup_local(s, o["stateSpace"])
        nll, filt, pred, p = M.negloglik_local(r.theta, s, setup, false)
        @test -nll ≈ r.logLik atol = 1e-8
        sm = M.rts_smoother_local(filt, pred, M.state_transition_local(p, setup))
        A = sm.alphaSmooth
        @test [A[1, end], 10A[2, end], 100A[3, end]] ≈ r.xva_end atol = 1e-10
        @test [A[1, 1], 10A[2, 1], 100A[3, 1]] ≈ r.xva_first atol = 1e-10
        est, = M.average_acceleration_from_state_path_local(A, s.t, Opts("T0" => r.T0))
        @test est ≈ r.avg atol = 1e-10
    end
end

@testset "point estimation vs MATLAB and archive" begin
    for name in ("NASA", "ERA5")
        r = REF[name]
        out = mktempdir()
        fit = quiet(() -> estimate_monthly_state_space(INPUT, empirical_opts(name, out)))
        E = fit["detail"][name]
        P = E["pointEstimate"]
        @test P["exitflag"] > 0
        # Julia's optimizer stops at least as high as MATLAB's (MATLAB exit flag 5);
        # differences are at MATLAB's stopping precision.
        @test P["logLik"] >= r.logLik - 1e-9
        @test P["logLik"] - r.logLik < 1e-6
        @test maximum(abs.(P["thetaHat"] .- r.theta)) < 2e-4
        A = P["smoother"]["alphaSmooth"]
        @test size(A) == (5, r.T)
        xva = [A[1, end], 10A[2, end], 100A[3, end]]
        @test xva ≈ r.xva_end atol = 1e-5
        @test E["pointAverageAcceleration"]["estimate"] ≈ r.avg atol = 1e-5
        @test E["pointAverageAcceleration"]["actualT0"] == r.T0
        @test vcat(xva, E["pointAverageAcceleration"]["estimate"]) ≈ r.archive atol = 1e-5
        sc = E["pointEstimandsScaled"]
        @test sc["v"]["endpoint"] ≈ xva[2]
        @test length(E["sampleData"]["t"]) == r.T && length(P["filter"]["vStd"]) == r.T
        @test P["paramsHat"]["q"] ≈ exp(P["thetaHat"][10])
        @test isfile(joinpath(out, "SS_Table1_Position.csv")) && isfile(joinpath(out, "SS_Table3_Acceleration.csv"))
        @test names(fit["velocityTable"]) == ["Dataset", "Endpoint_Est", "Endpoint_SE", "Endpoint_CI_Low",
            "Endpoint_CI_High", "Endpoint_P", "Trailing60_Est", "Trailing60_SE", "Trailing60_CI_Low",
            "Trailing60_CI_High", "Trailing60_P"]
        @test isnan(E["bootstrap"]["velocity"]["endpoint_ci_low"])
        @test isnan(E["bootstrap"]["averageAcceleration"]["endpoint_ci_low"])
    end
end

@testset "bootstrap (B=2, ERA5): checkpoint, resume, per-draw seeds" begin
    name = "ERA5"
    ck = mktempdir()
    o = empirical_opts(name, mktempdir(); B=2)
    o["bootstrap"]["checkpointDir"] = ck
    o["bootstrap"]["checkpointKey"] = "test:ERA5"
    f1 = quiet(() -> estimate_monthly_state_space(INPUT, o))
    b1 = f1["detail"][name]["bootstrap"]
    @test sort(readdir(ck)) == ["PointFit.jls", "draw_00001.jls", "draw_00002.jls"]
    L = load_checkpoint(joinpath(ck, "draw_00002.jls"))
    @test L["key"] == "test:ERA5" && L["seed"] == Float64(o["seed"]) + 2 && size(L["pathError"]) == (1040, 4)
    @test b1["inferenceMode"] == "bootstrapError"
    @test size(b1["replicates"]["velocity"]) == (2, 2)
    pb = b1["pathBands"]
    @test size(pb["low"]) == (1040, 4) && pb["validDraws"] == 2
    @test all(pb["low"][end, 1:3] .<= pb["high"][end, 1:3])
    for k in ("position", "velocity", "acceleration")
        @test b1[k]["endpoint_ci_low"] <= b1[k]["endpoint_ci_high"]
    end
    @test abs(b1["velocity"]["endpoint_ci_low"] - 0.427) < 0.5   # plausible width
    aa = b1["averageAcceleration"]
    @test length(aa["replicates"]) == 2 && aa["endpoint_ci_low"] <= aa["endpoint_ci_high"]

    # resume: everything is read back from the checkpoints
    f2 = quiet(() -> estimate_monthly_state_space(INPUT, o))
    b2 = f2["detail"][name]["bootstrap"]
    @test isequal(b1["replicates"], b2["replicates"]) && isequal(b1["pathBands"]["low"], b2["pathBands"]["low"])
    # wrong key is rejected
    o3 = deepcopy(o); o3["bootstrap"]["checkpointKey"] = "other"
    @test_throws AssertionError quiet(() -> estimate_monthly_state_space(INPUT, o3))
    # parfor path: per-draw streams draw_rng(seed+b), identical to the checkpoint draws
    o4 = empirical_opts(name, mktempdir(); B=2)
    o4["bootstrap"]["useParallel"] = true
    o4["bootstrap"]["nWorkers"] = 2.0
    f4 = quiet(() -> estimate_monthly_state_space(INPUT, o4))
    @test isequal(f4["detail"][name]["bootstrap"]["replicates"], b1["replicates"])
end
