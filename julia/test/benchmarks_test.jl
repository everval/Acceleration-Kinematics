# Tests for the benchmark engines (quadratic, broken trend, local quadratic) and the
# changepoint bootstrap helpers. Checks the Julia port against the archived MATLAB
# outputs in outputs/saved/empirical and against MATLAB R2026b reference numbers
# pasted below. No MATLAB needed.
#
#   julia --project=julia julia/test/benchmarks_test.jl

using Test, MAT, DataFrames, Statistics

const JROOT = normpath(joinpath(@__DIR__, ".."))
const ROOT = normpath(joinpath(JROOT, ".."))

# Load the engines into a throwaway parent module (independent of other ports).
module BenchKR
const SRC = normpath(joinpath(@__DIR__, "..", "src"))
include(joinpath(SRC, "compat.jl"))
for f in ("arma11_profile_nll", "fit_arma11_bootstrap_noise", "fit_ar1_bootstrap_noise",
          "simulate_arma11_stationary", "fit_broken_trend_grid", "estimate_quadratic_benchmark",
          "estimate_broken_trend_benchmark", "bootstrap_broken_trend_arma11", "estimate_local_quadratic")
    include(joinpath(SRC, "methods", f * ".jl"))
end
end
using .BenchKR.Compat
using .BenchKR.EstimateQuadraticBenchmark, .BenchKR.EstimateBrokenTrendBenchmark, .BenchKR.EstimateLocalQuadratic
using .BenchKR.FitArma11BootstrapNoise, .BenchKR.FitAr1BootstrapNoise, .BenchKR.BootstrapBrokenTrendArma11
using .BenchKR.SimulateArma11Stationary, .BenchKR.FitBrokenTrendGrid

const C = matread(joinpath(ROOT, "data", "Configuration.mat"))["C"]
const RESULTS = readtable(joinpath(ROOT, "outputs", "saved", "empirical", "Empirical_Results.csv"))
const DIAG = readtable(joinpath(ROOT, "outputs", "saved", "empirical", "Changepoint_Diagnostics.csv"))
const OUT = mktempdir()
const NAMES = cellstr(C["names"])

# MATLAB R2026b: fit_{arma11,ar1}_bootstrap_noise on the changepoint residuals.
# (spec, name) => (phi, theta, innovationVariance) for the noise model used by
# run_empirical (ARMA11 monthly, AR1 annual).
const ML_NOISE = Dict(
    ("monthly", "NASA") => (0.628200874222679, -0.262827660632919, 0.00989827184588965),
    ("monthly", "NOAA") => (0.638459541689574, -0.241188674906752, 0.00724042094506007),
    ("monthly", "HadCRU") => (0.665526536280902, -0.291972469051414, 0.00810032159686095),
    ("monthly", "Berk") => (0.575306895599839, -0.177476956576728, 0.0101703349047141),
    ("monthly", "ERA5") => (0.71280329181156, -0.289073265060877, 0.00849908065934349),
    ("monthly", "Mean") => (0.661265407814391, -0.271060915516217, 0.00794692547713804),
    ("annual", "NASA") => (0.0232550457485009, 0.0, 0.00247666290940585),
    ("annual", "NOAA") => (-0.0384228780889794, 0.0, 0.00199808350603348),
    ("annual", "HadCRU") => (-0.118143953876502, 0.0, 0.00239943706176161),
    ("annual", "Berk") => (-0.139155099838241, 0.0, 0.00245592997413206),
    ("annual", "ERA5") => (0.205158050174716, 0.0, 0.00340429790536992))

# MATLAB: deterministic window estimates of bootstrap_broken_trend_arma11, NASA monthly.
const ML_WINDOWS_NASA = [0.0, 0.120411984571292, 0.136925628169645, 0.158688641918468, 0.0, 0.0, 0.0, 0.0]

quiet(f) = redirect_stdout(f, devnull)

function archived(kind, name, method, obj, col="Estimate")
    r = RESULTS[(RESULTS.Dataset .== name) .& (RESULTS.Method .== method) .&
                (RESULTS.Specification .== kind) .& (RESULTS.Object .== obj), col]
    @assert length(r) == 1
    return r[1]
end

function config(kind, name, method)
    o = deepcopy(C[kind][name][method])
    o["datasets"] = [name]
    o["outputDir"] = joinpath(OUT, kind, name, method)
    return o
end

input_file(kind) = joinpath(ROOT, "data", kind == "monthly" ? "Monthly_HadISST.csv" : "Annual_HadISST.csv")
series(kind) = kind == "monthly" ? NAMES : NAMES[1:5]

const TOL = 1e-8
const objs = ("position", "velocity", "acceleration")

@testset "benchmark point estimates vs archived MATLAB output" begin
    for kind in ("monthly", "annual"), name in series(kind)
        input = input_file(kind)
        @testset "$kind $name quadratic" begin
            E = quiet(() -> estimate_quadratic_benchmark(input, config(kind, name, "quadratic")))["detail"][name]
            for (f, o) in zip(objs, ("x", "v", "a"))
                @test abs(E[f]["endpoint"] - archived(kind, name, "quadratic", o)) < TOL
                @test abs(E[f]["endpoint_ci_low"] - archived(kind, name, "quadratic", o, "CILow")) < TOL
                @test abs(E[f]["endpoint_ci_high"] - archived(kind, name, "quadratic", o, "CIHigh")) < TOL
            end
            @test abs(E["sample"]["t"][1] - archived(kind, name, "quadratic", "x", "StartTime")) < TOL
            @test abs(E["sample"]["t"][end] - archived(kind, name, "quadratic", "x", "EndTime")) < TOL
        end
        @testset "$kind $name changepoint" begin
            E = quiet(() -> estimate_broken_trend_benchmark(input, config(kind, name, "changepoint")))["detail"][name]
            @test abs(E["breakDate"] - archived(kind, name, "changepoint", "x", "BreakDate")) < TOL
            @test abs(E["position"]["endpoint"] - archived(kind, name, "changepoint", "x")) < TOL
            @test abs(E["velocity"]["endpoint"] - archived(kind, name, "changepoint", "v")) < TOL
            # Noise model of the changepoint bootstrap (deterministic Nelder-Mead fit).
            nz = kind == "monthly" ? fit_arma11_bootstrap_noise(E["resid"]) : fit_ar1_bootstrap_noise(E["resid"])
            phi, theta, s2 = ML_NOISE[(kind, name)]
            @test abs(nz["phi"] - phi) < 1e-6
            @test abs(nz["theta"] - theta) < 1e-6
            @test abs(nz["innovationVariance"] / s2 - 1) < 1e-6
            @test nz["optimizerExitFlag"] == 1
            d = DIAG[(DIAG.Specification .== kind) .& (DIAG.Dataset .== name), :]
            @test abs(nz["phi"] - d.AR1[1]) < 1e-6 && abs(nz["theta"] - d.MA1[1]) < 1e-6
            @test abs(sqrt(nz["innovationVariance"]) - d.InnovationSD[1]) < 1e-8
            # Grid helper reproduces the point fit.
            g = fit_broken_trend_grid(E["sample"]["t"], E["sample"]["Z"], E["sample"]["y"], E["candidateBreakDates"])
            @test abs(g["breakDate"][1] - E["breakDate"]) < TOL
            @test maximum(abs.(g["coeff"][:, 1] - E["coeff"])) < TOL
        end
        @testset "$kind $name kernel" begin
            o = config(kind, name, "kernel"); o["bootstrap"]["B"] = 0
            E = quiet(() -> estimate_local_quadratic(input, o))["detail"][name]
            for (f, ob) in zip(objs, ("x", "v", "a"))
                @test abs(E[f]["endpoint"] - archived(kind, name, "kernel", ob)) < TOL
            end
            @test abs(E["averageAcceleration"]["estimate"] - archived(kind, name, "kernel", "average_a")) < TOL
            @test abs(E["actualT0"] - archived(kind, name, "kernel", "x", "ActualT0")) < TOL
            @test size(E["bootstrapStats"]) == (0, 6)
        end
    end
end

@testset "monthly reporting paths vs archived" begin
    input = input_file("monthly")
    for name in NAMES
        for method in ("kernel", "quadratic", "changepoint")
            o = config("monthly", name, method)
            fit = quiet() do
                method == "kernel" ? (o["bootstrap"]["B"] = 0; estimate_local_quadratic(input, o)) :
                method == "quadratic" ? estimate_quadratic_benchmark(input, o) : estimate_broken_trend_benchmark(input, o)
            end
            E = fit["detail"][name]
            t = E["sample"]["t"]
            # As matlab/private/collect_empirical.m
            v = if method == "kernel"
                h = Float64(fit["options"]["kernel"]["bandwidthYears"]); y = E["yAdj"]; V = zeros(length(t), 3)
                for k in eachindex(t)
                    u = (t .- t[k]) ./ h; ix = abs.(u) .< 1; uu = u[ix]; w = sqrt.((1 .- abs.(uu) .^ 3) .^ 3)
                    X = hcat(ones(length(uu)), uu, uu .^ 2); b = (X .* w) \ (y[ix] .* w)
                    V[k, :] = [b[1], 10b[2] / h, 200b[3] / h^2]
                end
                @test maximum(abs.(V[:, 1] - E["xFull"])) < TOL
                V
            elseif method == "quadratic"
                b = E["coeff"]; tt = t .- mean(t)
                hcat(b[1] .+ b[2] .* tt .+ b[3] .* tt .^ 2, 10 .* (b[2] .+ 2b[3] .* tt), fill(200b[3], length(t)))
            else
                b = E["coeff"]; tt = t .- E["tRef"]
                hcat(b[1] .+ b[2] .* tt .+ b[3] .* max.(t .- E["breakDate"], 0),
                     10 .* (b[2] .+ b[3] .* (t .>= E["breakDate"])), zeros(length(t)))
            end
            P = readtable(joinpath(ROOT, "outputs", "saved", "empirical", "reporting", "$(name)_$(method)_paths.csv"))
            @test size(P, 1) == length(t)
            @test maximum(abs.(Matrix(P[:, ["t", "x", "v", "a"]]) - hcat(t, v))) < TOL
        end
    end
end

@testset "bootstraps: shapes, reproducibility, plausibility" begin
    input = input_file("monthly")
    # Kernel moving-block bootstrap (NASA, B = 199).
    o = config("monthly", "NASA", "kernel"); o["bootstrap"]["B"] = 199
    E1 = quiet(() -> estimate_local_quadratic(input, o))["detail"]["NASA"]
    E2 = quiet(() -> estimate_local_quadratic(input, o))["detail"]["NASA"]
    @test size(E1["bootstrapStats"]) == (199, 6)
    @test E1["bootstrapStats"] == E2["bootstrapStats"]
    @test all(isfinite, E1["averageAcceleration"]["bootstrap"])
    for f in objs
        @test E1[f]["endpoint_ci_low"] < E1[f]["endpoint"] < E1[f]["endpoint_ci_high"]
    end
    # Archived B = 1999 velocity interval [0.324, 0.668]; Monte Carlo error only.
    @test 0.2 < E1["velocity"]["endpoint_ci_low"] < 0.45 && 0.55 < E1["velocity"]["endpoint_ci_high"] < 0.8
    # Only the contrast changes with averageStartYear (run_kernel_windows.m assertion).
    o2 = deepcopy(o); o2["kernel"]["averageStartYear"] = 2010
    E3 = quiet(() -> estimate_local_quadratic(input, o2))["detail"]["NASA"]
    @test maximum(abs.(E3["bootstrapStats"] - E1["bootstrapStats"])) < 1e-10
    # parfor branch: per-draw seeds, independent of the worker count.
    op = deepcopy(o); op["bootstrap"]["useParallel"] = true; op["bootstrap"]["B"] = 50
    op["bootstrap"]["nWorkers"] = 4; a = quiet(() -> estimate_local_quadratic(input, op))["detail"]["NASA"]["bootstrapStats"]
    op["bootstrap"]["nWorkers"] = 1; b = quiet(() -> estimate_local_quadratic(input, op))["detail"]["NASA"]["bootstrapStats"]
    @test a == b

    # Changepoint full-search bootstrap (NASA, run_empirical options, B = 19 and 199).
    E = quiet(() -> estimate_broken_trend_benchmark(input, config("monthly", "NASA", "changepoint")))["detail"]["NASA"]
    t = E["sample"]["t"]
    raw = readtable(input); last = findlast(isfinite, raw.NASA); T0 = raw.t[last-120]
    starts = [T0]; labels = ["past_decade"]
    for yr in (2010, 2012, 2014, 2015, 2016, 2018, 2020)
        push!(starts, t[findfirst(t .>= yr)]); push!(labels, "since_$yr")
    end
    for B in (19, 199)
        opt = Opts("noiseModel" => "ARMA11", "B" => B, "alpha" => 0.1, "seed" => 558000 + 10000 + 3000,
                   "windowT0" => starts, "windowNames" => labels)
        z = bootstrap_broken_trend_arma11(E, opt)
        @test z["estimates"][1:3] ≈ [archived("monthly", "NASA", "changepoint", "x"),
                                     archived("monthly", "NASA", "changepoint", "v"), 0.0] atol = TOL
        @test size(z["intervals"]) == (4, 2) && all(isnan, z["intervals"][3, :])
        @test all(z["intervals"][[1, 2, 4], 1] .<= z["intervals"][[1, 2, 4], 2])
        @test size(z["draws"]) == (B, 4) && size(z["coefficients"]) == (10, B)
        @test length(z["breakDates"]) == B && length(z["slopeChangeDraws"]) == B && z["validDraws"] == B
        @test z["seeds"] == 558000 + 13000 .+ (1:B)
        @test size(z["windows"]) == (8, 8) && z["windows"].Window == labels
        @test maximum(abs.(z["windows"].Estimate - ML_WINDOWS_NASA)) < TOL
        @test size(z["fixedBreakIntervals"]) == (2, 2)
        @test z["noise"]["optimizerExitFlag"] == 1
        z2 = bootstrap_broken_trend_arma11(E, opt)
        @test z2["draws"] == z["draws"]
    end

    # Stationary ARMA(1,1) simulator: variance and lag-1 autocorrelation.
    U = simulate_arma11_stationary(Opts("phi" => 0.6, "theta" => -0.3, "innovationVariance" => 0.01), 200, 1:2000)
    @test size(U) == (200, 2000)
    @test abs(var(vec(U)) - 0.01 * (1 + 0.09 - 0.36) / 0.64) < 5e-4
end
