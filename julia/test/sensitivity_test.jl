# Tests for the sensitivity engines (no MATLAB needed):
#   julia --project=julia julia/test/sensitivity_test.jl
#
# Reference numbers were produced with MATLAB R2026b on 2026-11-23:
#  * writers: the five monthly SS point fits (estimate_monthly_state_space, C.monthly.<NAME>.ss,
#    bootstrap.B = 0, averageAcceleration.T0 as in run_empirical.m) were combined as in
#    write_parameter_tables.m and passed to the MATLAB writers. The fields the writers consume
#    are stored in fixtures/sensitivity/point_fit_*.csv; MATLAB's CSV/TeX output is in
#    fixtures/sensitivity/expected/.
#  * velocity-RW model: estimate_velocity_rw_robustness(Monthly_HadISST.csv, o) with the
#    options of run_sensitivity.m (covariates = monthly SS defaults).

module KRSensitivityTest
const SRC = normpath(joinpath(@__DIR__, "..", "src"))
include(joinpath(SRC, "compat.jl"))
include(joinpath(SRC, "sensitivity", "estimate_velocity_rw_robustness.jl"))
include(joinpath(SRC, "sensitivity", "write_diagnostics.jl"))
include(joinpath(SRC, "sensitivity", "write_ss_parameter_appendix_tables.jl"))
end

using Test, DataFrames, CSV
using .KRSensitivityTest.Compat
using .KRSensitivityTest.EstimateVelocityRwRobustness
using .KRSensitivityTest.WriteDiagnostics
using .KRSensitivityTest.WriteSsParameterAppendixTables
const VRW = KRSensitivityTest.EstimateVelocityRwRobustness

const FX = joinpath(@__DIR__, "fixtures", "sensitivity")
const DATA = normpath(joinpath(@__DIR__, "..", "..", "data", "Monthly_HadISST.csv"))
const NAMES = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5"]

"Rebuild the combined `detail`/`opts` input; `matshapes=true` mimics MAT.jl shapes."
function fixture_input(; matshapes::Bool)
    V = readtable(joinpath(FX, "point_fit_vStd.csv"))
    P = CSV.read(joinpath(FX, "point_fit_params.csv"), DataFrame)
    wnames = ["NINO34_polydeg0", "NINO34_polydeg1", "NINO34_polydeg2", "volc2_polydeg0",
              "volc2_polydeg1", "ssn_polydeg0", "ssn_polydeg1"]
    shape(v) = matshapes ? reshape(v, :, 1) : v              # MATLAB column -> Kx1 matrix
    detail = Opts()
    for n in NAMES
        R = P[P.Dataset .== n, :]
        get1(f) = R.Value[R.Field .== f][1]
        getv(f) = R.Value[R.Field .== f]
        params = Opts("q" => get1("q"), "rho" => get1("rho"), "ma" => get1("ma"),
                      "sig2u" => get1("sig2u"), "beta" => shape(getv("beta")),
                      "gamma" => shape(getv("gamma")))
        pe = Opts("paramsHat" => params, "setup" => Opts("dt" => get1("dt")),
                  "logLik" => get1("logLik"), "thetaHat" => shape(getv("thetaHat")),
                  "filter" => Opts("vStd" => shape(V[!, n])))
        detail[n] = Opts("pointEstimate" => pe,
                         "sample" => Opts("WNames" => matshapes ? permutedims(Any[wnames...]) : wnames))
    end
    cov = matshapes ?
        Opts("names" => Any["NINO34" "volc2" "ssn"], "maxLags" => [12.0 12.0 12.0],
             "almonDegrees" => [2.0 1.0 1.0], "standardize" => true) :
        Opts("names" => ["NINO34", "volc2", "ssn"], "maxLags" => [12, 12, 12],
             "almonDegrees" => [2, 1, 1], "standardize" => true)
    opts = Opts("covariates" => cov, "datasets" => matshapes ? permutedims(Any[NAMES...]) : NAMES)
    return Opts("detail" => detail, "opts" => opts)
end

"Max relative difference between two CSV files with identical header/text cells."
function csv_maxrel(a, b)
    A = readtable(a); B = readtable(b)
    @test names(A) == names(B)
    @test nrow(A) == nrow(B)
    m = 0.0
    for c in names(A)
        if eltype(A[!, c]) <: Real
            for (x, y) in zip(A[!, c], B[!, c])
                (isnan(x) && isnan(y)) && continue
                m = max(m, abs(x - y) / max(abs(y), 1e-300))
            end
        else
            @test A[!, c] == B[!, c]
        end
    end
    return m
end

const EXPECTED_FILES = ["SS_ParameterAppendix_Dynamics.csv", "SS_ParameterAppendix_BetaBasis.csv",
    "SS_ParameterAppendix_ImpliedLagWeights.csv", "SS_ParameterAppendix_MonthlyVarianceScales.csv"]

@testset "parameter appendix and diagnostics writers" begin
    for matshapes in (true, false)
        inp = fixture_input(; matshapes)
        out = mktempdir()
        res = write_ss_parameter_appendix_tables(inp, Opts("outputDir" => out))
        @test names(res["dynamicsTable"])[1:3] == ["Dataset", "q", "sqrt_q"]
        @test res["dynamicsTable"].Dataset == NAMES
        for f in EXPECTED_FILES
            @test csv_maxrel(joinpath(out, f), joinpath(FX, "expected", f)) < 1e-12
        end
        @test read(joinpath(out, "SS_ParameterAppendix_Tables.tex"), String) ==
              read(joinpath(FX, "expected", "SS_ParameterAppendix_Tables.tex"), String)

        # write_diagnostics, both in-memory and through a .jls checkpoint
        f1 = joinpath(out, "ResidualDiagnostics.csv")
        write_diagnostics(inp, f1)
        @test csv_maxrel(f1, joinpath(FX, "expected", "ResidualDiagnostics.csv")) < 1e-10
        jls = save_checkpoint(joinpath(out, "Combined_Monthly_Point_Fits.jls"), inp)
        f2 = joinpath(out, "ResidualDiagnostics_jls.csv")
        write_diagnostics(jls, f2)
        @test read(f1, String) == read(f2, String)
    end
end

# MATLAB thetaHat for NASA (fminunc exit flag 5) and the corresponding outputs.
const THETA_NASA = [0.020089463534327216, -0.058092705337725981, 0.046836268390772769,
    -0.0041709013092311436, 0.0001660860002659269, 0.0043030120429207747, -0.0084873330363554027,
    0.81078083741573403, -0.2458533326874337, -10.12332604079803, -4.7008816552104937,
    0.85832860494330432, 0.59039475108823591, 0.64195429398434956, -0.22264493856991535,
    -0.45850511987655213, -0.39605338325081885, -0.67046781264929778, -0.38339718708047399,
    -0.49992490987951682, -0.11705319626213553, 0.081871673490756289]
const REF_NASA = (logLik=1580.2037275103171, xT=1.4415511226647491, vT=0.046490865826523148,
                  xbar=1.3275463458358627, vbar=0.045971706771044743, a3T=0.072612624539629772,
                  a1_1=0.13677382522023229, T=1748)

@testset "velocity-RW filter/smoother at MATLAB thetaHat (NASA)" begin
    o = VRW.default_options_local(); o["datasets"] = ["NASA"]
    data = VRW.prepare_data_local(readtable(DATA), o)
    sample = VRW.build_sample_local(data, "NASA", o)
    @test sample["T"] == REF_NASA.T
    setup = VRW.build_setup_local(sample, o["stateSpace"])
    @test length(VRW.initial_theta_local(sample, setup)) == length(THETA_NASA)
    nll, filt, pred, params = VRW.negloglik_local(THETA_NASA, sample, setup, o["stateSpace"], false)
    @test abs(-nll - REF_NASA.logLik) < 1e-8
    a = VRW.rts_smoother_local(filt, pred, VRW.state_transition_local(params, setup))["alphaSmooth"]
    @test size(a) == (4, REF_NASA.T)
    @test abs(a[1, end] - REF_NASA.xT) < 1e-9
    @test abs(a[2, end] - REF_NASA.vT) < 1e-9
    @test abs(a[3, end] - REF_NASA.a3T) < 1e-9
    @test abs(a[1, 1] - REF_NASA.a1_1) < 1e-9
end

@testset "velocity-RW full estimation (NASA)" begin
    # Options as in run_sensitivity.m (covariates from the monthly SS fit options),
    # passed with MAT.jl shapes.
    cov = Opts("names" => Any["NINO34" "volc2" "ssn"], "standardize" => true,
               "maxLags" => [12.0 12.0 12.0], "almonDegrees" => [2.0 1.0 1.0],
               "includeMonthlyDummies" => false)
    out = mktempdir()
    o = Opts("datasets" => Any["NASA";;], "rebaseData" => true, "outputDir" => out,
             "covariates" => cov, "figure" => Opts("visible" => "off"))
    fit = estimate_velocity_rw_robustness(DATA, o)
    E = fit["detail"]["NASA"]["estimate"]
    a = E["smoother"]["alphaSmooth"]
    @test E["exitflag"] > 0
    # Optimizer stopping points differ (MATLAB fminunc vs Optim BFGS); the likelihood is
    # flat at the 1e-7 level, so endpoints agree to a few 1e-6 relative.
    @test abs(E["logLik"] - REF_NASA.logLik) < 1e-5
    @test abs(a[1, end] / REF_NASA.xT - 1) < 1e-5
    @test abs(a[2, end] / REF_NASA.vT - 1) < 2e-5
    @test abs(fit["detail"]["NASA"]["estimandsScaled"]["v"]["trailing60"] / (10 * REF_NASA.vbar) - 1) < 2e-5
    @test maximum(abs.(E["thetaHat"] .- THETA_NASA)) < 1e-3
    # archived reporting/VelocityModel_Comparison.csv (NASA row)
    @test abs(a[1, end] - 1.44155231156707) < 1e-5
    @test abs(10 * a[2, end] - 0.464911802825765) < 1e-4
    @test isfile(joinpath(out, "XVRobustness_Table1_Position.csv"))
    @test isfile(joinpath(out, "XVRobustness_Table2_Velocity.csv"))
    @test isfile(joinpath(out, "XVRobustness_Output.jls"))
    T = readtable(joinpath(out, "XVRobustness_Table2_Velocity.csv"))
    @test names(T) == ["Dataset", "Endpoint_Est", "Trailing60_Est"]
end
