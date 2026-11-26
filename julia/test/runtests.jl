# Run all port tests. Each file checks the Julia engines against reference numbers
# produced by MATLAB R2026b and against outputs/saved; MATLAB is not needed.
#
# Every file builds its own scratch parent module, so each runs in a fresh process
# (sharing one `Main` would make the per-file `using .X.Compat` imports collide).
using Test

const TESTDIR = @__DIR__
const PROJECT = normpath(joinpath(TESTDIR, ".."))
const FILES = ["benchmarks_test.jl", "estimate_annual_state_space_test.jl",
               "estimate_monthly_state_space_test.jl", "sensitivity_test.jl", "pipeline_test.jl", "reporting_test.jl"]

@testset "KinematicsReplication" begin
    for f in FILES
        path = joinpath(TESTDIR, f)
        isfile(path) || continue
        cmd = `$(Base.julia_cmd()) --project=$PROJECT --threads=$(Threads.nthreads()) $path`
        @testset "$f" begin
            @test success(pipeline(cmd; stdout=stdout, stderr=stderr))
        end
    end
end
