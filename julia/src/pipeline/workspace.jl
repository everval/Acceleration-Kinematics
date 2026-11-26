# Workspace staging, input manifests and snapshot verification
# (matlab/private/stage_data.m, estimate_item.m staging block,
#  engines/methods/verify_engine_inputs.m, matlab/verify_snapshot.m).

"Repository root (the folder containing `data/`, `outputs/`, `matlab/`, `julia/`)."
const PACKAGE_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
"Julia source folder whose files are hashed into every run manifest."
const JULIA_SRC = normpath(joinpath(@__DIR__, ".."))

const STAGED_DATA = ["Monthly_HadISST.csv", "Annual_HadISST.csv", "Monthly_NoCovariates.csv",
                     "Annual_Baseline_Offsets.csv", "Monthly_Smoothing_References.csv", "Configuration.mat"]
const ENGINE_FOLDERS = ["empirical", "sensitivity", "accuracy", "smooth_coverage", "reference_coverage"]

_relfiles(dir) = sort([relpath(joinpath(r, f), dir) for (r, _, fs) in walkdir(dir) for f in fs])

"""
    stage_workspace(run; root=PACKAGE_ROOT) -> work

Create `run/work` once per run: copy the frozen inputs (including
`data/Simulation/`), create the engine folders and write `SHA256SUMS.tsv`, which
hashes the staged data and the Julia sources. A later call with the same run checks
that the manifest still matches (same release) and returns the existing workspace.
"""
function stage_workspace(run::AbstractString; root::AbstractString=PACKAGE_ROOT)
    work = joinpath(run, "work")
    mkpath_if(run)
    if !isdir(work)
        pending = mktempdir(run; cleanup=false)
        try
            data = joinpath(pending, "data")
            mkpath(data)
            for f in STAGED_DATA
                cp(joinpath(root, "data", f), joinpath(data, f))
            end
            cp(joinpath(root, "data", "Simulation"), joinpath(data, "Simulation"))
            for f in ENGINE_FOLDERS
                mkpath(joinpath(pending, f))
            end
            write_manifest(pending)
            mv(pending, work)
        finally
            isdir(pending) && rm(pending; recursive=true, force=true)
        end
    end
    verify_engine_inputs(work)
    return work
end

function write_manifest(work::AbstractString)
    rows = String[]
    for f in _relfiles(joinpath(work, "data"))
        push!(rows, file_sha256(joinpath(work, "data", f)) * "\t" * "data/" * f)
    end
    for f in _relfiles(JULIA_SRC)
        endswith(f, ".jl") || continue
        push!(rows, file_sha256(joinpath(JULIA_SRC, f)) * "\t" * "src/" * f)
    end
    write(joinpath(work, "SHA256SUMS.tsv"), join(rows, "\n") * "\n")
end

"""
    verify_engine_inputs(work) -> snapshot

Check the staged data and the Julia estimator sources against the workspace manifest
before fitting or resuming. Returns the SHA-256 of the manifest (the run snapshot).
"""
function verify_engine_inputs(work::AbstractString)
    manifest = joinpath(work, "SHA256SUMS.tsv")
    isfile(manifest) || error("Missing estimation manifest: $manifest")
    for line in eachline(manifest)
        isempty(strip(line)) && continue
        digest, relative = split(line, '\t')
        file = startswith(relative, "src/") ? joinpath(JULIA_SRC, relative[5:end]) : joinpath(work, relative)
        isfile(file) && file_sha256(file) == digest ||
            error("Estimation input or code changed: $relative. Use a fresh RunID.")
    end
    return file_sha256(manifest)
end

"""
    verify_snapshot(; root=PACKAGE_ROOT)

Check the frozen data, saved results and MATLAB code listed in `data/SNAPSHOT.csv`
(byte counts and SHA-256), like `matlab/verify_snapshot.m`.
"""
function verify_snapshot(; root::AbstractString=PACKAGE_ROOT)
    T = readtable(joinpath(root, "data", "SNAPSHOT.csv"))
    for r in eachrow(T)
        file = joinpath(root, r.RelativePath)
        isfile(file) || error("Missing file: $file")
        filesize(file) == r.Bytes || error("Size mismatch: $file")
        file_sha256(file) == r.SHA256 || error("Changed snapshot file: $file")
    end
    println("SNAPSHOT PASS: $(nrow(T)) data, result and code files verified.")
end

"Folder layout helpers mirroring MATLAB's `fileparts(mfilename('fullpath'))`."
engine_dir(work, name) = joinpath(work, name)
data_dir(work) = joinpath(work, "data")

"Run `f()` with stdout discarded when `quiet` (MATLAB `evalc`). Not used under threads."
function quietly(f, quiet::Bool)
    quiet || return f()
    return redirect_stdout(f, devnull)
end

"Format a number like MATLAB `string(x)` / `%g` (1.0 -> \"1\", 0.75 -> \"0.75\")."
gstr(x::Real) = @sprintf("%g", x)

"Exception report string (MATLAB `getReport(ME,'extended')`)."
report(e, bt) = sprint(showerror, e, bt)
