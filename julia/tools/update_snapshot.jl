# Maintainer tool: rewrite data/SNAPSHOT.csv (path, byte count, SHA-256) for a new
# release. `verify_snapshot()` and MATLAB `verify_snapshot` check against it.
#
# Run it ONLY after checking that data/ and outputs/saved/ are the intended frozen
# release: it re-hashes whatever is on disk. Use `--check` to list the differences
# without writing.
#
#   julia --project=julia julia/tools/update_snapshot.jl [--check]
using KinematicsReplication
using KinematicsReplication.Compat: file_sha256
using Printf

const ROOT = KinematicsReplication.Pipeline.PACKAGE_ROOT
const SNAP = joinpath(ROOT, "data", "SNAPSHOT.csv")

# Covered: documentation and metadata at the root, frozen inputs, archived results,
# and all MATLAB, Julia and Python code. Generated output and SNAPSHOT.csv are not.
const TOP = [".gitattributes", ".gitignore", "CITATION.cff", "DATA_SOURCES.md", "LICENSE",
             "README.md", "VALIDATION.md"]
const TREES = ["data", "outputs/saved", "matlab", "julia", "validation"]

function snapshot_files()
    files = String[]
    for f in TOP
        isfile(joinpath(ROOT, f)) || error("Missing $f")
        push!(files, f)
    end
    for tree in TREES, (dir, _, fs) in walkdir(joinpath(ROOT, tree)), f in fs
        rel = replace(relpath(joinpath(dir, f), ROOT), '\\' => '/')
        (startswith(f, ".") || rel == "data/SNAPSHOT.csv") && continue
        push!(files, rel)
    end
    return sort(files)
end

function main(check::Bool)
    old = Dict{String,String}()
    if isfile(SNAP)
        for line in Iterators.drop(eachline(SNAP), 1)
            p, b, h = split(line, ',')
            old[p] = "$b,$h"
        end
    end
    rows = String[]
    for f in snapshot_files()
        path = joinpath(ROOT, f)
        entry = "$(filesize(path)),$(file_sha256(path))"
        status = !haskey(old, f) ? "added" : old[f] == entry ? "" : "changed"
        isempty(status) || println(rpad(status, 8), f)
        push!(rows, "$f,$entry")
    end
    foreach(p -> println("removed ", p), setdiff(keys(old), snapshot_files()))
    if !check
        write(SNAP, "RelativePath,Bytes,SHA256\n" * join(rows, "\n") * "\n")
        println("Wrote $(length(rows)) entries to $SNAP")
    end
end

main("--check" in ARGS)
