"""
    Compat

MATLAB-compatibility layer shared by every engine module. Nothing here is specific
to the paper; it reproduces the MATLAB semantics the engines rely on:

* options/fit structs are `Dict{String,Any}` with MATLAB field names (`Opts`);
* `merge_opts` is MATLAB's recursive `merge_structs_local`;
* `prctile` is Statistics Toolbox `prctile` (midpoint rule, NaNs dropped);
* `fminsearch` is a line-by-line port of MATLAB's Nelder–Mead (same initial simplex,
  same coefficients, same stopping rules), so profile-likelihood fits agree closely;
* `fminunc` is a quasi-Newton (BFGS) minimiser from Optim with MATLAB-like options
  and exit flags;
* `readtable`/`writetable` read and write CSV files like MATLAB (missing -> NaN);
* `file_sha256`, `save_checkpoint`/`load_checkpoint` (atomic, Serialization-based);
* `draw_rng(seed)` gives the reproducible per-draw stream that replaces
  `rng(seed,'twister')` / `RandStream('mt19937ar','Seed',seed)`. Draws are NOT
  identical to MATLAB's; they are statistically equivalent and reproducible.
* `parallel_map` replaces `parfor` (threads; results independent of thread count
  because every draw owns its seed).
"""
module Compat

using CSV, DataFrames, LinearAlgebra, Statistics, Random, Printf, SHA, Serialization
using Optim, LineSearches
using SpecialFunctions: erfc
using ADTypes: AutoFiniteDiff
import FiniteDiff

export Opts, opts, merge_opts, getopt, hasopt, setopt!, cellstr, numvec, isemptyopt, scalar,
       prctile, matlab_quantile_sorted, fminsearch, fminunc, finite_difference_hessian,
       readtable, writetable, file_sha256, save_checkpoint, load_checkpoint,
       draw_rng, parallel_map, normcdf, mkpath_if, vcat_tables, isequaln_opts,
       log_printf

# ---------------------------------------------------------------------------
# Struct-like options
# ---------------------------------------------------------------------------

"Options and fit results mirror MATLAB structs as string-keyed dictionaries."
const Opts = Dict{String,Any}

"""
    opts(pairs...) -> Opts

Build a (possibly nested) options dictionary: `opts("bootstrap" => opts("B" => 0))`.
Nested `NamedTuple`s and `Dict`s with Symbol keys are converted recursively.
"""
opts(pairs::Pair...) = Opts(String(first(p)) => _to_opts(last(p)) for p in pairs)
_to_opts(x::AbstractDict) = Opts(String(k) => _to_opts(v) for (k, v) in x)
_to_opts(x::NamedTuple) = Opts(String(k) => _to_opts(v) for (k, v) in pairs(x))
_to_opts(x) = x

"""
    merge_opts(a, b) -> Opts

Recursive merge: fields in `b` overwrite fields in `a` (MATLAB `merge_structs_local`).
Neither argument is mutated. `b === nothing` or an empty value returns a copy of `a`.
"""
function merge_opts(a::AbstractDict, b)
    out = Opts(String(k) => _deepcopy_opt(v) for (k, v) in a)
    (b === nothing || isemptyopt(b)) && return out
    for (k, v) in b
        k = String(k)
        if v isa AbstractDict && haskey(out, k) && out[k] isa AbstractDict
            out[k] = merge_opts(out[k], v)
        else
            out[k] = _deepcopy_opt(v)
        end
    end
    return out
end
_deepcopy_opt(v::AbstractDict) = Opts(String(k) => _deepcopy_opt(x) for (k, x) in v)
_deepcopy_opt(v) = deepcopy(v)

"`hasopt(d, \"a\", \"b\")` is MATLAB `isfield(d,'a') && isfield(d.a,'b')`."
function hasopt(d, keys::AbstractString...)
    cur = d
    for k in keys
        (cur isa AbstractDict && haskey(cur, k)) || return false
        cur = cur[k]
    end
    return true
end

"`getopt(d, \"a\", \"b\"; default=x)` returns `d.a.b`, or `default` when absent."
function getopt(d, keys::AbstractString...; default=nothing)
    hasopt(d, keys...) || return default
    cur = d
    for k in keys
        cur = cur[k]
    end
    return cur
end

"`setopt!(d, value, \"a\", \"b\")` sets `d.a.b = value`, creating intermediate levels."
function setopt!(d::AbstractDict, value, keys::AbstractString...)
    cur = d
    for k in keys[1:end-1]
        if !(haskey(cur, k) && cur[k] isa AbstractDict)
            cur[k] = Opts()
        end
        cur = cur[k]
    end
    cur[keys[end]] = value
    return d
end

"MATLAB `isempty` for option values (`[]`, `''`, `{}` and `nothing` are empty)."
isemptyopt(x::Nothing) = true
isemptyopt(x::AbstractArray) = isempty(x)
isemptyopt(x::AbstractString) = isempty(x)
isemptyopt(x::AbstractDict) = false
isemptyopt(x) = false

"Normalise MATLAB cell arrays of char (as loaded by MAT.jl) to `Vector{String}`."
cellstr(x::AbstractString) = [String(x)]
cellstr(x::AbstractArray) = String[String(v) for v in vec(x)]
cellstr(x::Nothing) = String[]

"Normalise a numeric option (scalar, row, column or 0x0 `[]`) to `Vector{Float64}`."
numvec(x::Number) = [Float64(x)]
numvec(x::AbstractArray) = Float64[Float64(v) for v in vec(x)]
numvec(x::Nothing) = Float64[]

"Extract a scalar from a MAT.jl value that might be a 1x1 matrix."
scalar(x::Number) = x
scalar(x::AbstractArray) = (@assert length(x) == 1 "expected a scalar, got size $(size(x))"; first(x))

"""
    isequaln_opts(a, b)

MATLAB `isequaln` for option/key dictionaries: NaN == NaN, numeric types compared by
value, scalar vs 1x1 matrix treated as equal, vectors compared after `vec`.
"""
function isequaln_opts(a, b)
    if a isa AbstractDict && b isa AbstractDict
        Set(String.(keys(a))) == Set(String.(keys(b))) || return false
        return all(isequaln_opts(a[k], b[k]) for k in keys(a))
    end
    a isa AbstractArray && length(a) == 1 && !(a isa AbstractString) && (a = first(a))
    b isa AbstractArray && length(b) == 1 && !(b isa AbstractString) && (b = first(b))
    if a isa AbstractArray && b isa AbstractArray
        length(a) == length(b) || return false
        return all(isequaln_opts(x, y) for (x, y) in zip(vec(a), vec(b)))
    end
    if a isa Number && b isa Number
        return (isnan(a) && isnan(b)) || a == b
    end
    return isequal(a, b)
end

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

"""
    matlab_quantile_sorted(xs, p)

Quantile (`p` in [0,1]) of an already sorted, NaN-free vector using MATLAB's
`prctile` midpoint rule: the i-th order statistic sits at 100*(i-0.5)/n, with linear
interpolation and clamping to the extremes.
"""
function matlab_quantile_sorted(xs::AbstractVector{<:Real}, p::Real)
    n = length(xs)
    n == 0 && return NaN
    n == 1 && return float(xs[1])
    pos = n * p + 0.5          # 1-based fractional index
    pos <= 1 && return float(xs[1])
    pos >= n && return float(xs[n])
    lo = floor(Int, pos)
    w = pos - lo
    return (1 - w) * xs[lo] + w * xs[lo+1]
end

"""
    prctile(x, p; dims=nothing)

MATLAB Statistics Toolbox `prctile`. `p` is in percent (scalar or vector). NaNs are
ignored. For a vector `x` and `dims=nothing` returns a scalar (scalar `p`) or a
vector the length of `p`. With `dims=d` the result has size(x) with dimension `d`
replaced by `length(p)` (as in MATLAB).
"""
function prctile(x::AbstractVector{<:Real}, p::Real; dims=nothing)
    xs = sort!(filter(!isnan, collect(float.(x))))
    return matlab_quantile_sorted(xs, p / 100)
end
function prctile(x::AbstractVector{<:Real}, p::AbstractVector{<:Real}; dims=nothing)
    xs = sort!(filter(!isnan, collect(float.(x))))
    return [matlab_quantile_sorted(xs, q / 100) for q in p]
end
function prctile(x::AbstractArray{<:Real}, p; dims::Integer)
    ps = p isa Real ? [p] : collect(p)
    sz = collect(size(x))
    while length(sz) < dims
        push!(sz, 1)
    end
    xr = reshape(x, sz...)
    outsz = copy(sz)
    outsz[dims] = length(ps)
    out = Array{Float64}(undef, outsz...)
    for I in CartesianIndices(Tuple(sz[k] for k in eachindex(sz) if k != dims))
        idx = Tuple(I)
        pre = idx[1:dims-1]
        post = idx[dims:end]
        col = xr[pre..., :, post...]
        xs = sort!(filter(!isnan, collect(float.(col))))
        for (j, q) in enumerate(ps)
            out[pre..., j, post...] = matlab_quantile_sorted(xs, q / 100)
        end
    end
    return out
end
function prctile(x::AbstractMatrix{<:Real}, p)
    # MATLAB default: operate along the first non-singleton dimension.
    d = size(x, 1) == 1 ? 2 : 1
    return prctile(x, p; dims=d)
end

"Standard normal CDF via erfc (matches MATLAB's normcdf_local helpers)."
normcdf(z::Real) = 0.5 * erfc(-z / sqrt(2))

# ---------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------

"""
    fminsearch(f, x0; TolX=1e-4, TolFun=1e-4, MaxIter=200n, MaxFunEvals=200n)
        -> (x, fval, exitflag, output)

Port of MATLAB `fminsearch` (Lagarias et al. Nelder–Mead): initial simplex with 5%
steps (0.00025 for zero components), rho=1, chi=2, psi=0.5, sigma=0.5, identical
convergence test and exit flag (1 converged, 0 iteration/evaluation limit).
`x0` may be a scalar or a vector; `f` always receives a `Vector{Float64}`.
"""
function fminsearch(f, x0; TolX=1e-4, TolFun=1e-4, MaxIter=nothing, MaxFunEvals=nothing)
    x0v = x0 isa Number ? [Float64(x0)] : Float64.(vec(collect(x0)))
    n = length(x0v)
    maxiter = MaxIter === nothing ? 200 * n : Int(MaxIter)
    maxfun = MaxFunEvals === nothing ? 200 * n : Int(MaxFunEvals)
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    fun(x) = Float64(f(x))

    v = zeros(n, n + 1)
    fv = zeros(n + 1)
    v[:, 1] = x0v
    fv[1] = fun(x0v)
    func_evals = 1
    itercount = 0
    usual_delta, zero_term_delta = 0.05, 0.00025
    for j in 1:n
        y = copy(x0v)
        y[j] = y[j] != 0 ? (1 + usual_delta) * y[j] : zero_term_delta
        v[:, j+1] = y
        fv[j+1] = fun(y)
    end
    func_evals += n
    perm = sortperm(fv; alg=MergeSort)   # MATLAB sort is stable
    fv = fv[perm]
    v = v[:, perm]
    itercount = 1

    while func_evals < maxfun && itercount < maxiter
        if maximum(abs.(fv[1] .- fv[2:end])) <= max(TolFun, 10 * eps(fv[1])) &&
           maximum(abs.(v[:, 2:end] .- v[:, 1])) <= max(TolX, 10 * eps(maximum(v[:, 1])))
            break
        end
        xbar = vec(sum(v[:, 1:n]; dims=2)) ./ n
        xr = (1 + rho) .* xbar .- rho .* v[:, end]
        fxr = fun(xr)
        func_evals += 1
        if fxr < fv[1]
            xe = (1 + rho * chi) .* xbar .- rho * chi .* v[:, end]
            fxe = fun(xe)
            func_evals += 1
            if fxe < fxr
                v[:, end] = xe; fv[end] = fxe
            else
                v[:, end] = xr; fv[end] = fxr
            end
        else
            if fxr < fv[n]
                v[:, end] = xr; fv[end] = fxr
            else
                shrink = false
                if fxr < fv[end]
                    xc = (1 + psi * rho) .* xbar .- psi * rho .* v[:, end]
                    fxc = fun(xc)
                    func_evals += 1
                    if fxc <= fxr
                        v[:, end] = xc; fv[end] = fxc
                    else
                        shrink = true
                    end
                else
                    xcc = (1 - psi) .* xbar .+ psi .* v[:, end]
                    fxcc = fun(xcc)
                    func_evals += 1
                    if fxcc < fv[end]
                        v[:, end] = xcc; fv[end] = fxcc
                    else
                        shrink = true
                    end
                end
                if shrink
                    for j in 2:n+1
                        v[:, j] = v[:, 1] .+ sigma .* (v[:, j] .- v[:, 1])
                        fv[j] = fun(v[:, j])
                    end
                    func_evals += n
                end
            end
        end
        perm = sortperm(fv; alg=MergeSort)
        fv = fv[perm]
        v = v[:, perm]
        itercount += 1
    end
    x = v[:, 1]
    fval = fv[1]
    exitflag = (func_evals >= maxfun || itercount >= maxiter) ? 0 : 1
    output = Opts("iterations" => itercount, "funcCount" => func_evals,
                  "algorithm" => "Nelder-Mead simplex direct search")
    return (x0 isa Number ? x[1] : x), fval, exitflag, output
end

"""
    fminunc(f, x0; MaxIterations=400, MaxFunctionEvaluations=..., OptimalityTolerance=1e-6,
            StepTolerance=1e-6, hessian=false) -> (x, fval, exitflag, output, grad, H)

Quasi-Newton (BFGS) unconstrained minimiser standing in for MATLAB `fminunc` with
`'Algorithm','quasi-newton'`. Gradients are forward finite differences (MATLAB's default). Exit flags
follow MATLAB: 1 gradient small, 2 step small, 3 change in f small, 0 iteration or
evaluation limit, -3 non-finite objective at the solution. When `hessian=true`, `H`
is a central finite-difference Hessian at the solution (otherwise a NaN matrix).
Non-finite objective values are treated as +Inf so the line search backtracks.
"""
function fminunc(f, x0::AbstractVector; MaxIterations=400, MaxFunctionEvaluations=100 * length(x0),
                 OptimalityTolerance=1e-6, StepTolerance=1e-6, hessian::Bool=false)
    n = length(x0)
    safe(x) = (v = Float64(f(x)); isfinite(v) ? v : Inf)
    od = OnceDifferentiable(safe, Float64.(collect(x0)); autodiff=AutoFiniteDiff())
    # MATLAB scales the first quasi-Newton step to -g/norm(g,Inf); without this the
    # first trial step can jump into a different likelihood mode (ERA5 monthly).
    method = BFGS(linesearch=LineSearches.BackTracking(order=3), initial_stepnorm=1.0)
    o = Optim.Options(g_tol=OptimalityTolerance, x_abstol=StepTolerance, f_reltol=0.0, f_abstol=0.0,
                      iterations=Int(MaxIterations), f_calls_limit=Int(MaxFunctionEvaluations),
                      allow_f_increases=false, show_trace=false)
    res = Optim.optimize(od, Float64.(collect(x0)), method, o)
    x = Optim.minimizer(res)
    fval = Optim.minimum(res)
    exitflag = if !isfinite(fval)
        -3
    elseif Optim.g_converged(res)
        1
    elseif Optim.x_converged(res)
        2
    elseif Optim.f_converged(res)
        3
    else
        0
    end
    g = try
        FiniteDiff.finite_difference_gradient(safe, x)
    catch
        fill(NaN, n)
    end
    H = hessian ? finite_difference_hessian(safe, x) : fill(NaN, n, n)
    output = Opts("iterations" => Optim.iterations(res), "funcCount" => Optim.f_calls(res),
                  "algorithm" => "quasi-newton (Optim.BFGS)", "firstorderopt" => maximum(abs, g; init=0.0))
    return x, fval, exitflag, output, g, H
end

"Central finite-difference Hessian with MATLAB-like step `eps^(1/4)*max(|x|,1)`."
function finite_difference_hessian(f, x::AbstractVector)
    n = length(x)
    h = eps()^(1 / 4) .* max.(abs.(x), 1.0)
    H = zeros(n, n)
    fx = f(x)
    for i in 1:n, j in i:n
        ei = zeros(n); ei[i] = h[i]
        ej = zeros(n); ej[j] = h[j]
        if i == j
            H[i, i] = (f(x .+ ei) - 2 * fx + f(x .- ei)) / h[i]^2
        else
            H[i, j] = (f(x .+ ei .+ ej) - f(x .+ ei .- ej) - f(x .- ei .+ ej) + f(x .- ei .- ej)) / (4h[i] * h[j])
            H[j, i] = H[i, j]
        end
    end
    return H
end

# ---------------------------------------------------------------------------
# Files, tables, hashes, checkpoints
# ---------------------------------------------------------------------------

"""
    readtable(path) -> DataFrame

CSV reader matching MATLAB `readtable` for the package's files: numeric columns are
`Float64` with empty/`NaN`/missing cells as `NaN`; text columns are `String`.
"""
function readtable(path::AbstractString)
    df = CSV.read(path, DataFrame; missingstring=["", "NaN", "NA"], stringtype=String)
    for name in names(df)
        col = df[!, name]
        T = nonmissingtype(eltype(col))
        if T <: Real || T === Union{}
            df[!, name] = Float64[ismissing(v) ? NaN : Float64(v) for v in col]
        elseif T <: AbstractString
            df[!, name] = String[ismissing(v) ? "" : String(v) for v in col]
        end
    end
    return df
end

"""
    writetable(df, path)

Write a CSV like MATLAB `writetable`: NaN written as empty field, doubles with 15
significant digits, integers-valued doubles without a decimal point.
"""
function writetable(df::AbstractDataFrame, path::AbstractString)
    mkpath_if(dirname(path))
    fmt(x::AbstractFloat) = isnan(x) ? "" : (isinteger(x) && abs(x) < 1e15 ? string(Int64(x)) : _g15(x))
    fmt(x::Integer) = string(x)
    fmt(x::Bool) = x ? "1" : "0"
    fmt(x::Missing) = ""
    fmt(x::Nothing) = ""
    fmt(x::AbstractString) = (occursin(',', x) || occursin('"', x)) ? "\"" * replace(x, "\"" => "\"\"") * "\"" : x
    fmt(x) = string(x)
    open(path, "w") do io
        println(io, join(names(df), ","))
        for row in eachrow(df)
            println(io, join((fmt(row[c]) for c in names(df)), ","))
        end
    end
    return path
end
_g15(x) = (s = @sprintf("%.15g", x); s)

mkpath_if(dir::AbstractString) = (isempty(dir) || isdir(dir) || mkpath(dir); dir)

"Stack DataFrames, allowing the first to be empty (MATLAB `[T; row]` growth)."
vcat_tables(a::DataFrame, b::DataFrame) = (ncol(a) == 0 ? copy(b) : vcat(a, b; cols=:union))

"Lower-case hex SHA-256 digest of a file's raw bytes."
file_sha256(path::AbstractString) = bytes2hex(open(sha256, path))

"Atomically serialise `value` to `file` (temp file + rename), creating folders."
function save_checkpoint(file::AbstractString, value)
    mkpath_if(dirname(file))
    tmp = tempname(dirname(file); cleanup=false) * ".jls"
    serialize(tmp, value)
    mv(tmp, file; force=true)
    return file
end

load_checkpoint(file::AbstractString) = deserialize(file)

# ---------------------------------------------------------------------------
# Random numbers and parallelism
# ---------------------------------------------------------------------------

"""
    draw_rng(seed) -> Xoshiro

Reproducible stream for one seed; the Julia counterpart of `rng(seed,'twister')` and
`RandStream('mt19937ar','Seed',seed)`. Same seeds as the MATLAB code, different
(but statistically equivalent) draws.
"""
draw_rng(seed::Integer) = Random.Xoshiro(UInt64(seed))
draw_rng(seed::Real) = draw_rng(Int(round(seed)))

"""
    parallel_map(f, items; nworkers=1)

`parfor` replacement. Runs `f(item)` for every item, on up to `nworkers` threads
(bounded by `Threads.nthreads()`), and returns results in item order. Each call must
derive its randomness from its own seed so results do not depend on scheduling.
"""
function parallel_map(f, items; nworkers::Integer=1)
    items = collect(items)
    n = length(items)
    n == 0 && return Any[]
    first_result = f(items[1])
    out = Vector{Any}(undef, n)
    out[1] = first_result
    nw = min(max(nworkers, 1), Threads.nthreads(), n - 1)
    if nw <= 1 || n == 1
        for i in 2:n
            out[i] = f(items[i])
        end
    else
        next = Threads.Atomic{Int}(2)
        tasks = map(1:nw) do _
            Threads.@spawn begin
                while true
                    i = Threads.atomic_add!(next, 1)
                    i > n && break
                    out[i] = f(items[i])
                end
            end
        end
        foreach(wait, tasks)
    end
    return out
end

"`fprintf`-style progress logging to stdout."
log_printf(fmt::AbstractString, args...) = (print(Printf.format(Printf.Format(fmt), args...)); flush(stdout))

end # module Compat
