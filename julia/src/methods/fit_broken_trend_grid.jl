"""
    FitBrokenTrendGrid

Port of `engines/methods/fit_broken_trend_grid.m`: full least-squares breakpoint
search, using Frisch-Waugh-Lovell to reuse one fixed design. Columns of `Y` are
separate samples; all trend and covariate coefficients are refit.
"""
module FitBrokenTrendGrid
using ..Compat
using LinearAlgebra
export fit_broken_trend_grid

function fit_broken_trend_grid(t::AbstractVector{<:Real}, Z::AbstractMatrix{<:Real},
                               Y::AbstractVecOrMat{<:Real}, candidateDates)
    t = Float64.(vec(t))
    Ym = Y isa AbstractVector ? reshape(Float64.(Y), :, 1) : Float64.(Y)
    cand = Float64.(vec(collect(candidateDates)))
    tRef = sum(t) / length(t)
    s = t .- tRef
    n = length(t)
    @assert size(Ym, 1) == n && size(Z, 1) == n
    X0 = hcat(ones(n), s, Float64.(Z))
    F = qr(X0)
    Q = Matrix(F.Q)
    R = Matrix(F.R)
    # MATLAB rcond (1-norm reciprocal condition estimate); exact 1-norm value used here.
    rc = 1 / cond(UpperTriangular(R), 1)
    rc > 1e-12 || error("Rank-deficient base design.")
    H = max.(t .- cand', 0.0)
    Hr = H - Q * (Q' * H)
    d = vec(sum(Hr .^ 2; dims=1))
    @assert all(d .> 1e-12)
    Yr = Ym - Q * (Q' * Ym)
    cross = Hr' * Yr
    score = cross .^ 2 ./ d
    nY = size(Ym, 2)
    index = Vector{Int}(undef, nY)
    jump = Vector{Float64}(undef, nY)
    sse = Vector{Float64}(undef, nY)
    ssY = vec(sum(Yr .^ 2; dims=1))
    for c in 1:nY
        j = argmax(view(score, :, c))   # first maximum, as MATLAB max
        index[c] = j
        jump[c] = cross[j, c] / d[j]
        sse[c] = ssY[c] - score[j, c]
    end
    base = UpperTriangular(R) \ (Q' * (Ym - H[:, index] .* jump'))
    coeff = vcat(base[1:2, :], jump', base[3:end, :])
    return Opts("coeff" => coeff, "breakDate" => cand[index], "breakIndex" => index,
                "tRef" => tRef, "sse" => sse)
end

end # module
