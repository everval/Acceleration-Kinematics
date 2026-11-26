"""
    BootstrapPathIntervals

Port of `matlab/engines/methods/bootstrap_path_intervals.m`.
"""
module BootstrapPathIntervals

using ..Compat
using ..KinematicPathValues: kinematic_path_values

export bootstrap_path_intervals

"""
    bootstrap_path_intervals(pointAlpha, errors, ciAlpha) -> Opts

Pointwise basic-bootstrap bands, including the joint velocity difference.
`errors` is time x four estimands x replications (T x 4 x B). Never difference
marginal CIs. Returns the MATLAB struct fields `low`, `high` (T x 4), `ciLevel`,
`requestedDraws`, `validDraws`, `inferenceMode`, `velocityErrors` (T x B) and
`validPathDraws` (Vector{Bool} of length B).
"""
function bootstrap_path_intervals(pointAlpha::AbstractMatrix{<:Real}, errors::AbstractArray{<:Real,3}, ciAlpha::Real)
    point = kinematic_path_values(pointAlpha)
    T = size(point, 1)
    @assert size(errors, 1) == T && size(errors, 2) == 4
    B = size(errors, 3)
    valid = Bool[all(isfinite, @view errors[:, 1:3, b]) for b in 1:B]
    if T > 120
        valid = valid .& Bool[all(isfinite, @view errors[121:end, 4, b]) for b in 1:B]
    end
    bands = Opts("low" => fill(NaN, size(point)), "high" => fill(NaN, size(point)),
                 "ciLevel" => 1 - ciAlpha, "requestedDraws" => B,
                 "validDraws" => sum(valid), "inferenceMode" => "bootstrapError")
    bands["velocityErrors"] = Matrix{Float64}(reshape(errors[:, 2, :], T, B))
    bands["validPathDraws"] = valid
    any(valid) || return bands
    e = errors[:, :, valid]
    for k in 1:4
        first = 1 + 120 * (k == 4)
        first > T && continue
        q = prctile(e[first:end, k:k, :], 100 .* [ciAlpha / 2, 1 - ciAlpha / 2]; dims=3)
        bands["low"][first:end, k] = point[first:end, k] .- vec(q[:, :, 2])
        bands["high"][first:end, k] = point[first:end, k] .- vec(q[:, :, 1])
    end
    return bands
end

end # module BootstrapPathIntervals
