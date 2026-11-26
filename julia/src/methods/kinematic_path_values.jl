"""
    KinematicPathValues

Port of `matlab/engines/methods/kinematic_path_values.m`.
"""
module KinematicPathValues

export kinematic_path_values

"""
    kinematic_path_values(alpha) -> Matrix{Float64} (T x 4)

Monthly state path -> x, v, a, rolling ten-year average acceleration.
Columns use degrees C, degrees C/decade, and degrees C/decade squared.
`alpha` is the m x T state path (rows 1:3 are x, v, a per year units).
"""
function kinematic_path_values(alpha::AbstractMatrix{<:Real})
    T = size(alpha, 2)
    values = Matrix{Float64}(undef, T, 4)
    @inbounds for t in 1:T
        values[t, 1] = alpha[1, t]
        values[t, 2] = 10 * alpha[2, t]
        values[t, 3] = 100 * alpha[3, t]
        values[t, 4] = NaN
    end
    if T > 120
        # The same joint path supplies both endpoints; elapsed time is one decade.
        @inbounds for t in 121:T
            values[t, 4] = values[t, 2] - values[t-120, 2]
        end
    end
    return values
end

end # module KinematicPathValues
