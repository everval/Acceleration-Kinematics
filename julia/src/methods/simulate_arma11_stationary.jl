"""
    SimulateArma11Stationary

Port of `engines/methods/simulate_arma11_stationary.m`: exact stationary starts and
an independent reproducible stream per replication.
"""
module SimulateArma11Stationary
using ..Compat
using LinearAlgebra
using Random: randn!
export simulate_arma11_stationary

"""
    simulate_arma11_stationary(noise, n, seeds) -> U (n x numel(seeds))

`RandStream('mt19937ar','Seed',seeds(b))` becomes `draw_rng(seeds[b])` (same seed,
statistically equivalent draws).
"""
function simulate_arma11_stationary(noise::AbstractDict, n::Integer, seeds)
    phi = Float64(noise["phi"]); theta = Float64(noise["theta"]); s2 = Float64(noise["innovationVariance"])
    seeds = vec(collect(seeds))
    P = s2 .* [(1 + theta^2 + 2 * phi * theta)/(1 - phi^2) 1.0; 1.0 1.0]
    L = cholesky(Symmetric(P, :L)).L
    l11, l21, l22 = L[1, 1], L[2, 1], L[2, 2]
    sd = sqrt(s2)
    U = zeros(n, length(seeds))
    z = zeros(n + 2)
    for b in eachindex(seeds)
        rng = draw_rng(seeds[b])
        randn!(rng, z)
        last = l11 * z[1]
        lastE = l21 * z[1] + l22 * z[2]
        @inbounds for k in 1:n
            e = sd * z[k+2]
            last = phi * last + theta * lastE + e
            U[k, b] = last
            lastE = e
        end
    end
    return U
end

end # module
