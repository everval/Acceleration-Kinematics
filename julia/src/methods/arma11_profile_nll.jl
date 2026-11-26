"""
    Arma11ProfileNll

Port of `engines/methods/arma11_profile_nll.m`: exact stationary Gaussian
ARMA(1,1) likelihood with the innovation variance concentrated out.
"""
module Arma11ProfileNll
export arma11_profile_nll

"""
    arma11_profile_nll(u, phi, theta) -> (nll, sigma2, innov, F)

u_t = phi*u_(t-1) + e_t + theta*e_(t-1), Var(e_t) = sigma2. Returns `nll = Inf`,
`sigma2 = NaN` and NaN-filled `innov`/`F` (up to the failing step) on invalid input.
"""
function arma11_profile_nll(u::AbstractVector{<:Real}, phi::Real, theta::Real)
    n = length(u)
    nll = Inf
    sigma2 = NaN
    innov = fill(NaN, n)
    F = fill(NaN, n)
    phi = Float64(phi); theta = Float64(theta)
    if abs(phi) >= 1 || abs(theta) >= 1 || any(!isfinite, u)
        return nll, sigma2, innov, F
    end
    # State a = [a1; a2], P = [p11 p12; p21 p22], A = [phi theta; 0 0], Q = ones(2).
    p11 = (1 + theta^2 + 2 * phi * theta) / (1 - phi^2); p12 = 1.0; p21 = 1.0; p22 = 1.0
    a1 = 0.0; a2 = 0.0
    @inbounds for k in 1:n
        f = p11
        if !(f > 0 && isfinite(f))
            return nll, sigma2, innov, F
        end
        v = u[k] - a1
        innov[k] = v
        F[k] = f
        K1 = p11 / f; K2 = p21 / f
        # a = A*(a + K*v)
        b1 = a1 + K1 * v; b2 = a2 + K2 * v
        a1 = phi * b1 + theta * b2
        a2 = 0.0 * b1 + 0.0 * b2
        # M = P - K*P(1,:)
        m11 = p11 - K1 * p11; m12 = p12 - K1 * p12
        m21 = p21 - K2 * p11; m22 = p22 - K2 * p12
        # AM = A*M ; P = AM*A' + Q ; P = (P+P')/2
        am11 = phi * m11 + theta * m21; am12 = phi * m12 + theta * m22
        am21 = 0.0 * m11 + 0.0 * m21;   am22 = 0.0 * m12 + 0.0 * m22
        q11 = am11 * phi + am12 * theta + 1
        q12 = am11 * 0.0 + am12 * 0.0 + 1
        q21 = am21 * phi + am22 * theta + 1
        q22 = am21 * 0.0 + am22 * 0.0 + 1
        p11 = q11; p22 = q22
        p12 = (q12 + q21) / 2; p21 = (q21 + q12) / 2
    end
    s = 0.0
    @inbounds for k in 1:n
        s += innov[k]^2 / F[k]
    end
    sigma2 = s / n
    if sigma2 > 0
        nll = 0.5 * (n * (log(2pi) + 1 + log(sigma2)) + sum(log, F))
    end
    return nll, sigma2, innov, F
end

end # module
