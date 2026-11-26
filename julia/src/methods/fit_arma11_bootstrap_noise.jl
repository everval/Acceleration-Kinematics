"""
    FitArma11BootstrapNoise

Port of `engines/methods/fit_arma11_bootstrap_noise.m`: zero-mean stationary and
invertible Gaussian ARMA(1,1) MLE on fitted residuals (multi-start Nelder-Mead).
"""
module FitArma11BootstrapNoise
using ..Compat
using ..Arma11ProfileNll: arma11_profile_nll
export fit_arma11_bootstrap_noise

function fit_arma11_bootstrap_noise(u::AbstractVector{<:Real})
    u = Float64.(vec(u))
    @assert all(isfinite, u) && length(u) > 10
    num = 0.0; den = 0.0
    for k in 1:length(u)-1
        num += u[k] * u[k+1]; den += u[k] * u[k]
    end
    rho = num / den
    rho = max(-0.95, min(0.95, rho))
    starts = [rho 0.0; 0.0 0.0; 0.8 -0.4; 0.3 0.3; -0.3 0.3]
    fits = fill(NaN, size(starts, 1), 5)
    for i in 1:size(starts, 1)
        obj = z -> first(arma11_profile_nll(u, tanh(z[1]), tanh(z[2])))
        z, f, flag, _ = fminsearch(obj, atanh.(starts[i, :]); TolX=1e-9, TolFun=1e-9,
                                   MaxIter=2000, MaxFunEvals=5000)
        fits[i, :] = [tanh(z[1]), tanh(z[2]), f, flag, i]
    end
    ok = [fits[i, 4] > 0 && all(isfinite, fits[i, :]) && maximum(abs, fits[i, 1:2]) < 1
          for i in 1:size(fits, 1)]
    any(ok) || error("ARMA likelihood optimization failed.")
    values = fits[:, 3]
    values[.!ok] .= Inf
    j = argmin(values)   # first minimum, as MATLAB min
    phi = fits[j, 1]; theta = fits[j, 2]
    nll, s2, innov, F = arma11_profile_nll(u, phi, theta)
    abs(phi) < 0.9999 || error("AR estimate too close to the stationarity boundary; inspect.")
    # A near-unit MA root is stationary and simulable; flag its weak identification.
    nearMABoundary = abs(theta) > 0.999
    return Opts("phi" => phi, "theta" => theta, "innovationVariance" => s2,
                "negativeLogLikelihood" => nll, "optimizerExitFlag" => fits[j, 4],
                "multiStartFits" => fits, "innovations" => innov, "unitInnovationVariances" => F,
                "initialization" => "exact stationary", "varianceModel" => "constant innovation variance",
                "mean" => 0.0, "nearMABoundary" => nearMABoundary)
end

end # module
