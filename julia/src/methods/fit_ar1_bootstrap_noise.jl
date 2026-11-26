"""
    FitAr1BootstrapNoise

Port of `engines/methods/fit_ar1_bootstrap_noise.m`: exact stationary zero-mean
Gaussian AR(1) MLE using the ARMA(1,1) likelihood engine with theta = 0.
"""
module FitAr1BootstrapNoise
using ..Compat
using ..Arma11ProfileNll: arma11_profile_nll
export fit_ar1_bootstrap_noise

function fit_ar1_bootstrap_noise(u::AbstractVector{<:Real})
    u = Float64.(vec(u))
    @assert all(isfinite, u) && length(u) > 10
    z, nll, flag, _ = fminsearch(z -> first(arma11_profile_nll(u, tanh(z[1]), 0.0)), 0.0;
                                 TolX=1e-10, TolFun=1e-10, MaxIter=1000, MaxFunEvals=2000)
    phi = tanh(z)
    (flag > 0 && abs(phi) < 0.9999) || error("AR(1) noise fit failed or reached stationarity boundary.")
    _, s2, innov, F = arma11_profile_nll(u, phi, 0.0)
    return Opts("phi" => phi, "theta" => 0.0, "innovationVariance" => s2,
                "negativeLogLikelihood" => nll, "optimizerExitFlag" => Float64(flag),
                "innovations" => innov, "unitInnovationVariances" => F,
                "initialization" => "exact stationary", "varianceModel" => "constant innovation variance",
                "mean" => 0.0, "nearMABoundary" => false)
end

end # module
