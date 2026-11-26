"""
Port of `engines/methods/simulate_integrated_path.m`: integrate the zero, ramp or
smoothed-NASA acceleration path and add calibrated ARMA(1,1) observation noise.
"""
module SimulateIntegratedPath

using ..Compat
using Random

export simulate_integrated_path

"""
    simulate_integrated_path(C, d, rep) -> Opts("alpha","noise","y","truth")

`C` is the normalised calibration (`Calibration.load_calibration`). `d` in {1,2,4}.
The latent path is deterministic; the noise uses the stream
`draw_rng(cfg.seed + 1_000_000 + rep)` (MATLAB: `rng(cfg.seed+1000000+rep,'twister')`).
"""
function simulate_integrated_path(C::AbstractDict, d::Integer, rep::Integer)
    d in (1, 2, 4) || error("Unknown integrated-path design.")
    cfg = C["cfg"]
    1 <= rep <= cfg["nRep"] || error("rep must be in 1:$(cfg["nRep"])")
    s = C["sample"]
    p = C["est"]["paramsHat"]
    n = s["T"]
    dt = 1 / 12
    t = s["t"]
    u = t .- t[1]
    L = u[end]
    alpha = zeros(3, n)
    a = d == 1 ? zeros(n) : d == 2 ? cfg["rampEnd"] .* u ./ L : copy(C["aNASA"])
    alpha[:, 1] = [C["x0"], C["v0"], a[1]]
    alpha[3, :] = a
    # Piecewise-linear interpolation of a gives exact cubic x and quadratic v.
    for k in 2:n
        da = a[k] - a[k-1]
        alpha[2, k] = alpha[2, k-1] + dt * (a[k-1] + da / 2)
        alpha[1, k] = alpha[1, k-1] + dt * alpha[2, k-1] + dt^2 * (a[k-1] / 2 + da / 6)
    end
    noise = simulate_observation_noise(C, cfg["seed"] + 1_000_000 + rep)
    y = alpha[1, :] .+ s["W"] * p["beta"] .+ noise
    i0 = C["index0"]
    truth = [alpha[1, end], 10 * alpha[2, end], 100 * alpha[3, end],
             100 * (alpha[2, end] - alpha[2, i0]) / (t[end] - C["actualT0"])]
    return Opts("alpha" => alpha, "noise" => noise, "y" => y, "truth" => truth)
end

"""
    simulate_observation_noise(C, seed) -> Vector

Common observation-noise draws across DGPs, independent of latent shocks: ARMA(1,1)
burned in over `cfg.burninMonths` with the first era and the recurring monthly
variance pattern. Shared with the parametric reference study (different seed).
"""
function simulate_observation_noise(C::AbstractDict, seed::Integer)
    s = C["sample"]
    p = C["est"]["paramsHat"]
    setup = C["est"]["setup"]
    n = s["T"]
    month, era = s["month"], s["era"]
    gamma, delta = p["gamma"], p["delta"]
    sig2u, ar, ma = Float64(p["sig2u"]), p["ar"][1], p["maCoeffs"][1]
    useMonthly, minVar = setup["useMonthlyVariance"], setup["minVariance"]
    rng = draw_rng(seed)
    e = 0.0
    lastU = 0.0
    noise = zeros(n)
    for k in (1-C["cfg"]["burninMonths"]):n
        if k < 1
            mo = mod(month[1] + k - 2, 12) + 1
            er = era[1]
        else
            mo = month[k]
            er = era[k]
        end
        scale = 1.0
        useMonthly && (scale *= exp(gamma[mo]))
        length(delta) >= er && (scale *= exp(delta[er]))
        innovation = sqrt(max(sig2u * scale, minVar)) * randn(rng)
        e = ar * e + innovation + ma * lastU
        lastU = innovation
        k >= 1 && (noise[k] = e)
    end
    return noise
end

end # module SimulateIntegratedPath
