"""
Port of `engines/methods/simulate_temperature_record.m`: the five calibrated
temperature paths used in Tables S4–S6.
"""
module SimulateTemperatureRecord

using ..Compat
using ..SimulateIntegratedPath: simulate_integrated_path

export simulate_temperature_record

"""
    simulate_temperature_record(C, d, rep) -> Opts("alpha","noise","y","truth")

Designs 1, 2, 4 integrate an acceleration path; 6 (quadratic) and 7 (changepoint)
reuse exactly the observation-noise stream of design 1 with a parametric trend.
"""
function simulate_temperature_record(C::AbstractDict, d::Integer, rep::Integer)
    1 <= d <= length(C["scenarios"]) || error("Unknown DGP index.")
    d in C["selected"] || error("Design is outside the calibration.")
    d in (1, 2, 4) && return simulate_integrated_path(C, d, rep)
    S = simulate_integrated_path(C, 1, rep)
    t = C["sample"]["t"]
    n = length(t)
    alpha = zeros(3, n)
    if d == 6
        P = C["parametric"]["quadratic"]
        u = t .- P["tRef"]
        b = P["coeff"]
        alpha[1, :] = b[1] .+ b[2] .* u .+ b[3] .* u .^ 2
        alpha[2, :] = b[2] .+ 2 * b[3] .* u
        alpha[3, :] .= 2 * b[3]
    elseif d == 7
        P = C["parametric"]["changepoint"]
        u = t .- P["tRef"]
        b = P["coeff"]
        bd = P["breakDate"]
        alpha[1, :] = b[1] .+ b[2] .* u .+ b[3] .* max.(0, t .- bd)
        # Match the production estimator's left derivative at the knot.
        alpha[2, :] = b[2] .+ b[3] .* Float64.(t .> bd)
        # Classical instantaneous acceleration is undefined at the velocity jump.
        alpha[3, abs.(t .- bd) .< 1e-9] .= NaN
        abs(t[end] - bd) > 1e-9 || error("Endpoint cannot coincide with the break.")
    else
        error("Unknown DGP index.")
    end
    S["alpha"] = alpha
    S["y"] = alpha[1, :] .+ P["covariateContribution"] .+ S["noise"]
    i0 = C["index0"]
    S["truth"] = [alpha[1, end], 10 * alpha[2, end], 100 * alpha[3, end],
                  100 * (alpha[2, end] - alpha[2, i0]) / (C["endTime"] - C["actualT0"])]
    return S
end

end # module SimulateTemperatureRecord
