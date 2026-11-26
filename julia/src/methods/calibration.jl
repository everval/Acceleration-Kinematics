"""
    Calibration

Load the frozen simulation calibration (`data/Simulation/Calibration.mat`) and the
empirical model configuration (`data/Configuration.mat`) into `Opts`, normalising the
MAT.jl shapes the simulation code relies on (N x 1 matrices -> vectors, integer
counts -> `Int`, cell arrays -> `Vector{String}`, MATLAB table -> `DataFrame`).
"""
module Calibration

using ..Compat
using MAT, DataFrames

export load_calibration, load_configuration, matlab_table_to_dataframe

"Convert a MAT.jl `MatlabTable` (MATLAB `table`) to a `DataFrame` with Float64 columns."
function matlab_table_to_dataframe(tbl)
    df = DataFrame()
    for (name, col) in zip(tbl.names, tbl.columns)
        df[!, String(name)] = col isa AbstractArray{<:Real} ? Float64.(vec(col)) : vec(col)
    end
    return df
end

_vec(x) = x isa AbstractArray ? Float64.(vec(x)) : [Float64(x)]
_int(x) = Int(round(scalar(x)))

"""
    load_calibration(path) -> Opts

Calibration struct `C` with the fields used by the simulation engines normalised.
"""
function load_calibration(path::AbstractString)
    C = Opts(matread(path)["C"])
    C["raw"] = matlab_table_to_dataframe(C["raw"])
    s = C["sample"]
    for k in ("t", "month", "era", "y")
        s[k] = _vec(s[k])
    end
    s["T"] = _int(s["T"])
    s["W"] = Matrix{Float64}(s["W"])
    s["month"] = Int.(round.(s["month"]))
    s["era"] = Int.(round.(s["era"]))
    p = C["est"]["paramsHat"]
    for k in ("gamma", "delta", "beta", "ar", "maCoeffs")
        haskey(p, k) && (p[k] = _vec(p[k]))
    end
    setup = C["est"]["setup"]
    setup["useMonthlyVariance"] = Bool(scalar(setup["useMonthlyVariance"]))
    setup["minVariance"] = Float64(scalar(setup["minVariance"]))
    for m in ("quadratic", "changepoint")
        P = C["parametric"][m]
        P["coeff"] = _vec(P["coeff"])
        P["covariateContribution"] = _vec(P["covariateContribution"])
        haskey(P, "beta") && (P["beta"] = _vec(P["beta"]))
    end
    cfg = C["cfg"]
    for k in ("seed", "burninMonths", "nRep")
        cfg[k] = _int(cfg[k])
    end
    C["aNASA"] = _vec(C["aNASA"])
    C["index0"] = _int(C["index0"])
    C["selected"] = Int.(round.(vec(C["selected"])))
    C["sampleIndex"] = Int.(round.(vec(C["sampleIndex"])))
    C["schemaVersion"] = _int(C["schemaVersion"])
    for k in ("scenarios", "methods", "estimands")
        haskey(C, k) && (C[k] = cellstr(C[k]))
    end
    return C
end

"`load_configuration(path)` returns the empirical configuration struct `C`."
function load_configuration(path::AbstractString)
    C = Opts(matread(path)["C"])
    C["names"] = cellstr(C["names"])
    return C
end

end # module Calibration
