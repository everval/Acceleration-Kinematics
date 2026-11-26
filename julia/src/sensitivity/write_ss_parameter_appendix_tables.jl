"""
    WriteSsParameterAppendixTables

Port of `matlab/engines/sensitivity/write_ss_parameter_appendix_tables.m`:
appendix parameter tables for the individual monthly state-space point fits.

Outputs (in `opts.outputDir`):
  SS_ParameterAppendix_Dynamics.csv
  SS_ParameterAppendix_BetaBasis.csv
  SS_ParameterAppendix_ImpliedLagWeights.csv
  SS_ParameterAppendix_MonthlyVarianceScales.csv
  SS_ParameterAppendix_Tables.tex
"""
module WriteSsParameterAppendixTables

using ..Compat
using DataFrames, Printf
using MAT: matread

export write_ss_parameter_appendix_tables

"""
    write_ss_parameter_appendix_tables(input, userOpts=Opts()) -> Opts

`input`: path to a `.jls` checkpoint holding `Opts("detail"=>detail, "opts"=>opts)`,
a `.mat` file with variables `detail`/`opts` (MAT.jl), or that `Opts` in memory.

Fields consumed for each dataset `ds` in `detail`:
`pointEstimate.paramsHat.{q,rho,ma,sig2u,beta,gamma}`, `pointEstimate.setup.dt`,
`pointEstimate.logLik`, `pointEstimate.thetaHat` (length only),
`pointEstimate.filter.vStd` (count of finite values) and `sample.WNames`; from
`opts`: `covariates.{names,maxLags,almonDegrees}` and (for the dataset order) `datasets`.

MATLAB takes the dataset order from `fieldnames(detail)` (insertion order, which
`write_parameter_tables.m` makes equal to `opts.datasets`). A Julia `Dict` has no
order, so the order is `opts["datasets"]` restricted to the keys of `detail`, followed
by any remaining keys in the canonical order NASA, NOAA, HadCRU, Berk, ERA5, Mean
and then alphabetically.
"""
function write_ss_parameter_appendix_tables(input, userOpts=Opts())
    opts = default_options_local()
    opts = merge_opts(opts, userOpts)

    S = load_input_local(input)
    detail = S["detail"]
    modelOpts = S["opts"]
    datasets = dataset_order_local(detail, modelOpts)
    mkpath_if(opts["outputDir"])

    dynTable = make_dynamics_table_local(detail, datasets)
    betaTable = make_beta_basis_table_local(detail, datasets)
    lagTable = make_lag_weight_table_local(detail, datasets, modelOpts)
    monthTable = make_monthly_variance_table_local(detail, datasets)

    files = Opts()
    files["dynamicsCsv"] = joinpath(opts["outputDir"], "SS_ParameterAppendix_Dynamics.csv")
    files["betaCsv"] = joinpath(opts["outputDir"], "SS_ParameterAppendix_BetaBasis.csv")
    files["lagCsv"] = joinpath(opts["outputDir"], "SS_ParameterAppendix_ImpliedLagWeights.csv")
    files["monthCsv"] = joinpath(opts["outputDir"], "SS_ParameterAppendix_MonthlyVarianceScales.csv")
    files["tex"] = joinpath(opts["outputDir"], "SS_ParameterAppendix_Tables.tex")

    writetable(dynTable, files["dynamicsCsv"])
    writetable(betaTable, files["betaCsv"])
    writetable(lagTable, files["lagCsv"])
    writetable(monthTable, files["monthCsv"])
    write_latex_local(files["tex"], dynTable, betaTable, lagTable, monthTable, opts)

    out = Opts()
    out["files"] = files
    out["dynamicsTable"] = dynTable
    out["betaTable"] = betaTable
    out["lagWeightTable"] = lagTable
    out["monthlyVarianceTable"] = monthTable
    log_printf("Saved SS parameter appendix tables to:\n  %s\n", opts["outputDir"])
    return out
end

function default_options_local()
    return Opts("outputDir" => joinpath(pwd(), "results_ss_parameter_appendix"),
                "captionPrefix" => "", "decimals" => 4, "smallDecimals" => 3,
                "includeLagWeightTable" => true)
end

function load_input_local(input)
    input isa AbstractDict && return input
    file = String(input)
    isfile(file) || error("Input MAT file not found: $file")
    return endswith(lowercase(file), ".mat") ? matread(file) : load_checkpoint(file)
end

function dataset_order_local(detail, modelOpts)
    keysD = String.(collect(keys(detail)))
    order = String[]
    if modelOpts isa AbstractDict && haskey(modelOpts, "datasets")
        for nm in cellstr(modelOpts["datasets"])
            (nm in keysD && !(nm in order)) && push!(order, nm)
        end
    end
    for nm in ["NASA", "NOAA", "HadCRU", "Berk", "ERA5", "Mean"]
        (nm in keysD && !(nm in order)) && push!(order, nm)
    end
    append!(order, sort(setdiff(keysD, order)))
    return order
end

# ---------------------------------------------------------------------------
function make_dynamics_table_local(detail, datasets)
    T = DataFrame()
    for ds in datasets
        est = detail[ds]["pointEstimate"]
        p = est["paramsHat"]
        q = Float64(scalar(p["q"]))
        dt = Float64(scalar(est["setup"]["dt"]))
        sig2u = Float64(scalar(p["sig2u"]))
        accelMonthlySd = 100 * sqrt(max(q * dt, 0))
        residBaseSd = sqrt(max(sig2u, 0))
        logLik = Float64(scalar(est["logLik"]))
        nObs = count(isfinite, numvec(est["filter"]["vStd"]))
        nParam = length(numvec(est["thetaHat"]))
        bic = -2 * logLik + nParam * log(max(nObs, 1))
        row = DataFrame("Dataset" => ds, "q" => q, "sqrt_q" => sqrt(max(q, 0)),
            "MonthlyAccelerationShockSD_decade2" => accelMonthlySd,
            "ARMA_AR1" => Float64(scalar(p["rho"])), "ARMA_MA1" => Float64(scalar(p["ma"])),
            "BaseResidualVariance" => sig2u, "BaseResidualSD" => residBaseSd,
            "LogLik" => logLik, "NumParameters" => nParam, "NObs" => nObs, "BIC" => bic)
        T = vcat_tables(T, row)
    end
    return T
end

function make_beta_basis_table_local(detail, datasets)
    names = cellstr(detail[datasets[1]]["sample"]["WNames"])
    cols = Pair{String,Any}["Parameter" => names, "Label" => [pretty_beta_name_local(n) for n in names]]
    for ds in datasets
        beta = numvec(detail[ds]["pointEstimate"]["paramsHat"]["beta"])
        push!(cols, make_valid_name_local(ds) => [beta[k] for k in eachindex(names)])
    end
    return DataFrame(cols)
end

function make_lag_weight_table_local(detail, datasets, modelOpts)
    covNames = cellstr(modelOpts["covariates"]["names"])
    maxLags = numvec(modelOpts["covariates"]["maxLags"])
    degrees = numvec(modelOpts["covariates"]["almonDegrees"])

    covCol = String[]; lagCol = Float64[]; labelCol = String[]
    vals = [Float64[] for _ in datasets]
    for c in eachindex(covNames)
        L = maxLags[c]
        deg = Int(degrees[c])
        basisNames = ["$(covNames[c])_polydeg$(p)" for p in 0:deg]
        for ell in 0:Int(L)
            push!(covCol, covNames[c]); push!(lagCol, ell); push!(labelCol, "$(covNames[c]) lag $(ell)")
            powers = [(ell / max(L, 1))^p for p in 0:deg]
            for (i, ds) in enumerate(datasets)
                names = cellstr(detail[ds]["sample"]["WNames"])
                beta = numvec(detail[ds]["pointEstimate"]["paramsHat"]["beta"])
                b = fill(NaN, deg + 1)
                for p in 1:(deg+1)
                    idx = findfirst(==(basisNames[p]), names)
                    idx === nothing || (b[p] = beta[idx])
                end
                # sum(..., 'omitnan')
                s = 0.0
                for p in 1:(deg+1)
                    term = powers[p] * b[p]
                    isnan(term) || (s += term)
                end
                push!(vals[i], s)
            end
        end
    end
    cols = Pair{String,Any}["Covariate" => covCol, "LagMonths" => lagCol, "Label" => labelCol]
    for (i, ds) in enumerate(datasets)
        push!(cols, make_valid_name_local(ds) => vals[i])
    end
    return DataFrame(cols)
end

function make_monthly_variance_table_local(detail, datasets)
    monthNames = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    cols = Pair{String,Any}["Month" => collect(1:12), "MonthName" => monthNames]
    for ds in datasets
        p = detail[ds]["pointEstimate"]["paramsHat"]
        gamma = numvec(p["gamma"])
        sig2u = Float64(scalar(p["sig2u"]))
        scale = [exp(gamma[m]) for m in 1:12]
        safe = make_valid_name_local(ds)
        push!(cols, "$(safe)_VarianceScale" => scale)
        push!(cols, "$(safe)_ResidualVariance" => sig2u .* scale)
        push!(cols, "$(safe)_ResidualSD" => sqrt.(max.(sig2u .* scale, 0)))
    end
    return DataFrame(cols)
end

# ---------------------------------------------------------------------------
# LaTeX output (literal port, including tex_escape_local's MATLAB behaviour)
# ---------------------------------------------------------------------------
function write_latex_local(texFile, dynT, betaT, lagT, monthT, opts)
    open(texFile, "w") do fid
        print(fid, "% Auto-generated by write_ss_parameter_appendix_tables.m\n")
        print(fid, "% Requires booktabs; lag-weight table uses longtable.\n\n")
        write_dynamics_latex_local(fid, dynT)
        print(fid, "\n\n")
        write_beta_latex_local(fid, betaT, opts)
        print(fid, "\n\n")
        write_month_scale_latex_local(fid, monthT, opts)
        print(fid, "\n\n")
        write_month_variance_latex_local(fid, monthT)
        if opts["includeLagWeightTable"] == true
            print(fid, "\n\n")
            write_lag_latex_local(fid, lagT, opts)
        end
    end
end

function write_dynamics_latex_local(fid, T)
    print(fid, "\\begin{table}[t]\n")
    print(fid, "\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n")
    print(fid, "\\caption{\\textbf{State-space dynamic and variance parameter estimates.} ")
    print(fid, "The parameter \$q\$ scales the continuous-time integrated-Brownian process covariance for acceleration; ")
    print(fid, "\$100\\sqrt{q\\Delta t}\$ reports the monthly acceleration shock standard deviation in \$^\\circ\$C decade\$^{-2}\$. ")
    print(fid, "\$\\sigma_u^2\$ is the baseline residual innovation variance before monthly variance scaling.}\\label{tab:ss_param_dynamic}\n")
    print(fid, "\\begin{tabular}{lcccccc}\n\\toprule\n")
    print(fid, "Dataset & \$q\$ & \$100\\sqrt{q\\Delta t}\$ & AR(1) & MA(1) & \$\\sigma_u^2\$ & \$\\sigma_u\$ \\\\\n")
    print(fid, "\\midrule\n")
    for i in 1:nrow(T)
        @printf(fid, "%s & %s & %.4f & %.3f & %.3f & %s & %.4f \\\\\n",
            tex_escape_local(T.Dataset[i]), sci_local(T.q[i]),
            T.MonthlyAccelerationShockSD_decade2[i], T.ARMA_AR1[i], T.ARMA_MA1[i],
            sci_local(T.BaseResidualVariance[i]), T.BaseResidualSD[i])
    end
    print(fid, "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
end

function write_beta_latex_local(fid, T, opts)
    dsNames = names(T)[3:end]
    print(fid, "\\begin{table}[t]\n")
    print(fid, "\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n")
    print(fid, "\\caption{\\textbf{Covariate coefficient estimates.} Coefficients are for the Almon distributed-lag basis used in the state-space observation equation. Covariates are standardized before constructing lag bases.}\\label{tab:ss_param_beta}\n")
    print(fid, "\\begin{tabular}{l", repeat("c", length(dsNames)), "}\n\\toprule\n")
    print(fid, "Coefficient")
    for nm in dsNames
        print(fid, " & ", tex_escape_local(nm))
    end
    print(fid, " \\\\\n\\midrule\n")
    for i in 1:nrow(T)
        print(fid, tex_escape_local(T.Label[i]))
        for nm in dsNames
            print(fid, " & ", fmt_num_local(T[i, nm], Int(opts["decimals"])))
        end
        print(fid, " \\\\\n")
    end
    print(fid, "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
end

function write_month_scale_latex_local(fid, T, opts)
    ds = extract_dataset_prefixes_local(names(T)[3:end])
    print(fid, "\\begin{table}[t]\n")
    print(fid, "\\centering\n\\tiny\n\\setlength{\\tabcolsep}{3pt}\n")
    print(fid, "\\caption{\\textbf{Monthly residual variance scales.} Entries report \$\\exp(\\gamma_m)\$, the multiplicative variance scale for month \$m\$ relative to the baseline residual innovation variance.}\\label{tab:ss_param_monthly_variance}\n")
    print(fid, "\\begin{tabular}{l", repeat("c", length(ds)), "}\n\\toprule\n")
    print(fid, "Month")
    for d in ds
        print(fid, " & ", tex_escape_local(d))
    end
    print(fid, " \\\\\n\\midrule\n")
    for i in 1:nrow(T)
        print(fid, tex_escape_local(T.MonthName[i]))
        for d in ds
            col = make_valid_name_local(d * "_VarianceScale")
            print(fid, " & ", fmt_num_local(T[i, col], Int(opts["smallDecimals"])))
        end
        print(fid, " \\\\\n")
    end
    print(fid, "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
end

function write_month_variance_latex_local(fid, T)
    ds = extract_dataset_prefixes_local(names(T)[3:end])
    print(fid, "\\begin{table}[t]\n")
    print(fid, "\\centering\n\\tiny\n\\setlength{\\tabcolsep}{3pt}\n")
    print(fid, "\\caption{\\textbf{Monthly residual innovation variances.} Entries report \$\\sigma_u^2\\exp(\\gamma_m)\$ for each month.}\\label{tab:ss_param_monthly_residual_variance}\n")
    print(fid, "\\begin{tabular}{l", repeat("c", length(ds)), "}\n\\toprule\n")
    print(fid, "Month")
    for d in ds
        print(fid, " & ", tex_escape_local(d))
    end
    print(fid, " \\\\\n\\midrule\n")
    for i in 1:nrow(T)
        print(fid, tex_escape_local(T.MonthName[i]))
        for d in ds
            col = make_valid_name_local(d * "_ResidualVariance")
            print(fid, " & ", sci_or_fixed_local(T[i, col]))
        end
        print(fid, " \\\\\n")
    end
    print(fid, "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
end

function write_lag_latex_local(fid, T, opts)
    dsNames = names(T)[4:end]
    covariates = unique(T.Covariate)   # 'stable' order
    print(fid, "\\begin{longtable}{l", repeat("c", length(dsNames)), "}\n")
    print(fid, "\\caption{\\textbf{Implied distributed-lag covariate weights.} Entries are the implied coefficient at each monthly lag from the estimated Almon basis coefficients.}\\label{tab:ss_param_lag_weights}\\\\\n")
    print(fid, "\\toprule\nCovariate/lag")
    for nm in dsNames
        print(fid, " & ", tex_escape_local(nm))
    end
    print(fid, " \\\\\n\\midrule\n\\endfirsthead\n")
    print(fid, "\\toprule\nCovariate/lag")
    for nm in dsNames
        print(fid, " & ", tex_escape_local(nm))
    end
    print(fid, " \\\\\n\\midrule\n\\endhead\n")
    for (c, cov) in enumerate(covariates)
        C = T[T.Covariate .== cov, :]
        print(fid, "\\multicolumn{", 1 + length(dsNames), "}{l}{\\textbf{", tex_escape_local(cov), "}}\\\\\n")
        for i in 1:nrow(C)
            print(fid, matlab_d_local(C.LagMonths[i]))
            for nm in dsNames
                print(fid, " & ", fmt_num_local(C[i, nm], Int(opts["decimals"])))
            end
            print(fid, " \\\\\n")
        end
        c < length(covariates) && print(fid, "\\addlinespace[2pt]\n")
    end
    print(fid, "\\bottomrule\n\\end{longtable}\n")
end

"MATLAB `%d` of a double: integer form when integer-valued."
matlab_d_local(x) = (isfinite(x) && isinteger(x)) ? string(Int(x)) : @sprintf("%e", x)

function pretty_beta_name_local(name::AbstractString)
    parts = split(name, "_polydeg")
    return length(parts) == 2 ? "$(parts[1]) Almon degree $(parts[2])" : String(name)
end

function extract_dataset_prefixes_local(varNames)
    out = String[]
    suffix = "_VarianceScale"
    for nm in varNames
        endswith(nm, suffix) && push!(out, nm[1:end-length(suffix)])
    end
    return out
end

# MATLAB strrep(x,'_','\\_') does not interpret escapes: '_' becomes two
# backslashes plus '_' in the written file. Kept literally.
tex_escape_local(x) = replace(String(x), "_" => "\\\\_")

function fmt_num_local(x, nd::Integer)
    if !isfinite(x)
        return "--"
    elseif abs(x) > 0 && abs(x) < 10.0^(-nd)
        return sci_local(x)
    else
        return Printf.format(Printf.Format("%0.$(nd)f"), x)
    end
end

function sci_local(x)
    if !isfinite(x)
        return "--"
    elseif x == 0
        return "0"
    else
        expo = floor(Int, log10(abs(x)))
        mant = x / 10.0^expo
        return @sprintf("\$%.3f\\times 10^{%d}\$", mant, expo)
    end
end

sci_or_fixed_local(x) = !isfinite(x) ? "--" : (abs(x) < 0.001 ? sci_local(x) : @sprintf("%.4f", x))

"Minimal `matlab.lang.makeValidName`: invalid characters -> '_', prefix 'x' if needed."
function make_valid_name_local(s::AbstractString)
    t = replace(String(s), r"[^A-Za-z0-9_]" => "_")
    (isempty(t) || !isletter(t[1])) && (t = "x" * t)
    return t
end

end # module WriteSsParameterAppendixTables
