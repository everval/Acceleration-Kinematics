# Paper figures with CairoMakie (port of matlab/private/{paper_figure,
# plot_endpoints,plot_continuations}.m). Figure sizes follow the MATLAB pixel sizes.

const METHOD_COLORS = [RGBf(23/255, 104/255, 172/255), RGBf(213/255, 94/255, 0),
                       RGBf(179/255, 138/255, 0), RGBf(122/255, 31/255, 162/255)]
const METHOD_LABELS = ["Semiparametric", "Nonparametric", "Quadratic", "Changepoint"]
"MATLAB's default line colour order (Figure S1)."
const MATLAB_ORDER = [RGBf(0, 0.447, 0.741), RGBf(0.85, 0.325, 0.098), RGBf(0.929, 0.694, 0.125),
                      RGBf(0.494, 0.184, 0.556), RGBf(0.466, 0.674, 0.188)]
const GREY = RGBf(0.5, 0.5, 0.5)
const LW = 1.8          # MATLAB LineWidth 1.5 pt

degc() = rich("°C")
per_decade(p) = rich("°C decade", superscript(p))

"Axis with MATLAB-like styling: light grid, no top/right box."
function paper_axis(pos; gridalpha=0.16, kw...)
    defaults = (xgridcolor=RGBAf(0, 0, 0, gridalpha), ygridcolor=RGBAf(0, 0, 0, gridalpha),
                topspinevisible=false, rightspinevisible=false, titlefont=:bold,
                xticks=WilkinsonTicks(7; k_min=5), yticks=WilkinsonTicks(7; k_min=5))
    Axis(pos; merge(defaults, values(kw))...)
end

function new_figure(w, h)
    Figure(size=(w, h), fontsize=13, backgroundcolor=:white,
           fonts=(; regular="TeX Gyre Heros Makie", bold="TeX Gyre Heros Makie Bold"))
end

"""
    paper_figure(item, source, data) -> Makie.Figure

Draw a manuscript figure from a results folder laid out like `outputs/saved`
(`source`) and the frozen inputs (`data`). No model is fitted here.
"""
function paper_figure(item::AbstractString, source::AbstractString, data::AbstractString)
    e = joinpath(source, "empirical")
    if item == "figure1" || item in ("FigureS$k" for k in 3:8)
        return plot_paths(item, e)
    elseif item == "figure2"
        return plot_endpoints(readtable(joinpath(e, "Empirical_Results.csv")))
    elseif item in ("figure3", "FigureS9")
        return plot_continuations(e, item == "FigureS9")
    elseif item == "FigureS1"
        r = readtable(joinpath(data, "Monthly_HadISST.csv"))
        f = new_figure(1100, 650)
        ax = paper_axis(f[1, 1]; xlabel="Year", ylabel=rich("Temperature anomaly (", degc(), ")"),
                        limits=((1880, 2027), nothing))
        for (k, d) in enumerate(DS)
            z = r[!, d]
            ref = mean(filter(!isnan, z[(r.t .>= 1991) .& (r.t .< 2021)]))
            lines!(ax, r.t, z .- ref .+ 0.88; linewidth=0.9, color=MATLAB_ORDER[k], label=d)
        end
        axislegend(ax; position=:lt, orientation=:horizontal, framevisible=true, framecolor=GREY)
        return f
    elseif item == "FigureS2"
        r = readtable(joinpath(data, "Monthly_HadISST.csv"))
        f = new_figure(1100, 650)
        ax = nothing
        for (k, (c, name)) in enumerate(zip(["NINO34", "volc2", "ssn"], ["ENSO", "Volcanic aerosols", "Sunspots"]))
            z = r[!, c]; ok = filter(!isnan, z)
            ax = paper_axis(f[k, 1]; ylabel=name, limits=((1880, 2027), nothing))
            lines!(ax, r.t, (z .- mean(ok)) ./ std(ok); color=METHOD_COLORS[1], linewidth=0.9)
            k < 3 && hidexdecorations!(ax; grid=false, ticks=false)
        end
        ax.xlabel = "Year"
        rowgap!(f.layout, 8)
        return f
    elseif item == "FigureS10"
        f = new_figure(1100, 650)
        ds = ["zero", "ramp", "NASA_smoothed", "NASA_quadratic"]
        names = ["Zero acceleration", "Increasing acceleration", "NASA-smoothed acceleration",
                 "Constant positive acceleration"]
        for k in 1:4
            z = readtable(joinpath(source, "simulations", "accuracy", "DGP_$(ds[k]).csv"))
            ax = paper_axis(f[(k - 1) ÷ 2 + 1, (k - 1) % 2 + 1]; title="$('a' + k - 1)  $(names[k])",
                            ylabel=per_decade("−2"), xlabel=k > 2 ? "Year" : "",
                            limits=((1881, z.t[end]), (-0.25, 0.32)),
                            xticks=[1881, 1920, 1960, 2000, 2026])
            hlines!(ax, 0; color=:black, linestyle=:dot, linewidth=0.8)
            vlines!(ax, z.t[end] - 10; color=:black, linestyle=:dash, linewidth=0.8)
            lines!(ax, z.t, z.a; color=:black, linewidth=2.1)
        end
        return f
    end
    error("Unknown figure: $item")
end

"Figure 1 (recent paths of the mean) and Figures S3-S8 (full-sample paths)."
function plot_paths(item, e)
    recent = item == "figure1"
    name = recent ? "Mean" : ["Mean", "NASA", "NOAA", "HadCRU", "Berk", "ERA5"][parse(Int, item[8:end]) - 2]
    z = readtable(joinpath(e, "validated_monthly", "$(name)_ss_paths.csv"))
    paths = Dict(m => readtable(joinpath(e, "reporting", "$(name)_$(m)_paths.csv")) for m in MS[2:4])
    paths["ss"] = z
    f = recent ? new_figure(1250, 430) : new_figure(850, 900)
    objs = ["x", "v", "a"]
    units = [rich("Temperature anomaly (", degc(), ")"), rich("Rate (", per_decade("−1"), ")"),
             rich("Acceleration (", per_decade("−2"), ")")]
    titles = ["Warming level", "Warming rate", "Warming acceleration"]
    limits = [(0.35, 1.85), (0, 0.75), (-0.15, 0.55)]
    handles = Any[]; labels = String[]
    for j in 1:3
        o = objs[j]
        pos = recent ? f[2, j] : f[j+1, 1]
        ax = paper_axis(pos; ylabel=units[j], title="$('a' + j - 1)  $(titles[j])")
        if recent
            limits!(ax, 2000, 2026.8, limits[j]...)
            ax.xticks = [2000, 2010, 2020, 2026]
            ax.xlabel = "Year"
        else
            xlims!(ax, z.t[1], 2026.8)
            vlines!(ax, z.t[end] - 10; color=GREY, linestyle=:dot)
            j == 3 && (ax.xlabel = "Year")
        end
        j == 3 && hlines!(ax, 0; color=GREY, linewidth=0.8)
        if j == 1
            push!(handles, lines!(ax, z.t, z.y; color=RGBf(0.68, 0.68, 0.68), linewidth=0.8))
            push!(labels, "Observed")
        end
        band!(ax, z.t, z[!, o*"Low"], z[!, o*"High"]; color=(METHOD_COLORS[1], 0.14))
        for m in 1:4
            j == 3 && m == 4 && continue           # changepoint acceleration is zero by construction
            p = paths[MS[m]]
            style = m == 4 ? :dash : :solid
            if recent && o == "v" && MS[m] == "changepoint"
                h = stairs!(ax, p.t, p.v; step=:post, color=METHOD_COLORS[m], linewidth=LW, linestyle=style)
            else
                h = lines!(ax, p.t, p[!, o]; color=METHOD_COLORS[m], linewidth=LW, linestyle=style)
            end
            j == 1 && (push!(handles, h); push!(labels, METHOD_LABELS[m]))
        end
    end
    if recent
        Legend(f[1, 1:3], handles, labels; orientation=:horizontal, framevisible=false, tellwidth=false)
    else
        Label(f[0, 1], name; font=:bold, fontsize=15, tellwidth=false)
        Legend(f[1, 1], handles, labels; orientation=:horizontal, framevisible=false, tellwidth=false)
    end
    return f
end

"Figure 2: endpoint estimates and intervals grouped by estimator."
function plot_endpoints(fit::DataFrame)
    fit = fit[fit.Specification .== "monthly", :]
    records = ["NASA", "NOAA", "HadCRU", "Berk", "ERA5", "Mean"]
    names = ["NASA", "NOAA", "HadCRUT5", "Berkeley Earth", "ERA5", "Arithmetic mean"]
    colors = [RGBf(68/255, 119/255, 170/255), RGBf(238/255, 119/255, 51/255), RGBf(34/255, 136/255, 51/255),
              RGBf(204/255, 102/255, 119/255), RGBf(102/255, 170/255, 170/255), RGBf(34/255, 34/255, 34/255)]
    shades = [RGBf(234/255, 242/255, 250/255), RGBf(252/255, 240/255, 232/255),
              RGBf(247/255, 243/255, 223/255), RGBf(242/255, 234/255, 247/255)]
    markers = [:circle, :rect, :utriangle, :diamond, :dtriangle, :star5]
    objects = ["x", "v", "a", "average_a"]
    titles = ["a   Warming level", "b   Warming rate", "c   Warming acceleration",
              "d   Average acceleration\nover past decade"]
    units = [degc(), per_decade("−1"), per_decade("−2"), per_decade("−2")]
    ranges = [(1.25, 1.60), (-0.04, 0.80), (-0.06, 0.68), (-0.04, 0.50)]
    positions = vec([p + 7.8 * g for p in 1.5:6.5, g in 0:3])
    f = new_figure(1350, 800)
    for k in 1:4
        lo, hi = ranges[k]
        ax = paper_axis(f[1, k]; title=titles[k], xlabel=units[k], yreversed=true,
                        limits=((lo, hi), (-0.6, 30.7)), xgridvisible=false, ygridvisible=false,
                        yticks=(positions, k == 1 ? repeat(names, 4) : fill("", 24)),
                        yticksvisible=k == 1)
        for m in 1:4
            top = (m - 1) * 7.8
            poly!(ax, Rect2f(lo, top - 0.4, hi - lo, 7.4); color=shades[m], strokewidth=0)
            text!(ax, hi - 0.025 * (hi - lo), top + 0.2; text=METHOD_LABELS[m], align=(:right, :center),
                  font=:bold, fontsize=12)
        end
        vlines!(ax, k == 1 ? 1.5 : 0.0; color=:black, linestyle=:dash, linewidth=0.8)
        for m in 1:4, j in 1:6
            top = (m - 1) * 7.8
            z = one(fit, (fit.Method .== MS[m]) .& (fit.Dataset .== records[j]) .& (fit.Object .== objects[k]))
            y = top + 0.5 + j
            if isfinite(z.CILow) && isfinite(z.CIHigh)
                lines!(ax, [z.CILow, z.CIHigh], [y, y]; color=colors[j], linewidth=1)
                scatter!(ax, [z.CILow, z.CIHigh], [y, y]; marker=:vline, markersize=9, color=colors[j])
            end
            scatter!(ax, [z.Estimate], [y]; marker=markers[j], markersize=markers[j] == :star5 ? 11 : 8,
                     color=colors[j])
        end
    end
    colgap!(f.layout, 12)
    return f
end

"Figure 3 and Figure S9: conditional continuations to 2 °C with a 1.5 °C zoom."
function plot_continuations(empirical::AbstractString, supplement::Bool)
    half = continuation_results(empirical, 1.5)
    two = continuation_results(empirical, 2.0)
    W, H = 990, 490
    f = new_figure(W, H)
    box(x, y, w, h) = BBox(x * W, (x + w) * W, y * H, (y + h) * H)
    if supplement
        main = paper_axis(f; bbox=box(0.08, 0.17, 0.54, 0.66), gridalpha=0.15)
        zoom = paper_axis(f; bbox=box(0.70, 0.17, 0.27, 0.66), gridalpha=0.15)
        legendbox = box(0.08, 0.89, 0.89, 0.08)
    else
        main = paper_axis(f; bbox=box(0.09, 0.14, 0.88, 0.65), gridalpha=0.15)
        backdrop = Axis(f; bbox=box(0.60, 0.155, 0.37, 0.33), backgroundcolor=:white)
        hidedecorations!(backdrop)
        for s in (:left, :right, :top, :bottom)
            setproperty!(backdrop, Symbol(s, :spinecolor), RGBf(0.75, 0.75, 0.75))
        end
        zoom = paper_axis(f; bbox=box(0.65, 0.22, 0.27, 0.20), gridalpha=0.15, backgroundcolor=:white,
                          titlesize=12, xticklabelsize=11, yticklabelsize=11)
        legendbox = box(0.09, 0.90, 0.87, 0.07)
    end
    limits!(main, 2014.5, 2048.2, 0.93, 2.14)
    limits!(zoom, 2026, 2031.65, 1.431, 1.569)
    main.ylabel = rich("Warming above pre-industrial (", degc(), ")")
    main.xlabel = "Year"
    main.title = "a   Continuations to 2 °C"
    zoom.title = "b   Crossings of 1.5 °C"
    zoom.xticks = [2026, 2028, 2030]
    zoom.yticks = [1.45, 1.5, 1.55]
    hlines!(main, 2; color=GREY, linewidth=0.8)
    vlines!(main, two.Endpoint[1]; color=:black, linestyle=:dot, linewidth=0.8)
    poly!(main, Rect2f(2026, 1.431, 5.65, 0.138); color=:transparent, strokecolor=RGBf(0.55, 0.55, 0.55),
          strokewidth=0.8)
    hlines!(zoom, 1.5; color=GREY, linewidth=0.8)
    dy = [0.065, 0.035, 0.057, 0.057]; dx = [0.2, -0.55, 0, 0]
    dyZoom = [0.022, -0.019, 0.021, -0.019]; dxZoom = [-0.08, -0.09, 0, 0.22]
    handles = Any[]
    function curve!(ax, row, style, col)
        years = range(row.Endpoint, row.CrossingYear; length=300)
        h = (years .- row.Endpoint) ./ 10
        lines!(ax, years, row.Level .+ row.Rate .* h .+ 0.5 .* row.Acceleration .* h .^ 2;
               linestyle=style, color=col, linewidth=LW)
    end
    for (j, method) in enumerate(MS)
        file = method == "ss" ? joinpath(empirical, "validated_monthly", "Mean_ss_paths.csv") :
               joinpath(empirical, "reporting", "Mean_$(method)_paths.csv")
        p = readtable(file)
        selected = (two.Method .== method) .& .!endswith.(two.Continuation, "constant rate")
        model = one(two, selected); small = one(half, selected)
        maximum(abs.([p.t[end], p.x[end], p.v[end], p.a[end]] .-
                     [model.Endpoint, model.Level, model.Rate, model.Acceleration])) < 1e-7 ||
            error("Endpoint/path mismatch.")
        col = METHOD_COLORS[j]
        for ax in (main, zoom)
            h = lines!(ax, p.t, p.x; color=col, linewidth=1.9)
            ax === main && push!(handles, h)
            curve!(ax, model, :dash, col)
            if supplement && j <= 2
                flat = one(two, (two.Method .== method) .& endswith.(two.Continuation, "constant rate"))
                curve!(ax, flat, :dot, col)
                if ax === main
                    scatter!(ax, [flat.CrossingYear], [2.0]; color=:white, strokecolor=col, strokewidth=1.2,
                             markersize=8)
                    text!(ax, flat.CrossingYear, 2 - 0.055; text=@sprintf("%.1f", flat.CrossingYear),
                          color=col, align=(:center, :center))
                end
            end
            scatter!(ax, [small.CrossingYear], [1.5]; color=col, markersize=6)
        end
        scatter!(main, [model.CrossingYear], [2.0]; color=col, markersize=8)
        text!(main, model.CrossingYear + dx[j], 2 + dy[j]; text=@sprintf("%.1f", model.CrossingYear),
              color=col, align=(:center, :center))
        text!(zoom, small.CrossingYear + dxZoom[j], 1.5 + dyZoom[j]; text=@sprintf("%.1f", small.CrossingYear),
              color=col, fontsize=10, align=(:center, :center))
    end
    Legend(f, handles, METHOD_LABELS; bbox=legendbox, orientation=:horizontal, framevisible=false)
    return f
end
