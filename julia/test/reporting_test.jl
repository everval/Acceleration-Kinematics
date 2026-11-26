# Reporting: every supplementary table rendered from outputs/saved must reproduce the
# HTML and LaTeX written by MATLAB R2026b (test/fixtures/reporting; MATLAB's sentence
# "companion CSV and MAT files" reads "companion CSV file" here, and the first LaTeX
# comment line naming the generator is skipped). Figures are rendered and checked for
# existence; their content is compared by eye against the MATLAB exports.
using Test, DataFrames
using KinematicsReplication
const R = KinematicsReplication.Reporting
const P = KinematicsReplication.Pipeline

const SAVED = joinpath(P.PACKAGE_ROOT, "outputs", "saved")
const DATA = joinpath(P.PACKAGE_ROOT, "data")
const FIX = joinpath(@__DIR__, "fixtures", "reporting")
const OUT = mktempdir()

items, titles = P.item_catalog()

@testset "tables match MATLAB" begin
    for (item, title) in zip(items, titles)
        startswith(item, "Table") || continue
        values, panels = R.paper_table(item, SAVED)
        R.emit_table(item, title, values, panels, OUT)
        @test read(joinpath(OUT, "$item.html"), String) == read(joinpath(FIX, "$item.html"), String)
        tex = readlines(joinpath(OUT, "$item.tex"))[2:end]
        @test tex == readlines(joinpath(FIX, "$item.tex"))
    end
end

@testset "manuscript anchors" begin
    dates = [2030.9 2028.7 2028.5 2028.4 2027.5 2027.5; 2046.7 2042.9 2039.7 2037.5 2037.5 2035.7]
    for k in 2:3
        v, _ = R.paper_table("TableS$k", SAVED)
        @test maximum(abs.(v.CrossingYear .- dates[k-1, :])) < 0.05
    end
end

@testset "figures render" begin
    for item in items
        startswith(item, "Table") && continue
        fig = R.paper_figure(item, SAVED, DATA)
        file = joinpath(OUT, "$item.png")
        R.save(file, fig)
        @test filesize(file) > 10_000
    end
end
