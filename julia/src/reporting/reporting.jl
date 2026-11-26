"""
    Reporting

Figures (CairoMakie) and typeset tables (CSV, HTML, LaTeX) for the 36 manuscript
items, plus the top-level entry points `replicate`, `run_all` and
`validate_package`. Ported from `matlab/private/{replicate_item,paper_figure,
paper_table,emit_table,plot_endpoints,plot_continuations,continuation_results}.m`.
Reporting code only reads numerical results; it never fits a model.
"""
module Reporting

using ..Compat: readtable, writetable, mkpath_if
using ..Pipeline: PACKAGE_ROOT, item_catalog, estimate_item, verify_snapshot, stage_workspace,
                  run_empirical, collect_empirical, validate_smooth_design,
                  run_parametric_reference_study, collect_reference_coverage
using CairoMakie, DataFrames, Dates, Printf, Statistics

export replicate, run_all, validate_package, paper_table, paper_figure, emit_table,
       continuation_results

include("tables.jl")
include("emit.jl")
include("figures.jl")
include("replicate.jl")

end # module Reporting
