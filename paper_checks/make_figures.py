"""Draw the paper's two figures: optimisation pressure (fig2_*) and synthetic misreading (fig3_*).

Since 12-03 the toy example is Table 1, so these are Figure 1 and Figure 2 of the paper (Figures 2 and 3 before);
the file names keep the old numbers so that main.tex, make_submission.py and make_arxiv.py need not change.

    python make_figures.py <repository dir> <output dir>                 preprint version   -> its figures folder
    python make_figures.py <repository dir> <output dir> --submission    submission version -> the paper's figures folder

Reads result files only. Without the option it writes fig2_pressure.pdf/.png (two columns wide, three objectives) and
fig3_misreading.pdf/.png (one column, 2.75 in high). With --submission it writes fig2_pressure_1col.pdf/.png and
fig3_misreading_1col.pdf/.png: one column of the IJCAI layout (3.375 in), 1.4 in and 1.25 in high, with all text in
9-point type as the IJCAI author kit asks. In that version the pressure figure shows two objectives (utilitarian,
max-min) and leaves out Nash welfare.
Sources
    pressure:   results/aasb/paper/fig2_goodhart_curves.csv (sim_exact, true_exact, overestimate_exact),
                results/aasb/describe/packages.csv (draft and oracle welfare per objective)
    misreading: results/aasb/synthetic/summary.csv (scenario = structured, group_name = Investors, rho = 0.3,
                objective = maxmin, column true_welfare)
The palette and mark specifications are the project's own (code/sim/reporting/style.py).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


def load_style(sim_dir: Path):
    spec = importlib.util.spec_from_file_location("sim_style", sim_dir / "code" / "sim" / "reporting" / "style.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def figure_pressure(sim_dir: Path, out_dir: Path, st) -> None:
    import matplotlib.pyplot as plt

    curves = pd.read_csv(sim_dir / "results/aasb/paper/fig2_goodhart_curves.csv")
    packages = pd.read_csv(sim_dir / "results/aasb/describe/packages.csv").set_index("package")
    objectives = [("utilitarian", r"Utilitarian ($p=1$)"), ("nash", r"Nash ($p\to0$)"),
                  ("maxmin", r"Max-min ($p\to-\infty$)")]
    simulators = [("r1a_gpt", "gpt-6-luna (named)"), ("r1a_llama", "Llama (named)")]

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.5), sharex=True, sharey=True)
    for r, (sim, sim_label) in enumerate(simulators):
        for c, (obj, obj_label) in enumerate(objectives):
            ax = axes[r, c]
            d = curves[(curves.simulator == sim) & (curves.objective == obj)].sort_values("log2_n")
            draft = packages.loc["ED (retain all)", f"W_{obj}"]
            oracle = packages.loc[f"optimum: {obj}", f"W_{obj}"]
            for level, colour, label in ((oracle, st.INK_SECONDARY, "Oracle"), (draft, st.CONTEXT, "Draft")):
                ax.axhline(level, color=colour, linewidth=0.9, zorder=1)
                ax.text(0.0, level + 0.004, label, color=st.INK_SECONDARY, fontsize=6.5, ha="left", va="bottom")
            colour, marker, label = st.QUANTITY_STYLE["sim"]
            ax.plot(d.log2_n, d.sim_exact, linestyle=(0, (2.2, 1.2)), label=label, zorder=3,
                    **st.line_kwargs(colour, marker))
            colour, marker, label = st.QUANTITY_STYLE["true"]
            ax.plot(d.log2_n, d.true_exact, linestyle="-", label=label, zorder=4, **st.line_kwargs(colour, marker))
            gap = float(d.overestimate_exact.iloc[-1])
            sign = "+" if gap >= 0 else "−"
            ax.text(0.98, 0.05, f"gap at $J=2^{{18}}$: {sign}{abs(gap):.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6.5, color=st.INK_SECONDARY)
            if r == 0:
                ax.set_title(obj_label)
            if c == 0:
                ax.set_ylabel(f"{sim_label}\nwelfare")
            ax.set_xticks([0, 4, 8, 12, 16, 18])
            ax.set_ylim(0.44, 0.685)
            ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    fig.supxlabel(r"Search budget $\log_2 J$ (best of $J$ random packages; $J=2^{18}$ is the plug-in design)",
                  fontsize=8, color=st.INK_SECONDARY, y=0.035)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.005), handlelength=3.2,
               columnspacing=2.2)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.865, bottom=0.13, wspace=0.07, hspace=0.13)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_pressure.{ext}", dpi=300)
    plt.close(fig)


def figure_misreading(sim_dir: Path, out_dir: Path, st) -> None:
    import matplotlib.pyplot as plt

    summary = pd.read_csv(sim_dir / "results/aasb/synthetic/summary.csv")
    d = summary[(summary.scenario == "structured") & (summary.group_name == "Investors")
                & (summary.rho == 0.3) & (summary.objective == "maxmin")]
    table = d.pivot_table(index="method", columns="e_s", values="true_welfare")
    labels = {"guard": "GUARD", "sim_plugin": "Simulator plug-in", "pilot_sim_plugin": "Pilot + sim. plug-in",
              "guard_pess": "GUARD-pess", "guard_est": "GUARD-est", "pilot_only": "Pilot only"}

    fig, ax = plt.subplots(figsize=(3.3, 2.75))
    oracle = float(table.loc["oracle"].iloc[0])
    ax.axhline(oracle, color=st.INK_SECONDARY, linewidth=0.9, zorder=1)
    ax.text(0.9, oracle + 0.0015, "Oracle", color=st.INK_SECONDARY, fontsize=6.5, ha="right", va="bottom")
    for method in ("guard", "sim_plugin", "pilot_sim_plugin", "guard_pess", "guard_est", "pilot_only"):
        colour, marker, _ = st.METHOD_STYLE[method]
        ax.plot(table.columns, table.loc[method], label=labels[method], zorder=5 if method == "guard" else 3,
                **st.line_kwargs(colour, marker))
    ax.set_xticks(list(table.columns))
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(0.562, 0.655)
    ax.set_yticks([0.57, 0.59, 0.61, 0.63, 0.65])
    ax.set_xlabel(r"Misreading strength $\eta$")
    ax.set_ylabel("True max-min welfare")
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, -0.2), ncol=3, columnspacing=1.0, handlelength=1.8,
              handletextpad=0.5, fontsize=6.8)
    fig.subplots_adjust(left=0.16, right=0.99, top=0.975, bottom=0.31)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_misreading.{ext}", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------------
# Submission version: one column of the IJCAI layout (3.375 in), as low as the seven-page limit allows. The author kit
# asks for "9-point type for captions, labels, and other text in illustrations", so every text element is 9 pt
# (12-03; before that 6-6.6 pt at 1.25 in high). Same sources, same colours and marker shapes as the arXiv figures.
# Vertical positions below are given in inches and converted with frac().
# ------------------------------------------------------------------------------------------------------------------
COLUMN_WIDTH = 3.375
PRESSURE_HEIGHT, MISREADING_HEIGHT = 1.4, 1.25
SMALL = {"label": 9.0, "tick": 9.0, "note": 9.0, "line": 1.25, "marker": 3.7, "ring": 0.8}


def small_line(st, colour, marker=None):
    kwargs = {"color": colour, "linewidth": SMALL["line"]}
    if marker is not None:
        kwargs.update(marker=marker, markersize=SMALL["marker"], markeredgecolor=st.SURFACE,
                      markeredgewidth=SMALL["ring"])
    return kwargs


def figure_pressure_one_column(sim_dir: Path, out_dir: Path, st) -> None:
    """Figure 1 of the submission (Figure 2 until 12-03): four panels, two personas x utilitarian and max-min welfare."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    curves = pd.read_csv(sim_dir / "results/aasb/paper/fig2_goodhart_curves.csv")
    packages = pd.read_csv(sim_dir / "results/aasb/describe/packages.csv").set_index("package")
    simulators = [("r1a_gpt", "gpt-6-luna (named)"), ("r1a_llama", "Llama (named)")]
    objectives = [("utilitarian", "utilitarian"), ("maxmin", "max-min")]
    height = PRESSURE_HEIGHT

    def frac(inches):                            # height above the lower edge, in inches -> figure fraction
        return inches / height

    fig = plt.figure(figsize=(COLUMN_WIDTH, height))
    grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.16, 1, 1], left=0.128, right=0.992, top=frac(height - 0.35),
                            bottom=frac(0.36), wspace=0.11)
    # Each reference level is named once, in a panel where 9-point type clears the curves: "oracle" above the top
    # level of the first panel, "draft" above the draft level of the last (Llama, max-min), where both curves stay low.
    level_labels = {(0, "utilitarian", "oracle"), (1, "maxmin", "draft")}
    first = None
    for s, (sim, sim_label) in enumerate(simulators):
        pair = []
        for o, (obj, obj_label) in enumerate(objectives):
            ax = fig.add_subplot(grid[0, 3 * s + o], sharex=first, sharey=first)
            first = first or ax
            pair.append(ax)
            d = curves[(curves.simulator == sim) & (curves.objective == obj)].sort_values("log2_n")
            draft = packages.loc["ED (retain all)", f"W_{obj}"]
            oracle = packages.loc[f"optimum: {obj}", f"W_{obj}"]
            ax.grid(False)                       # the two reference levels are the only horizontal rules that matter
            for level, colour, label in ((oracle, st.INK_SECONDARY, "oracle"), (draft, st.CONTEXT, "draft")):
                ax.axhline(level, color=colour, linewidth=0.7, zorder=1)
                if (s, obj, label) in level_labels:
                    ax.text(0.2, level + 0.003, label, color=st.INK_SECONDARY, fontsize=SMALL["note"], ha="left",
                            va="bottom")
            colour, marker, _ = st.QUANTITY_STYLE["sim"]
            ax.plot(d.log2_n, d.sim_exact, linestyle=(0, (2.4, 1.3)), zorder=3, **small_line(st, colour))
            ax.plot(d.log2_n.iloc[-1:], d.sim_exact.iloc[-1:], linestyle="none", zorder=5, **small_line(st, colour, marker))
            colour, marker, _ = st.QUANTITY_STYLE["true"]
            ax.plot(d.log2_n, d.true_exact, linestyle="-", zorder=4, **small_line(st, colour))
            ax.plot(d.log2_n.iloc[-1:], d.true_exact.iloc[-1:], linestyle="none", zorder=6, **small_line(st, colour, marker))
            gap = float(d.overestimate_exact.iloc[-1])
            ax.text(0.985, 0.03, rf"$\Delta$={'+' if gap >= 0 else '−'}{abs(gap):.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=SMALL["note"], color=st.INK_SECONDARY)
            ax.set_title(obj_label, fontsize=SMALL["label"], pad=2.0, color=st.INK_SECONDARY)
            ax.set_xlim(-2.2, 20.2)
            ax.set_xticks([0, 9, 18])
            ax.set_ylim(0.395, 0.722)
            ax.set_yticks([0.45, 0.55, 0.65])
            ax.tick_params(labelsize=SMALL["tick"], pad=1.5, length=2.0)
            if ax is not first:
                ax.tick_params(labelleft=False)
        left, right = pair[0].get_position().x0, pair[1].get_position().x1
        fig.text((left + right) / 2, frac(height - 0.01), sim_label, ha="center", va="top", fontsize=SMALL["label"],
                 color=st.INK)
        fig.add_artist(Line2D([left, right], [frac(height - 0.165)] * 2, color=st.AXIS, linewidth=0.6))
    first.set_ylabel("Welfare", fontsize=SMALL["label"], labelpad=2.0)
    fig.text(0.992, frac(0.015), r"Search budget $\log_2 J$", ha="right", va="bottom", fontsize=SMALL["label"],
             color=st.INK_SECONDARY)
    handles = [Line2D([], [], linestyle=(0, (2.4, 1.3)), **small_line(st, st.QUANTITY_STYLE["sim"][0], "s")),
               Line2D([], [], linestyle="-", **small_line(st, st.QUANTITY_STYLE["true"][0], "o"))]
    fig.legend(handles, ["simulated", "true"], loc="lower left", bbox_to_anchor=(0.0, frac(-0.005)), ncol=2,
               fontsize=SMALL["label"], handlelength=2.0, handletextpad=0.4, columnspacing=1.0, borderpad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_pressure_1col.{ext}", dpi=600)
    plt.close(fig)


def figure_misreading_one_column(sim_dir: Path, out_dir: Path, st) -> None:
    """Figure 2 of the submission (Figure 3 until 12-03): one panel, with the legend beside it in the order of the
    lines' right ends."""
    import matplotlib.pyplot as plt

    summary = pd.read_csv(sim_dir / "results/aasb/synthetic/summary.csv")
    d = summary[(summary.scenario == "structured") & (summary.group_name == "Investors")
                & (summary.rho == 0.3) & (summary.objective == "maxmin")]
    table = d.pivot_table(index="method", columns="e_s", values="true_welfare")
    labels = {"guard": "GUARD", "sim_plugin": "Simulator plug-in", "pilot_sim_plugin": "Pilot + sim. plug-in",
              "guard_pess": "GUARD-pess", "guard_est": "GUARD-est", "pilot_only": "Pilot only"}
    methods = sorted(labels, key=lambda m: -float(table.loc[m].iloc[-1]))    # legend order = order at the right edge
    height = MISREADING_HEIGHT

    def frac(inches):                            # height above the lower edge, in inches -> figure fraction
        return inches / height

    fig = plt.figure(figsize=(COLUMN_WIDTH, height))
    ax = fig.add_axes([0.13, frac(0.34), 0.44, frac(height - 0.36)])
    oracle = float(table.loc["oracle"].iloc[0])
    ax.axhline(oracle, color=st.INK_SECONDARY, linewidth=0.7, zorder=1)
    ax.text(0.45, oracle + 0.0012, "oracle", color=st.INK_SECONDARY, fontsize=SMALL["note"], ha="center", va="bottom")
    for method in methods:
        colour, marker, _ = st.METHOD_STYLE[method]
        kwargs = small_line(st, colour, marker)
        if method == "guard":                     # the rule the paper proposes: drawn last and slightly heavier
            kwargs["linewidth"] = 1.7
        ax.plot(table.columns, table.loc[method], label=labels[method], zorder=6 if method == "guard" else 3, **kwargs)
    ax.set_xticks(list(table.columns))
    ax.set_xlim(-0.06, 0.96)
    ax.set_ylim(0.563, 0.663)
    ax.set_yticks([0.57, 0.60, 0.63])
    ax.tick_params(labelsize=SMALL["tick"], pad=1.5, length=2.0)
    ax.set_xlabel(r"Misreading strength $\eta$", fontsize=SMALL["label"], labelpad=1.5)
    ax.set_ylabel("True welfare", fontsize=SMALL["label"], labelpad=2.0)
    fig.legend(loc="center left", bbox_to_anchor=(0.585, frac(height / 2 + 0.06)), ncol=1, fontsize=SMALL["label"],
               handlelength=1.8, handletextpad=0.4, labelspacing=0.25, borderpad=0.0)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_misreading_1col.{ext}", dpi=600)
    plt.close(fig)


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--submission"]
    if len(args) != 2:
        sys.exit(__doc__)
    sim_dir, out_dir = Path(args[0]), Path(args[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    st = load_style(sim_dir)
    st.apply_style()
    import matplotlib.pyplot as plt
    plt.rcParams.update({"savefig.bbox": "standard"})   # keep the exact figure size, so the width in LaTeX is known
    if "--submission" in sys.argv:
        figure_pressure_one_column(sim_dir, out_dir, st)
        figure_misreading_one_column(sim_dir, out_dir, st)
    else:
        figure_pressure(sim_dir, out_dir, st)
        figure_misreading(sim_dir, out_dir, st)
    print("wrote", ", ".join(sorted(p.name for p in out_dir.glob("fig[23]_*"))))


if __name__ == "__main__":
    main()
