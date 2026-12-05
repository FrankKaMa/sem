#!/usr/bin/env python3
"""
Demo: recover a known evolutionary tree from simulated DNA sequences.

1. Draw a random "true" tree with 5 species and simulate a DNA alignment along it.
2. Start the structural EM algorithm from a different random tree.
3. Print the log-likelihood of every step and compare the result with the true tree
   (Robinson-Foulds distance: number of splits found in only one of the two trees).
4. With --plot, draw docs/demo-light.png and docs/demo-dark.png (needs matplotlib).

Run from the repository root, or from anywhere after `pip install -e .`:

    python -m sem.demo            # text output only, under a second
    python -m sem.demo --plot     # also draw the figures
"""

import argparse
import math
import os
import random

import numpy as np

import sem

PRIORS = {"A": 0.2, "C": 0.3, "G": 0.2, "T": 0.3}


def substitution_model(p_stay):
    """Per time step a base stays with probability p_stay, else changes to one of the other three."""
    p_change = (1 - p_stay) / 3
    matrix = [[p_stay if a == b else p_change for b in range(4)] for a in range(4)]
    return sem.SubstitutionModel(states=list(PRIORS), matrix=matrix, priors=PRIORS)


# --- the run -------------------------------------------------------------------


def run(seed, nodes, sites, p_stay, steps, rho):
    random.seed(seed)
    np.random.seed(seed)
    model = substitution_model(p_stay)

    true_tree = sem.random_tree(nodes)
    initial_tree = sem.random_tree(nodes)
    alignment = sem.simulate_alignment(true_tree, sites, model)

    print(f"Simulated {sites} DNA sites for {len(alignment)} species along a random tree:\n")
    for species in sorted(alignment, key=int):
        print(f"  species {species}  {alignment[species][:60]}...")
    true_log_likelihood = sem.log_likelihood(alignment, true_tree, model)
    print(f"\n  True tree       {true_tree.newick():<22} log-likelihood {true_log_likelihood:9.2f}")
    distance = sem.robinson_foulds(true_tree, initial_tree)
    print(f"  Initial tree    {initial_tree.newick():<22} Robinson-Foulds distance to true tree: {distance}\n")

    history = []
    estimated = sem.structural_em(
        alignment,
        initial_tree,
        model,
        steps=steps,
        rho=rho,
        callback=lambda step, tree, log_likelihood: history.append((step, tree, log_likelihood)),
        verbose=True,
    )

    distance = sem.robinson_foulds(true_tree, estimated)
    print(f"\n  Estimated tree  {estimated.newick():<22} Robinson-Foulds distance to true tree: {distance}")
    estimated_log_likelihood = sem.log_likelihood(alignment, estimated, model)
    print(f"  Log-likelihood  estimated tree {estimated_log_likelihood:.2f}, true tree {true_log_likelihood:.2f}")
    return true_tree, initial_tree, estimated, alignment, history, model


# --- the figure ----------------------------------------------------------------

THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        "match": "#257de0",
        "miss": "#f47230",
        "highlight": "#cce3fd",
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#333333",
        "match": "#338ced",
        "miss": "#e76624",
        "highlight": "#173a5e",
    },
}


def layout(tree):
    """Equal-angle layout of an unrooted tree: each subtree gets an angle share by its leaves."""
    root = tree.neighbors(tree.leaves()[0])[0]  # same place as in Graph.newick
    position = {root: (0.0, 0.0)}

    def place(node, parent, start, end):
        children = [c for c in tree.neighbors(node) if c != parent]
        children.sort(key=lambda c: min(int(x) for x in tree.leaves_below(c, node)))
        total = sum(len(tree.leaves_below(c, node)) for c in children)
        angle = start
        for child in children:
            width = (end - start) * len(tree.leaves_below(child, node)) / total
            middle = angle + width / 2
            length = tree.branch_length(node, child)
            x, y = position[node]
            position[child] = (x + length * math.cos(middle), y + length * math.sin(middle))
            place(child, node, angle, angle + width)
            angle += width

    place(root, None, math.pi / 2, math.pi / 2 + 2 * math.pi)
    return position


def heading(ax, title, subtitle, colors):
    """Bold title with a muted subtitle line, both above the plot area."""
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=colors["text"], pad=22)
    ax.annotate(
        subtitle,
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=10,
        color=colors["muted"],
        va="bottom",
    )


def draw_tree(ax, tree, true_splits, title, subtitle, colors):
    position = layout(tree)
    all_leaves = set(tree.leaves())
    reference = tree.leaves()[0]
    for a, b in tree.edges():
        (x1, y1), (x2, y2) = position[a], position[b]
        side = set(tree.leaves_below(b, a))
        if tree.degree(a) == 1 or tree.degree(b) == 1:
            style = {"color": colors["muted"], "linewidth": 2, "linestyle": "-"}
        else:
            split = frozenset(side if reference not in side else all_leaves - side)
            if true_splits is None:
                style = {"color": colors["text"], "linewidth": 3, "linestyle": "-"}
            elif split in true_splits:
                style = {"color": colors["match"], "linewidth": 3, "linestyle": "-"}
            else:
                style = {"color": colors["miss"], "linewidth": 3, "linestyle": (0, (3, 2))}
        ax.plot([x1, x2], [y1, y2], solid_capstyle="round", zorder=1, **style)
    for node, (x, y) in position.items():
        if tree.degree(node) == 1:
            ax.scatter([x], [y], s=420, color=colors["surface"], edgecolors=colors["muted"], linewidths=1.5, zorder=2)
            ax.text(x, y, node, ha="center", va="center", fontsize=11, color=colors["text"], zorder=3)
        else:
            ax.scatter([x], [y], s=30, color=colors["muted"], zorder=2)
    xs = [p[0] for p in position.values()]
    ys = [p[1] for p in position.values()]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 1.2
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy - span, cy + span)
    ax.set_aspect("equal")
    ax.axis("off")
    heading(ax, title, subtitle, colors)


def draw_alignment(ax, alignment, colors, shown=36):
    from matplotlib.patches import Rectangle

    species = sorted(alignment, key=int)
    sites = len(alignment[species[0]])
    for column in range(shown):
        bases = {alignment[s][column] for s in species}
        if len(bases) > 1:
            ax.add_patch(
                Rectangle((column - 0.5, -0.5), 1, len(species), color=colors["highlight"], linewidth=0, zorder=0)
            )
        for row, s in enumerate(species):
            ax.text(
                column,
                row,
                alignment[s][column],
                ha="center",
                va="center",
                fontsize=10.5,
                family="monospace",
                color=colors["text"],
            )
    for row, s in enumerate(species):
        ax.text(-1.2, row, f"species {s}", ha="right", va="center", fontsize=10, color=colors["muted"])
    ax.set_xlim(-8.5, shown)
    ax.set_ylim(len(species) - 0.5, -0.7)
    ax.axis("off")
    heading(
        ax,
        "Input: DNA of 5 present-day species",
        f"first {shown} of {sites} sites, shaded columns differ between species",
        colors,
    )


def draw_log_likelihood(ax, history, true_log_likelihood, colors):
    steps = [h[0] for h in history]
    values = [h[2] for h in history]
    best = values.index(max(values))
    ax.axhline(true_log_likelihood, color=colors["muted"], linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.text(
        steps[len(steps) // 2],
        true_log_likelihood - 3,
        "true tree",
        ha="left",
        va="top",
        fontsize=10,
        color=colors["muted"],
    )
    low, high = min([*values, true_log_likelihood]), max([*values, true_log_likelihood])
    ax.set_ylim(low - 0.04 * (high - low), high + 0.1 * (high - low))
    ax.plot(steps, values, color=colors["match"], linewidth=2, zorder=2)
    ax.scatter(steps, values, s=64, color=colors["match"], edgecolors=colors["surface"], linewidths=2, zorder=3)
    ax.annotate(
        "returned tree",
        (steps[best], values[best]),
        xytext=(4, -30),
        textcoords="offset points",
        ha="right",
        fontsize=10,
        color=colors["text"],
        arrowprops={"arrowstyle": "-", "color": colors["muted"], "linewidth": 1},
    )
    ax.annotate(
        "initial tree",
        (steps[0], values[0]),
        xytext=(10, 4),
        textcoords="offset points",
        ha="left",
        fontsize=10,
        color=colors["text"],
    )
    ax.set_xticks(steps)
    ax.set_xlabel("EM step", color=colors["muted"], fontsize=10)
    ax.grid(axis="y", color=colors["grid"], linewidth=1)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(colors["grid"])
    ax.tick_params(colors=colors["muted"], labelsize=9, length=0)
    ax.set_facecolor(colors["surface"])
    heading(ax, "Log-likelihood per step", "higher is better", colors)


def plot(true_tree, initial_tree, estimated, alignment, history, model, theme, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = THEMES[theme]
    true_splits = true_tree.splits()
    true_ll = sem.log_likelihood(alignment, true_tree, model)

    fig = plt.figure(figsize=(12, 7.6), facecolor=colors["surface"])
    grid = fig.add_gridspec(
        2, 3, height_ratios=[1, 1.45], hspace=0.36, wspace=0.12, left=0.03, right=0.98, top=0.92, bottom=0.08
    )
    draw_alignment(fig.add_subplot(grid[0, 0:2]), alignment, colors)
    draw_log_likelihood(fig.add_subplot(grid[0, 2]), history, true_ll, colors)

    trees = [
        (true_tree, None, "True tree", "used to simulate the DNA"),
        (
            initial_tree,
            true_splits,
            "Initial tree (random)",
            f"Robinson-Foulds distance {sem.robinson_foulds(true_tree, initial_tree)}",
        ),
        (
            estimated,
            true_splits,
            "Estimated tree",
            f"Robinson-Foulds distance {sem.robinson_foulds(true_tree, estimated)}",
        ),
    ]
    for column, (tree, reference, title, subtitle) in enumerate(trees):
        draw_tree(fig.add_subplot(grid[1, column]), tree, reference, title, subtitle, colors)

    legend = [
        Line2D([], [], color=colors["text"], linewidth=3, label="inner branch of the true tree"),
        Line2D([], [], color=colors["match"], linewidth=3, label="same split as in the true tree"),
        Line2D([], [], color=colors["miss"], linewidth=3, linestyle=(0, (3, 2)), label="split not in the true tree"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10,
        labelcolor=colors["text"],
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.savefig(path, dpi=150, facecolor=colors["surface"])
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--sites", type=int, default=200, help="length of the alignment (default 200)")
    parser.add_argument("--steps", type=int, default=6, help="EM steps (default 6)")
    parser.add_argument("--plot", action="store_true", help="draw docs/demo-light.png and docs/demo-dark.png")
    args = parser.parse_args()

    result = run(args.seed, nodes=8, sites=args.sites, p_stay=0.97, steps=args.steps, rho=0.3)
    if args.plot:
        docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
        os.makedirs(docs, exist_ok=True)
        for theme in THEMES:
            plot(*result, theme, os.path.normpath(os.path.join(docs, f"demo-{theme}.png")))


if __name__ == "__main__":
    main()
