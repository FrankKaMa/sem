"""Structural EM (Friedman et al. 2002): E-step, the two M-steps and the main loop."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable

import numpy as np

from .likelihood import Alignment, likelihood_root, log_likelihood, message, subtree_likelihoods
from .model import SubstitutionModel
from .tree import Graph, create_bifurcating_tree

Links = dict[tuple[str, str], tuple[int, float]]

# --- E-step ---


def posterior(
    tree: Graph, node: str, neighbor: str, site: int, alignment: Alignment, model: SubstitutionModel
) -> np.ndarray:
    """P(X_node = a | bases of the leaves at the site), for each state a, with the prior on node."""
    weights = model.priors * subtree_likelihoods(tree, node, neighbor, site, alignment, model)
    weights = weights * message(tree, neighbor, node, site, alignment, model)
    total = weights.sum()
    if total == 0:
        raise ZeroDivisionError(f"the bases at site {site} have probability 0 under the model")
    return weights / total


def edge_posterior(
    tree: Graph, child: str, parent: str, site: int, alignment: Alignment, model: SubstitutionModel
) -> np.ndarray:
    """P(X_child = a, X_parent = b | bases of the leaves at the site) as a matrix, with the prior on child."""
    below = model.priors * subtree_likelihoods(tree, child, parent, site, alignment, model)
    above = subtree_likelihoods(tree, parent, child, site, alignment, model)
    p = model.transition_matrix(tree.branch_length(child, parent))
    total = (below * p.dot(above)).sum()
    if total == 0:
        raise ZeroDivisionError(f"the bases at site {site} have probability 0 under the model")
    return below[:, None] * p * above[None, :] / total


def expected_counts(
    tree: Graph, root: str, alignment: Alignment, model: SubstitutionModel
) -> dict[tuple[str, str], np.ndarray]:
    """E-step: expected number of sites S_ij[a, b] at which node i has state a and node j state b.

    Returns one states x states matrix for every pair of nodes i, j with i < j as numbers,
    connected by an edge or not. Two leaves are simply counted. For an edge, the counts are
    the exact posterior expectations given the current tree. For other pairs, the two hidden
    nodes are treated as independent given the data: the approximation of Friedman et al.
    """
    nodes = sorted(tree.nodes(), key=int)
    leaves = {node for node in nodes if tree.degree(node) == 1}
    edges = tree.dfs_edges(root)
    parents = {child: parent for parent, child in edges}
    sites = len(next(iter(alignment.values())))
    observed = {leaf: [model.index[base] for base in alignment[leaf]] for leaf in leaves}

    # P(X_i = a | data) of every inner node i at every site, with the prior on i
    posteriors = {}
    for node in nodes:
        if node not in leaves:
            neighbor = parents.get(node, tree.neighbors(node)[0])
            posteriors[node] = [posterior(tree, node, neighbor, site, alignment, model) for site in range(sites)]

    size = len(model.states)
    counts = {(i, j): np.zeros((size, size)) for i, j in itertools.combinations(nodes, 2)}

    for parent, child in edges:
        if child in leaves:
            matrix = counts[(child, parent)]
            for site in range(sites):
                matrix[observed[child][site], :] += posteriors[parent][site]
        else:
            matrix = np.zeros((size, size))
            for site in range(sites):
                matrix += edge_posterior(tree, child, parent, site, alignment, model)
            if int(child) < int(parent):
                counts[(child, parent)] += matrix
            else:
                counts[(parent, child)] += matrix.T

    for i, j in itertools.combinations(nodes, 2):
        if tree.has_edge(i, j):
            continue
        matrix = counts[(i, j)]
        for site in range(sites):
            if i in leaves and j in leaves:
                matrix[observed[i][site], observed[j][site]] += 1
            elif i in leaves:
                matrix[observed[i][site], :] += posteriors[j][site]
            elif j in leaves:
                matrix[:, observed[j][site]] += posteriors[i][site]
            else:
                matrix += np.outer(posteriors[i][site], posteriors[j][site])
    return counts


# --- M-step I: the best branch length for every pair of nodes ---


def local_score(counts: np.ndarray, t: int, model: SubstitutionModel) -> float:
    """Sum over a, b of S[a, b] * (log P^t(a -> b) - log p(b)): how well a branch of length t fits the counts."""
    used = counts > 0
    with np.errstate(divide="ignore"):
        gain = np.log(model.transition_matrix(t)) - model.log_priors[None, :]
    return float((counts[used] * gain[used]).sum())


def optimize_branch_length(
    counts: np.ndarray, model: SubstitutionModel, eps: float, max_steps: int = 64, t_max: int = 2**20
) -> tuple[int, float]:
    """The integer branch length 1 <= t <= t_max with the highest local_score, and that score.

    1. Doubling t = 1, 2, 4, ... until the score increases by no more than eps.
       The maximum then lies between the last two points before that.
    2. Binary search in this interval for the first t with score(t + 1) <= score(t) + eps.

    This finds the maximum exactly if the score has a single peak in t, with about
    2 log2(t) evaluations. max_steps limits the steps of both phases together.
    """
    scores: dict[int, float] = {}

    def score(t: int) -> float:
        if t not in scores:
            scores[t] = local_score(counts, t, model)
        return scores[t]

    steps = 0
    lower = current = upper = 1
    while steps < max_steps:
        upper = min(2 * current, t_max)
        if upper == current or score(upper) <= score(current) + eps:
            break
        lower, current = current, upper
        steps += 1

    while lower < upper and steps < max_steps:
        middle = (lower + upper) // 2
        if score(middle + 1) > score(middle) + eps:
            lower = middle + 1
        else:
            upper = middle
        steps += 1
    score(lower)

    best = max(sorted(scores), key=lambda t: scores[t])  # on ties the smallest t
    return best, scores[best]


def score_links(counts: dict[tuple[str, str], np.ndarray], model: SubstitutionModel, eps: float, noise: float) -> Links:
    """Best branch length and score of every pair of nodes, the scores perturbed by Gaussian noise.

    The noise has standard deviation noise * (standard deviation of the scores); it lets the
    search leave local optima (simulated annealing). Draws from numpy's global random state.
    """
    links = {pair: optimize_branch_length(pair_counts, model, eps) for pair, pair_counts in counts.items()}
    sigma = np.std([score for _, score in links.values()]) * noise
    return {pair: (t, score + np.random.normal(0, sigma)) for pair, (t, score) in links.items()}


# --- M-step II a: the best tree for the scores ---


def maximum_spanning_tree(links: Links) -> Graph:
    """The spanning tree with the highest total score (Prim's algorithm), with the branch lengths of the links.

    links: {(i, j): (branch length, score)} for every pair of nodes
    """
    nodes = {node for pair in links for node in pair}
    ranked = sorted(links.items(), key=lambda item: item[1][1], reverse=True)
    tree = Graph()
    (a, b), (length, _) = ranked[0]
    tree.add_edge(a, b, length)
    while len(tree.nodes()) < len(nodes):
        for (a, b), (length, _) in ranked:
            if tree.has_node(a) != tree.has_node(b):
                tree.add_edge(a, b, length)
                break
        else:
            raise ValueError("the links do not connect all nodes")
    return tree


# --- the main loop ---


def structural_em(
    alignment: Alignment,
    tree: Graph,
    model: SubstitutionModel,
    steps: int = 10,
    rho: float = 0.3,
    eps: float = 1e-8,
    callback: Callable[[int, Graph, float], None] | None = None,
    verbose: bool = False,
) -> Graph:
    """Search the binary tree and branch lengths with the highest likelihood of the alignment.

    alignment:  {leaf: sequence} for the leaves '1' ... 'n'
    tree:       start tree, binary, with the leaves '1' ... 'n' and 2n - 2 nodes
    model:      the substitution model
    steps:      number of EM steps
    rho:        annealing: noise on the scores of step k has rho**k times their standard deviation
    eps:        smallest improvement of a score that still counts when optimizing a branch length
    callback:   called as callback(step, tree, log_likelihood) for the start tree (step 0) and
                for the tree of every step
    verbose:    print the log-likelihood and the time of every step

    Returns the tree with the highest log-likelihood of all steps, the start tree included.
    """
    root = likelihood_root(tree)
    best_tree = tree.copy()
    best = log_likelihood(alignment, tree, model)
    if verbose:
        print(f"Step 0: log-likelihood {best:10.2f}  (initial tree)")
    if callback is not None:
        callback(0, tree.copy(), best)

    noise = rho
    for step in range(1, steps + 1):
        start = time.perf_counter()
        counts = expected_counts(tree, root, alignment, model)  # E-step
        links = score_links(counts, model, eps, noise)  # M-step I
        noise *= rho
        tree = maximum_spanning_tree(links)  # M-step II
        create_bifurcating_tree(tree, root)

        value = log_likelihood(alignment, tree, model)
        improved = value > best
        if improved:
            best_tree, best = tree.copy(), value
        if verbose:
            note = "(best so far)" if improved else ""
            print(f"Step {step}: log-likelihood {value:10.2f}  {note:<13} Time: {time.perf_counter() - start:5.2f}s")
        if callback is not None:
            callback(step, tree.copy(), value)
    return best_tree
