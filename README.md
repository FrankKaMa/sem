# sem: structural EM for phylogenetic trees

[![CI](https://github.com/FrankKaMa/sem/actions/workflows/ci.yml/badge.svg)](https://github.com/FrankKaMa/sem/actions/workflows/ci.yml)

Given the DNA of species living today, which evolutionary tree explains it best?
This repository implements the **structural EM algorithm** of Friedman et al. (2002) in
plain Python and NumPy. It searches the tree topology and the branch lengths together,
by maximum likelihood, while the DNA of the ancestors stays unknown.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/demo-dark.png">
  <img alt="Demo: DNA of 5 species, the true tree, a random initial tree and the estimated tree, which has the same topology as the true tree; the log-likelihood rises from -1097 to -951 within six EM steps." src="docs/demo-light.png">
</picture>

The demo simulates 200 DNA sites along a random **true tree** and starts the search from a
different random tree. After six EM steps the **estimated tree** has the same topology as the
true tree (Robinson-Foulds distance 0: every inner branch splits the species into the same two
groups). Its log-likelihood is even slightly higher than that of the true tree, because the
branch lengths are fitted to this particular sample of DNA.

## Quickstart

```bash
git clone https://github.com/FrankKaMa/sem.git && cd sem
pip install -e .                  # installs the package sem and numpy
python -m sem.demo                # under a second

pip install -e ".[plot]"          # adds matplotlib
python -m sem.demo --plot         # also redraws docs/demo-light.png and docs/demo-dark.png
```

```text
Simulated 200 DNA sites for 5 species along a random tree:

  species 1  CTGGCGGTTAAGCTAAAAGTTACGAGTCGCCTCAAGGCTGCCGAGGCTTCGTAAGAGCGC...
  species 2  GTGGTGCATCTGGGAAAGTTCGCTAGATGGCGCGAGGGTGCCGAGGGACCGCTGCAGCGC...
  ...

  True tree       (1,((2,5),3),4);       log-likelihood   -956.67
  Initial tree    (1,(2,3),(4,5));       Robinson-Foulds distance to true tree: 4

Step 0: log-likelihood   -1097.05  (initial tree)
Step 1: log-likelihood    -964.98  (best so far) Time:  0.03s
...
Step 6: log-likelihood    -950.87  (best so far) Time:  0.03s

  Estimated tree  (1,((2,5),3),4);       Robinson-Foulds distance to true tree: 0
```

`--seed`, `--sites` and `--steps` change the scenario.

## The problem

- **A tree describes evolution.** The leaves are species living today, the inner nodes are
  their extinct ancestors, and the length of a branch is the time between them.
- **DNA changes along each branch.** At every site a base (A, C, G, T) is replaced with a
  small probability per time step, given by a 4×4 substitution matrix *P*. After *t* steps
  the probabilities are *P*<sup>*t*</sup>.
- **Only the leaves are observed.** The likelihood of a tree therefore sums over all possible
  bases of every ancestor; message passing along the tree (Felsenstein's pruning algorithm)
  does that efficiently.
- **There are too many trees to try them all.** For *n* species there are (2*n*−5)!! unrooted
  binary trees: 15 for 5 species, about 2·10<sup>20</sup> for 20 species.

## How structural EM works

The classic EM algorithm fills in the hidden ancestors *in expectation* and then fits the
parameters. Structural EM uses the same expectations to improve the **structure** of the tree
as well:

```mermaid
flowchart LR
    T["current tree"] --> E["<b>E-step</b><br/>expected substitution counts<br/>for every pair of nodes"]
    E --> M1["<b>M-step I</b><br/>best branch length and score<br/>for every pair"]
    M1 --> M2["<b>M-step II</b><br/>maximum spanning tree,<br/>made bifurcating"]
    M2 -- "new tree; the best one is kept" --> T
```

| Step | What happens | Function |
|---|---|---|
| E-step | With the current tree, compute for each site how likely each ancestor carried A, C, G or T. Sum this into expected counts *S*<sub>ij</sub>(*a*,*b*) for **every** pair of nodes *i*, *j*, including pairs that are not connected yet. | `expected_counts` in `sem/em.py`, message passing in `sem/likelihood.py` |
| M-step I | For every pair, find the branch length *t* that maximizes Σ *S*<sub>ij</sub>(*a*,*b*) · [log *P*<sup>*t*</sup>(*a*→*b*) − log *p*(*b*)]. The maximum is the score of that pair. Gaussian noise on the scores (simulated annealing, parameter ρ) lets the search leave local optima. | `score_links`, `optimize_branch_length` in `sem/em.py` |
| M-step II | The maximum spanning tree over the scores is the best tree for the expected counts. It is then rearranged so that every inner node has exactly three neighbors. | `maximum_spanning_tree` in `sem/em.py`, `create_bifurcating_tree` in `sem/tree.py` |
| Score | Log-likelihood of the new tree. The best tree over all steps is returned. | `log_likelihood` in `sem/likelihood.py` |

## Use it in your own code

After `pip install -e .` the package works from any directory:

```python
import sem

p = 0.03  # probability that a base changes in one time step
model = sem.SubstitutionModel(
    states=["A", "C", "G", "T"],
    matrix=[[1 - p if a == b else p / 3 for b in range(4)] for a in range(4)],  # in the order of states
    priors={"A": 0.2, "C": 0.3, "G": 0.2, "T": 0.3},
)

true_tree = sem.random_tree(8)  # 5 leaves '1' ... '5' and 3 inner nodes
start = sem.random_tree(8)
alignment = sem.simulate_alignment(true_tree, 100, model)  # {'1': 'CTGG...', ..., '5': '...'}

tree = sem.structural_em(alignment, start, model, steps=4)
print(tree.newick(), round(sem.log_likelihood(alignment, tree, model), 2))
print("Robinson-Foulds distance to the true tree:", sem.robinson_foulds(true_tree, tree))
```

Your own alignment works the same way: a dictionary from leaf name (`'1'` … `'n'`) to
sequence, and a start tree with 2*n*−2 nodes whose leaves carry these names.
Pass `verbose=True` to `structural_em` to print the log-likelihood of every step, and
`callback=lambda step, tree, log_likelihood: ...` to receive every intermediate tree.
`random_tree` and the noise of the search draw from Python's `random` and numpy's global
random state: `random.seed` and `numpy.random.seed` make a run reproducible.

## Tests

```bash
pip install -e ".[dev]"           # pytest and ruff
pytest                            # a few seconds
ruff check .                      # lint
ruff format --check .             # formatting
```

GitHub Actions runs all three on every push, the tests with Python 3.10 to 3.14.

The tests compare the code with independent calculations:

- **Likelihood:** message passing gives the same log-likelihood as the plain sum over all
  bases of all ancestors (trees with up to 14 nodes), and the probabilities of all possible
  alignment columns sum to 1.
- **M-step I:** for the expected counts of a branch of length *t*, the optimized length is *t*.
- **M-step II:** the maximum spanning tree has the largest weight of all spanning trees, and
  any tree is turned into a binary tree.
- **Whole algorithm:** structural EM finds the true tree in the demo setting, and the example
  above runs as printed.
- **Refactoring:** the cleanup of the original 2016 code was checked against it: 18 runs with
  8 to 12 nodes gave the same trees and bit-identical log-likelihoods.

## Performance

A cleanup in December 2026 made the code about 200 times faster, with bit-identical results:
one EM step of the demo takes 0.03 s instead of 5 to 6 s. A profile showed where the time went.
The same messages were computed once for every base, every message computed its matrix power
again, and a safety check rebuilt the list of all edges 160,000 times per step.
[docs/performance.md](docs/performance.md) has the measurements, the causes and how the results
were checked; `python benchmarks/e_step.py --profile` repeats the measurement.

## Repository layout

| Path | Content |
|---|---|
| `sem/__init__.py` | the public functions and classes of the package |
| `sem/model.py` | `SubstitutionModel`: states, substitution matrix, priors |
| `sem/tree.py` | the tree data structure, random trees, comparing trees, the repair into a binary tree |
| `sem/likelihood.py` | message passing and the log-likelihood |
| `sem/em.py` | structural EM: E-step, M-steps, main loop |
| `sem/simulate.py` | simulation of alignments along a tree |
| `sem/demo.py` | the demo above: simulation, comparison with the true tree, figure |
| `tests/` | the tests described above |
| `.github/workflows/ci.yml` | ruff and pytest on GitHub Actions, the actions pinned by commit SHA |
| `.github/dependabot.yml` | monthly update pull requests for the actions and the pinned Python packages |
| `benchmarks/e_step.py` | time and profile of one E-step, for this version and the one before the cleanup |
| `docs/` | figures for this README and [performance.md](docs/performance.md) |

## Assumptions and limits

- **Discrete time.** Branch lengths are whole numbers of steps of the substitution matrix.
- **Unrooted binary trees** with the leaves numbered `1` … `n`. `random_tree` draws only
  caterpillar trees, whose inner nodes form a path; up to 5 species every tree has this shape.
- **Pure Python and NumPy.** One EM step takes about 0.03 seconds for 5 species and 200 sites,
  1 second for 20 species and 200 sites, and 4 seconds for 20 species and 1000 sites. The code is
  meant to make the algorithm understandable; for real datasets use tools such as
  [IQ-TREE](https://iqtree.github.io/) or [RAxML-NG](https://github.com/amkozlov/raxml-ng).
- **Local search.** Like any EM method, structural EM can stop at a tree that is not the true
  one. In ten runs of the demo (`--seed 0` … `9`) it found the true topology six times. Three
  times it stopped at a tree with a lower log-likelihood than the true tree (a local optimum).
  Once (seed 4) its tree had a *higher* log-likelihood than the true tree: 200 sites are not
  always enough to tell the trees apart.

## Reference

Nir Friedman, Matan Ninio, Itsik Pe'er, Tal Pupko. A structural EM algorithm for
phylogenetic inference. *Journal of Computational Biology* 9(2):331–353, 2002.
[doi:10.1089/10665270252935494](https://doi.org/10.1089/10665270252935494)

## License

[MIT](LICENSE)
