# Performance: 200 times faster, bit-identical results

The cleanup in December 2026 made structural EM about 200 times faster. The algorithm did not
change, and neither did a single result: the code only stopped repeating work.

| Demo setting (5 species, 200 sites) | Before | After |
|---|---|---|
| One E-step | 5.3 s | 0.03 s |
| Whole demo (6 EM steps) | about 40 s | 0.4 s |
| Test suite | 24 s | 0.5 s |

Measured with Python 3.14 and NumPy 2.5. Before: commit `056b4d8`, after: `3045e54`.

## Where the time went

A profile of one E-step (`python benchmarks/e_step.py --profile`) shows that almost all of the
time went into work that had already been done:

| One E-step | Before | After |
|---|---|---|
| Function calls | 20.8 million | 65,000 |
| Messages computed | 272,000 | 6,600 |
| Matrix powers *P*<sup>*t*</sup> computed | 278,400 | 2, then reused |
| Edge checks that built the full list of edges | 160,000 | 0 |

Three causes explain nearly all of it:

1. **Every base was computed on its own.** The message *u*<sub>i→j</sub>(*a*) was a function of
   one base *a*. Internally it computed the vector for all four bases and kept one entry, so
   all four bases cost four full computations, and 16 where two such loops were nested.
   **Fix:** the functions return the vector for all bases at once (`subtree_likelihoods`,
   `message` in `sem/likelihood.py`). That alone means 41 times fewer messages.
2. **The same matrix power was computed again and again.** Every message computed *P*<sup>*t*</sup>
   for its branch length anew: 278,400 times per E-step, for only a handful of different
   branch lengths. Under the profiler this was about a third of the time.
   **Fix:** `SubstitutionModel.transition_matrix(t)` computes each power once and keeps it.
3. **A safety check rebuilt the tree's edge list.** Every message first checked that its edge
   exists. The graph class could not look an edge up directly, so `has_edge` assembled the list
   of all edges and searched it, 160,000 times per E-step. That was about 40 % of the time.
   **Fix:** the graph keeps the neighbors of each node in a dictionary keyed by name, so
   `has_edge` is a single lookup.

## How it came about

The original code from 2016 followed the notation of the paper closely: one function per
formula, evaluated for one base at a time. That is the natural first step when translating a
paper into code, and it made the repetitions above part of the design. Back then each message
was even computed with a table of 4<sup>*k*</sup> rows for *k* inner nodes, so the effort grew
exponentially with the size of the tree.

In November 2026 that table was replaced by Felsenstein's pruning algorithm, whose effort grows
only linearly with the size of the tree; this made the code 6 to 16 times faster. The interface
per base, the edge check and the matrix powers stayed. The December cleanup removed them.

## How the results were checked

The cleanup had to change the speed and nothing else. Before it, 18 runs of structural EM with
8, 10 and 12 nodes and different seeds were saved. After it, the same runs gave the same true and
estimated trees, the same simulated DNA, the same printed output apart from the timings, and bit-identical
log-likelihoods. The figures in the README are pixel-identical.

The results can be bit-identical because every single number is still computed with the same
operations in the same order. Only the repetitions are gone. The tests also compare the code
with independent brute-force calculations (see the README).

## What it costs now

| Species | Sites | One EM step |
|---|---|---|
| 5 | 200 | 0.03 s |
| 10 | 200 | 0.2 s |
| 20 | 200 | 0.9 s |
| 20 | 1000 | 4.4 s |

There is room for more: the code still loops over the sites in Python and computes some
messages more than once. Processing all sites at once with NumPy would help most for long
alignments. The results would then agree up to rounding instead of bit for bit.

## Reproduce the measurement

From the repository root, after `pip install -e .`:

```bash
python benchmarks/e_step.py --profile                    # this version

git worktree add ../sem-056b4d8 056b4d8                  # the version before the cleanup
PYTHONPATH=../sem-056b4d8 python benchmarks/e_step.py --profile
git worktree remove ../sem-056b4d8
```
