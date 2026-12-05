import pathlib
import re

import pytest

import sem
from sem import demo
from tests.helpers import assert_bifurcating

README = pathlib.Path(__file__).resolve().parent.parent / "README.md"


def test_structural_em_recovers_the_true_tree():
    """The demo setting with 100 sites: from a random start tree to the true topology."""
    true_tree, initial_tree, estimated, alignment, history, model = demo.run(
        seed=0, nodes=8, sites=100, p_stay=0.97, steps=4, rho=0.3
    )

    assert sem.robinson_foulds(true_tree, initial_tree) > 0
    assert sem.robinson_foulds(true_tree, estimated) == 0
    assert_bifurcating(estimated, 8)
    assert [step for step, _, _ in history] == [0, 1, 2, 3, 4]
    # structural_em returns the best tree of all steps, not the last one
    best = max(log_likelihood for _, _, log_likelihood in history)
    assert sem.log_likelihood(alignment, estimated, model) == pytest.approx(best)


def test_structural_em_leaves_the_start_tree_alone_and_prints_nothing(f81, capsys):
    start = sem.random_tree(8)
    edges = [(a, b, start.branch_length(a, b)) for a, b in start.edges()]
    alignment = sem.simulate_alignment(sem.random_tree(8), 30, f81)

    sem.structural_em(alignment, start, f81, steps=2)

    assert [(a, b, start.branch_length(a, b)) for a, b in start.edges()] == edges
    assert capsys.readouterr().out == ""


def test_readme_example_runs(capsys):
    """The example in the section "Use it in your own code" runs as it is printed."""
    text = README.read_text(encoding="utf-8")
    example = re.search(r"## Use it in your own code.*?```python\n(.*?)```", text, re.S).group(1)
    exec(compile(example, str(README), "exec"), {})
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert re.fullmatch(r"\(.*\); -\d+\.\d+", lines[0])  # Newick string and log-likelihood
    assert re.fullmatch(r"Robinson-Foulds distance to the true tree: \d+", lines[1])
