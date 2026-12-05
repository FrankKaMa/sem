import pathlib
import re

import pytest

import sem
from sem import demo
from tests.helpers import assert_bifurcating

README = pathlib.Path(__file__).resolve().parent.parent / "README.md"


def test_structural_em_recovers_the_true_tree():
    """The demo setting with 100 sites: from a random start tree to the true topology."""
    true_tree, initial_tree, estimated, alignment, history = demo.run(
        seed=0, nodes=8, sites=100, p_stay=0.97, steps=4, rho=0.3
    )

    assert demo.robinson_foulds(true_tree, initial_tree) > 0
    assert demo.robinson_foulds(true_tree, estimated) == 0
    assert_bifurcating(estimated, 8)
    assert [step for step, _, _ in history] == [0, 1, 2, 3, 4]
    # structural_em returns the best tree of all steps, not the last one
    best = max(log_likelihood for _, _, log_likelihood in history)
    assert sem.log_likelihood(alignment, estimated, demo.PRIORS) == pytest.approx(best)


def test_readme_example_runs(capsys):
    """The example in the section "Use it in your own code" runs as it is printed."""
    text = README.read_text(encoding="utf-8")
    example = re.search(r"## Use it in your own code.*?```python\n(.*?)```", text, re.S).group(1)
    exec(compile(example, str(README), "exec"), {})
    branches = [line for line in capsys.readouterr().out.splitlines() if line.startswith("( ")]
    assert len(branches) == 7  # print_edges: a tree with 8 nodes has 7 branches
