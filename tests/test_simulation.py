import pytest

import sem
from tests.helpers import PRIORS, STATES


def test_alignment_has_one_sequence_per_species(f81):
    alignment = sem.simulate_alignment(sem.random_tree(8), 30, f81)
    assert sorted(alignment, key=int) == ["1", "2", "3", "4", "5"]
    for sequence in alignment.values():
        assert len(sequence) == 30
        assert set(sequence) <= set(STATES)


def test_without_substitutions_all_species_inherit_the_same_sequence():
    model = sem.SubstitutionModel(STATES, [[1.0 if a == b else 0.0 for b in range(4)] for a in range(4)], PRIORS)
    alignment = sem.simulate_alignment(sem.random_tree(8), 50, model)
    assert len(set(alignment.values())) == 1


def test_base_frequencies_follow_the_priors(f81):
    """The priors are the stationary distribution of the F81 model, so every leaf keeps them."""
    sites = 3000
    alignment = sem.simulate_alignment(sem.random_tree(8), sites, f81)
    for sequence in alignment.values():
        for base in STATES:
            assert sequence.count(base) / sites == pytest.approx(PRIORS[base], abs=0.03)
