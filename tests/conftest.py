import random

import numpy as np
import pytest

import sem
from tests.helpers import PRIORS, STATES, f81_matrix


@pytest.fixture(autouse=True)
def seed():
    """Every run of a test draws the same random trees and alignments."""
    random.seed(0)
    np.random.seed(0)


@pytest.fixture
def f81():
    """The F81 model with mu = 0.1 (see helpers.f81_matrix)."""
    return sem.SubstitutionModel(STATES, f81_matrix(0.1), PRIORS)
