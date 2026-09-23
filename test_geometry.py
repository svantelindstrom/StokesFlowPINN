import pytest
import numpy as np
from maskvalidity import validate_mask

def test_valid_mask():
    mask = np.ones((5,5),dtype=int)
    mask[2,2] = 0

    assert validate_mask(mask) == True

def test_fluid_only():
    mask = np.ones((5,5),dtype=int)

    assert validate_mask(mask) == False

def test_no_fluid():
    mask = np.zeros((5,5),dtype=int)

    assert validate_mask(mask) == False

def test_blocked_path():
    mask = np.ones((5,5),dtype=int)

    mask[:,2] = 0

    assert validate_mask(mask) == False

def test_diagonal_block():
    mask = np.ones((5,5),dtype=int)

    mask[:3,2] =0
    mask[3:,3] = 0

    assert validate_mask(mask) == False