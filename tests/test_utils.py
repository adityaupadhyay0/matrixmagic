import pytest
import numpy as np
from matlib import utils

class TestSolvers:
    def test_forward_substitution(self):
        """
        Tests the forward substitution solver.
        Solves Ly = b.
        """
        L = np.array([[1, 0, 0],
                      [2, 1, 0],
                      [3, 4, 1]])
        b = np.array([1, 6, 19])

        # Expected solution for y is [1, 4, 0]
        expected_y = np.array([1, 4, 0])

        y = utils.forward_substitution(L, b)

        assert np.allclose(y, expected_y)

    def test_back_substitution(self):
        """
        Tests the back substitution solver.
        Solves Ux = y.
        """
        U = np.array([[1, 2, 3],
                      [0, 4, 5],
                      [0, 0, 6]])
        y = np.array([14, 26, 30])

        # Expected solution for x is [-1.5, 0.25, 5.0]
        expected_x = np.array([-1.5, 0.25, 5.0])

        x = utils.back_substitution(U, y)

        assert np.allclose(x, expected_x)
