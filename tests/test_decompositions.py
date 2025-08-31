import pytest
import numpy as np
from matlib.core import Matrix

def is_lower_triangular(matrix):
    """Checks if a matrix is lower triangular."""
    return np.allclose(matrix._data, np.tril(matrix._data))

def is_upper_triangular(matrix):
    """Checks if a matrix is upper triangular."""
    return np.allclose(matrix._data, np.triu(matrix._data))

@pytest.fixture
def matrix_4x4_a():
    """A 4x4 matrix for testing."""
    return Matrix([[2, 1, 1, 0],
                   [4, 3, 3, 1],
                   [8, 7, 9, 5],
                   [6, 7, 9, 8]])

@pytest.fixture
def matrix_3x3_pivot():
    """A 3x3 matrix that requires pivoting."""
    return Matrix([[1, 1, 1],
                   [4, 4, 2],
                   [2, 1, -1]])

class TestLUDecomposition:
    def test_eye_method(self):
        """Tests the Matrix.eye() class method."""
        I = Matrix.eye(4)
        assert I.shape == (4, 4)
        assert np.allclose(I._data, np.eye(4))

    def test_lu_decomposition_correctness(self, matrix_4x4_a):
        """Tests if PA = LU holds true."""
        A = matrix_4x4_a
        L, U, P, _ = A.lu_decomposition()

        PA = P @ A
        LU = L @ U

        assert PA.shape == LU.shape
        assert np.allclose(PA._data, LU._data)

    def test_lu_properties(self, matrix_4x4_a):
        """Tests the properties of L, U, and P matrices."""
        A = matrix_4x4_a
        L, U, P, _ = A.lu_decomposition()

        # L should be lower triangular with ones on the diagonal
        assert is_lower_triangular(L)
        assert np.allclose(np.diag(L._data), np.ones(A.rows))

        # U should be upper triangular
        assert is_upper_triangular(U)

    def test_lu_with_pivoting(self, matrix_3x3_pivot):
        """Tests LU decomposition on a matrix that requires row swaps."""
        A = matrix_3x3_pivot
        L, U, P, num_swaps = A.lu_decomposition()

        PA = P @ A
        LU = L @ U

        # Check correctness
        assert np.allclose(PA._data, LU._data)

        # Check properties
        assert is_lower_triangular(L)
        assert np.allclose(np.diag(L._data), np.ones(A.rows))
        assert is_upper_triangular(U)

        # Check that P is not an identity matrix, confirming a swap happened
        assert not np.allclose(P._data, np.eye(A.rows))

    def test_lu_non_square_error(self):
        """Tests that LU decomposition raises an error for non-square matrices."""
        A = Matrix.zeros(3, 4)
        with pytest.raises(ValueError):
            A.lu_decomposition()

    def test_determinant(self, matrix_4x4_a, matrix_3x3_pivot):
        """Tests the determinant calculation."""
        # Test case 1
        A1 = matrix_4x4_a
        det1 = A1.det()
        np_det1 = np.linalg.det(A1._data)
        assert np.isclose(det1, np_det1)

        # Test case 2
        A2 = matrix_3x3_pivot
        det2 = A2.det()
        np_det2 = np.linalg.det(A2._data)
        assert np.isclose(det2, np_det2)

    def test_inverse(self, matrix_4x4_a, matrix_3x3_pivot):
        """Tests the matrix inversion."""
        # Test case 1
        A1 = matrix_4x4_a
        A1_inv = A1.inv()
        I1 = Matrix.eye(A1.rows)
        # Check that A @ A_inv is the identity matrix
        assert np.allclose((A1 @ A1_inv)._data, I1._data)
        # Check against numpy's implementation
        assert np.allclose(A1_inv._data, np.linalg.inv(A1._data))

        # Test case 2
        A2 = matrix_3x3_pivot
        A2_inv = A2.inv()
        I2 = Matrix.eye(A2.rows)
        assert np.allclose((A2 @ A2_inv)._data, I2._data)
        assert np.allclose(A2_inv._data, np.linalg.inv(A2._data))


class TestEigenvalueComputations:
    def test_power_iteration(self):
        """
        Tests the power iteration method for finding the dominant eigenvalue.
        """
        # A simple symmetric matrix with known eigenvalues 3 and 1.
        A = Matrix([[2, -1], [-1, 2]])
        known_dominant_eigenvalue = 3.0

        eigenvalue, eigenvector = A.power_iteration()

        # Check the eigenvalue property: A @ v = lambda * v
        lhs = A @ eigenvector
        rhs = eigenvector * eigenvalue

        assert np.allclose(lhs._data, rhs._data)

        # Check if the found eigenvalue is close to the known dominant one
        assert np.isclose(eigenvalue, known_dominant_eigenvalue)

    def test_norm(self):
        """Tests the vector norm calculation."""
        v = Matrix([[3], [4]])
        # Expected L2 norm is sqrt(3^2 + 4^2) = 5
        assert np.isclose(v.norm(), 5.0)
