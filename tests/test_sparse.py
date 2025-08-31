import pytest
import numpy as np
from matlib.core import Matrix
from matlib.sparse import SparseMatrix

@pytest.fixture
def dense_matrix_sparse_data():
    """A mostly-zero dense matrix fixture."""
    data = np.array([
        [1, 0, 0, 0, 2],
        [0, 0, 3, 0, 0],
        [0, 0, 0, 0, 0],
        [4, 5, 0, 6, 0]
    ])
    return Matrix(data)

@pytest.fixture
def sparse_matrix(dense_matrix_sparse_data):
    """A SparseMatrix fixture, created from the dense one."""
    return SparseMatrix(dense_matrix_sparse_data)

class TestSparseMatrix:
    def test_initialization_from_dense(self, dense_matrix_sparse_data, sparse_matrix):
        """Tests initialization from a dense Matrix and its properties."""
        assert sparse_matrix.shape == (4, 5)
        # There are 6 non-zero elements in the fixture
        assert sparse_matrix.nnz == 6

    def test_to_dense(self, dense_matrix_sparse_data, sparse_matrix):
        """Tests conversion from sparse back to dense."""
        reconstructed_dense = sparse_matrix.to_dense()
        assert isinstance(reconstructed_dense, Matrix)
        assert np.array_equal(reconstructed_dense._data, dense_matrix_sparse_data._data)

    def test_repr(self, sparse_matrix):
        """Tests the string representation."""
        assert repr(sparse_matrix) == "<SparseMatrix shape=(4, 5) nnz=6>"

    def test_sparse_dense_matmul(self, sparse_matrix):
        """Tests Sparse @ Dense multiplication."""
        # Create a dense matrix to multiply with
        dense_B = Matrix.random(5, 3) # Shape (5, 3)

        # Calculate expected result using dense multiplication
        dense_A = sparse_matrix.to_dense()
        expected_result = dense_A @ dense_B

        # Perform sparse @ dense multiplication
        actual_result = sparse_matrix @ dense_B

        assert isinstance(actual_result, Matrix)
        assert actual_result.shape == (4, 3)
        assert np.allclose(actual_result._data, expected_result._data)

    def test_dense_sparse_matmul(self, sparse_matrix):
        """Tests Dense @ Sparse multiplication."""
        # Create a dense matrix to multiply with
        dense_A = Matrix.random(2, 4) # Shape (2, 4)

        # Calculate expected result using dense multiplication
        dense_B = sparse_matrix.to_dense()
        expected_result = dense_A @ dense_B

        # Perform dense @ sparse multiplication
        actual_result = dense_A @ sparse_matrix

        assert isinstance(actual_result, Matrix)
        assert actual_result.shape == (2, 5)
        assert np.allclose(actual_result._data, expected_result._data)

    def test_matmul_dimension_mismatch(self, sparse_matrix):
        """Tests that incompatible dimensions raise an error."""
        dense_B = Matrix.random(99, 99) # Incompatible shape
        with pytest.raises(ValueError):
            _ = sparse_matrix @ dense_B
