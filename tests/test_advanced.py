import pytest
import numpy as np
from scipy.linalg import expm as scipy_expm
from matlib.core import Matrix

# It's better to have this check self-contained in any file that needs it.
try:
    import cupy as cp
    cp.array([1])
    GPU_AVAILABLE = True
except Exception:
    GPU_AVAILABLE = False

class TestAdvancedFunctions:
    def test_expm(self):
        """
        Tests the matrix exponential function.
        """
        # Create a simple square matrix
        A_data = np.array([[1, 2], [3, 4]])
        A = Matrix(A_data)

        # Calculate with our method
        A_expm = A.expm()

        # Calculate with scipy directly for comparison
        expected_expm = scipy_expm(A_data)

        assert isinstance(A_expm, Matrix)
        assert A_expm.shape == A.shape
        assert np.allclose(A_expm._data, expected_expm)

    def test_expm_non_square_error(self):
        """Tests that expm raises an error for non-square matrices."""
        A = Matrix.zeros(3, 4)
        with pytest.raises(ValueError):
            A.expm()

    def test_expm_gpu_error(self):
        """Tests that expm raises an error for GPU matrices."""
        # This test should only run if a GPU is available
        if not GPU_AVAILABLE:
            pytest.skip("Skipping GPU test as no GPU is available.")

        A = Matrix.zeros(3, 3, device='gpu')
        with pytest.raises(TypeError):
            A.expm()
