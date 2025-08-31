import pytest
import numpy as np
from matlib.core import Matrix

try:
    import cupy as cp
    # Try a simple operation to ensure the runtime is functional and the device is working.
    cp.array([1])
    GPU_AVAILABLE = True
except Exception:
    # This will catch ImportError if cupy is not installed, and any runtime
    # errors from CUDA if the driver is invalid or no device is found.
    GPU_AVAILABLE = False


# --- Test Fixtures ---

@pytest.fixture
def matrix_3x3_a():
    """Returns a 3x3 matrix instance."""
    return Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

@pytest.fixture
def matrix_3x3_b():
    """Returns another 3x3 matrix instance."""
    return Matrix([[9, 8, 7], [6, 5, 4], [3, 2, 1]])

@pytest.fixture
def matrix_3x2():
    """Returns a 3x2 matrix instance."""
    return Matrix([[1, 2], [3, 4], [5, 6]])

# --- Test Initialization and Properties ---

def test_matrix_initialization_from_list():
    data = [[1, 2], [3, 4]]
    m = Matrix(data)
    assert m.rows == 2
    assert m.cols == 2
    assert np.array_equal(m._data, np.array(data))

def test_matrix_initialization_from_numpy():
    data = np.array([[1, 2], [3, 4]])
    m = Matrix(data)
    assert m.shape == (2, 2)
    assert np.array_equal(m._data, data)

def test_matrix_initialization_from_matrix(matrix_3x3_a):
    m_copy = Matrix(matrix_3x3_a)
    assert m_copy.shape == matrix_3x3_a.shape
    assert np.allclose(m_copy._data, matrix_3x3_a._data)
    assert id(m_copy._data) != id(matrix_3x3_a._data) # Ensure it's a copy

def test_matrix_initialization_with_shape():
    m = Matrix(shape=(4, 5))
    assert m.shape == (4, 5)
    assert np.all(m._data == 0)

def test_initialization_error():
    with pytest.raises(ValueError):
        Matrix() # No data or shape
    with pytest.raises(ValueError):
        Matrix(data=[1, 2, 3]) # 1D data

# --- Test Creation Class Methods ---

def test_zeros():
    m = Matrix.zeros(3, 4)
    assert m.shape == (3, 4)
    assert np.all(m._data == 0)

def test_random_uniform():
    m = Matrix.random(2, 3, distribution='uniform')
    assert m.shape == (2, 3)
    assert np.all(m._data >= 0) and np.all(m._data < 1)

def test_random_normal():
    m = Matrix.random(2, 3, distribution='normal')
    assert m.shape == (2, 3)
    # It's hard to test for normality, but we can check shape
    assert m.shape == (2, 3)

def test_random_invalid_distribution():
    with pytest.raises(ValueError):
        Matrix.random(2, 3, distribution='invalid')

# --- Test Item Access ---

def test_getitem(matrix_3x3_a):
    assert matrix_3x3_a[1, 1] == 5
    assert np.array_equal(matrix_3x3_a[0, :], np.array([1, 2, 3]))

def test_setitem(matrix_3x3_a):
    matrix_3x3_a[1, 1] = 99
    assert matrix_3x3_a[1, 1] == 99

# --- Test Arithmetic Operations ---

def test_addition(matrix_3x3_a, matrix_3x3_b):
    result = matrix_3x3_a + matrix_3x3_b
    expected = Matrix([[10, 10, 10], [10, 10, 10], [10, 10, 10]])
    assert np.allclose(result._data, expected._data)

def test_addition_inplace(matrix_3x3_a, matrix_3x3_b):
    matrix_3x3_a += matrix_3x3_b
    expected = Matrix([[10, 10, 10], [10, 10, 10], [10, 10, 10]])
    assert np.allclose(matrix_3x3_a._data, expected._data)

def test_subtraction(matrix_3x3_a, matrix_3x3_b):
    result = matrix_3x3_a - matrix_3x3_b
    expected = Matrix([[-8, -6, -4], [-2, 0, 2], [4, 6, 8]])
    assert np.allclose(result._data, expected._data)

def test_subtraction_inplace(matrix_3x3_a, matrix_3x3_b):
    matrix_3x3_a -= matrix_3x3_b
    expected = Matrix([[-8, -6, -4], [-2, 0, 2], [4, 6, 8]])
    assert np.allclose(matrix_3x3_a._data, expected._data)

def test_arithmetic_dimension_mismatch(matrix_3x3_a, matrix_3x2):
    with pytest.raises(ValueError):
        matrix_3x3_a + matrix_3x2
    with pytest.raises(ValueError):
        matrix_3x3_a - matrix_3x2

# --- Test Multiplication Operations ---

def test_scalar_multiplication(matrix_3x3_a):
    result = matrix_3x3_a * 2
    expected = Matrix([[2, 4, 6], [8, 10, 12], [14, 16, 18]])
    assert np.allclose(result._data, expected._data)

def test_scalar_multiplication_right(matrix_3x3_a):
    result = 2 * matrix_3x3_a
    expected = Matrix([[2, 4, 6], [8, 10, 12], [14, 16, 18]])
    assert np.allclose(result._data, expected._data)

def test_elementwise_multiplication(matrix_3x3_a, matrix_3x3_b):
    result = matrix_3x3_a * matrix_3x3_b
    expected_data = matrix_3x3_a._data * matrix_3x3_b._data
    assert np.allclose(result._data, expected_data)

def test_matrix_multiplication(matrix_3x3_a, matrix_3x2):
    # 3x3 @ 3x2 -> 3x2
    result = matrix_3x3_a @ matrix_3x2
    expected_data = np.array([[22, 28], [49, 64], [76, 100]])
    assert result.shape == (3, 2)
    assert np.allclose(result._data, expected_data)

def test_matrix_multiplication_numpy_comparison():
    A_data = np.random.rand(10, 15)
    B_data = np.random.rand(15, 8)
    A = Matrix(A_data)
    B = Matrix(B_data)

    result_matlib = A @ B
    result_numpy = A_data @ B_data

    assert result_matlib.shape == (10, 8)
    assert np.allclose(result_matlib._data, result_numpy)

def test_matmul_dimension_mismatch(matrix_3x3_a, matrix_3x3_b):
    B_wrong_dim = Matrix.zeros(2, 3) # Should be 3xN
    with pytest.raises(ValueError):
        matrix_3x3_a @ B_wrong_dim

@pytest.mark.parametrize("rows_a, cols_a, rows_b, cols_b", [
    (2, 2, 2, 2),
    (3, 5, 5, 4),
    (7, 8, 8, 9),
    (32, 32, 32, 32), # Below threshold
    (65, 65, 65, 65), # Above threshold
    (70, 80, 80, 90), # Non-power-of-2, above threshold
])
def test_strassen_multiplication_correctness(rows_a, cols_a, rows_b, cols_b):
    """
    Tests Strassen's algorithm implementation for various matrix sizes.
    This implicitly tests padding and unpadding logic.
    """
    np.random.seed(42)
    A_data = np.random.rand(rows_a, cols_a)
    B_data = np.random.rand(rows_b, cols_b)

    A = Matrix(A_data)
    B = Matrix(B_data)

    # Use the overloaded @ operator, which should dispatch to Strassen's
    result_matlib = A @ B
    result_numpy = A_data @ B_data

    assert result_matlib.shape == (rows_a, cols_b)
    assert np.allclose(result_matlib._data, result_numpy, atol=1e-8)

def test_numba_multiplication_correctness():
    """
    Tests the Numba-accelerated multiplication for correctness.
    """
    A = Matrix.random(50, 60, device='cpu')
    B = Matrix.random(60, 70, device='cpu')

    result_matlib = A.numba_multiply(B)
    result_numpy = A._data @ B._data

    assert result_matlib.shape == (50, 70)
    assert np.allclose(result_matlib._data, result_numpy)


class TestMatrixProperties:
    def test_transpose_cpu(self):
        """Tests the transpose property on a CPU matrix."""
        A = Matrix([[1, 2, 3], [4, 5, 6]], device='cpu')
        AT = A.T

        assert AT.shape == (3, 2)
        assert AT.device == 'cpu'
        expected_data = np.array([[1, 4], [2, 5], [3, 6]])
        assert np.array_equal(AT._data, expected_data)

    @pytest.mark.skipif(not GPU_AVAILABLE, reason="CuPy not installed or no GPU available")
    def test_transpose_gpu(self):
        """Tests the transpose property on a GPU matrix."""
        A = Matrix([[1, 2, 3], [4, 5, 6]], device='gpu')
        AT = A.T

        assert AT.shape == (3, 2)
        assert AT.device == 'gpu'
        expected_data = np.array([[1, 4], [2, 5], [3, 6]])
        assert np.array_equal(AT.to_cpu()._data, expected_data)


@pytest.mark.skipif(not GPU_AVAILABLE, reason="CuPy not installed or no GPU available")
class TestGPUOperations:
    def test_creation_on_gpu(self):
        """Tests creating a matrix directly on the GPU."""
        A = Matrix([[1, 2], [3, 4]], device='gpu')
        assert A.device == 'gpu'
        assert isinstance(A._data, cp.ndarray)

    def test_to_gpu_and_to_cpu(self):
        """Tests moving data between CPU and GPU."""
        # CPU to GPU
        A_cpu = Matrix.random(10, 10, device='cpu')
        assert A_cpu.device == 'cpu'
        A_gpu = A_cpu.to_gpu()
        assert A_gpu.device == 'gpu'
        assert isinstance(A_gpu._data, cp.ndarray)
        assert np.allclose(A_cpu._data, A_gpu.get_data_as_numpy())

        # GPU to CPU
        B_cpu = A_gpu.to_cpu()
        assert B_cpu.device == 'cpu'
        assert isinstance(B_cpu._data, np.ndarray)
        assert np.allclose(A_gpu.get_data_as_numpy(), B_cpu._data)

    def test_gpu_arithmetic(self):
        """Tests element-wise arithmetic on the GPU."""
        A_gpu = Matrix.random(5, 5, device='gpu')
        B_gpu = Matrix.random(5, 5, device='gpu')

        # Addition
        C_gpu = A_gpu + B_gpu
        assert C_gpu.device == 'gpu'
        assert np.allclose(C_gpu.get_data_as_numpy(), A_gpu.get_data_as_numpy() + B_gpu.get_data_as_numpy())

        # Subtraction
        D_gpu = A_gpu - B_gpu
        assert D_gpu.device == 'gpu'
        assert np.allclose(D_gpu.get_data_as_numpy(), A_gpu.get_data_as_numpy() - B_gpu.get_data_as_numpy())

    def test_gpu_matmul(self):
        """Tests matrix multiplication on the GPU."""
        A_cpu = Matrix.random(32, 64)
        B_cpu = Matrix.random(64, 48)

        A_gpu = A_cpu.to_gpu()
        B_gpu = B_cpu.to_gpu()

        C_gpu = A_gpu @ B_gpu
        C_cpu_expected = A_cpu @ B_cpu

        assert C_gpu.device == 'gpu'
        assert np.allclose(C_gpu.get_data_as_numpy(), C_cpu_expected._data)

    def test_mixed_device_error(self):
        """Tests that operations between different devices raise an error."""
        A_cpu = Matrix.random(10, 10, device='cpu')
        B_gpu = Matrix.random(10, 10, device='gpu')

        with pytest.raises(TypeError):
            _ = A_cpu + B_gpu
        with pytest.raises(TypeError):
            _ = A_cpu @ B_gpu

@pytest.mark.parametrize("rows_a, cols_a, rows_b, cols_b, block_size", [
    (50, 60, 60, 70, 32),
    (128, 100, 100, 150, 64),
    (99, 88, 88, 77, 33), # Odd shapes and block size
])
def test_block_parallel_multiplication_correctness(rows_a, cols_a, rows_b, cols_b, block_size):
    """
    Tests the block-wise parallel multiplication implementation for correctness.
    """
    np.random.seed(42)
    A_data = np.random.rand(rows_a, cols_a)
    B_data = np.random.rand(rows_b, cols_b)

    A = Matrix(A_data)
    B = Matrix(B_data)

    result_matlib = A.block_multiply_parallel(B, block_size=block_size, num_workers=4)
    result_numpy = A_data @ B_data

    assert result_matlib.shape == (rows_a, cols_b)
    assert np.allclose(result_matlib._data, result_numpy, atol=1e-8)

@pytest.mark.parametrize("rows_a, cols_a, rows_b, cols_b", [
    (50, 60, 60, 70),
    (128, 100, 100, 150),
    (99, 88, 88, 77), # Odd shapes
])
def test_parallel_multiplication_correctness(rows_a, cols_a, rows_b, cols_b):
    """
    Tests the parallel multiplication implementation for correctness.
    """
    # It's important to set a seed for reproducibility
    np.random.seed(42)
    A_data = np.random.rand(rows_a, cols_a)
    B_data = np.random.rand(rows_b, cols_b)

    A = Matrix(A_data)
    B = Matrix(B_data)

    # Test with a specific number of workers (e.g., 4)
    result_matlib = A.parallel_multiply(B, num_workers=4)
    result_numpy = A_data @ B_data

    assert result_matlib.shape == (rows_a, cols_b)
    assert np.allclose(result_matlib._data, result_numpy, atol=1e-8)

@pytest.mark.parametrize("rows_a, cols_a, rows_b, cols_b, block_size", [
    (10, 10, 10, 10, 4),
    (32, 32, 32, 32, 16),
    (50, 60, 60, 70, 32), # Rectangular matrices
    (128, 128, 128, 128, 64),
    (100, 100, 100, 100, 33), # Odd block size
])
def test_block_multiplication_correctness(rows_a, cols_a, rows_b, cols_b, block_size):
    """
    Tests the block multiplication implementation for correctness.
    """
    np.random.seed(42)
    A_data = np.random.rand(rows_a, cols_a)
    B_data = np.random.rand(rows_b, cols_b)

    A = Matrix(A_data)
    B = Matrix(B_data)

    result_matlib = A.block_multiply(B, block_size=block_size)
    result_numpy = A_data @ B_data

    assert result_matlib.shape == (rows_a, cols_b)
    assert np.allclose(result_matlib._data, result_numpy, atol=1e-8)
