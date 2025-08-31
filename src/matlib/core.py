import numpy as np
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False
from . import utils
from numba import jit
from scipy.linalg import expm as scipy_expm

@jit(nopython=True, cache=True)
def _numba_matmul(A, B):
    """
    A Numba JIT-compiled function for naive matrix multiplication.
    """
    if A.shape[1] != B.shape[0]:
        # Numba doesn't support raising ValueError with formatted strings easily.
        # The check should be done before calling this function.
        raise ValueError("Incompatible shapes for multiplication")

    rows_A, cols_A = A.shape
    rows_B, cols_B = B.shape

    C = np.zeros((rows_A, cols_B), dtype=A.dtype)

    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                C[i, j] += A[i, k] * B[k, j]
    return C


def _strassen_multiply_recursive(A, B, threshold=64):
    """
    Recursive implementation of Strassen's algorithm.
    Assumes A and B are square matrices with dimensions that are a power of 2.
    """
    if A.rows <= threshold:
        return A.naive_multiply(B)

    # 1. Split matrices into quadrants
    A11_data, A12_data, A21_data, A22_data = utils.split_array(A._data)
    B11_data, B12_data, B21_data, B22_data = utils.split_array(B._data)

    A11, A12, A21, A22 = Matrix(A11_data), Matrix(A12_data), Matrix(A21_data), Matrix(A22_data)
    B11, B12, B21, B22 = Matrix(B11_data), Matrix(B12_data), Matrix(B21_data), Matrix(B22_data)

    # 2. Compute the 7 products recursively
    P1 = _strassen_multiply_recursive(A11 + A22, B11 + B22, threshold)
    P2 = _strassen_multiply_recursive(A21 + A22, B11, threshold)
    P3 = _strassen_multiply_recursive(A11, B12 - B22, threshold)
    P4 = _strassen_multiply_recursive(A22, B21 - B11, threshold)
    P5 = _strassen_multiply_recursive(A11 + A12, B22, threshold)
    P6 = _strassen_multiply_recursive(A21 - A11, B11 + B12, threshold)
    P7 = _strassen_multiply_recursive(A12 - A22, B21 + B22, threshold)

    # 3. Combine the products to form the result quadrants
    C11 = P1 + P4 - P5 + P7
    C12 = P3 + P5
    C21 = P2 + P4
    C22 = P1 - P2 + P3 + P6

    # 4. Combine result quadrants into a single matrix
    n = A.rows
    mid = n // 2
    C = Matrix.zeros(n, n)
    C[0:mid, 0:mid] = C11._data
    C[0:mid, mid:n] = C12._data
    C[mid:n, 0:mid] = C21._data
    C[mid:n, mid:n] = C22._data

    return C


class Matrix:
    """
    A simple Matrix class for high-performance numerical computing.
    """
    def __init__(self, data=None, shape=None, dtype=np.float64, device='cpu'):
        """
        Initializes a Matrix on a specified device.

        Args:
            data: A list of lists, a numpy/cupy array, or another Matrix.
            shape (tuple): The shape of the matrix (rows, cols). Required if data is None.
            dtype: The data type of the matrix elements.
            device (str): The device to store the matrix on ('cpu' or 'gpu').
        """
        if device == 'gpu' and not GPU_AVAILABLE:
            raise RuntimeError("GPU (CuPy) not available. Cannot create matrix on 'gpu' device.")

        xp = cp if device == 'gpu' else np

        if data is not None:
            if isinstance(data, Matrix):
                # If the source matrix is on a different device, we handle the conversion.
                if data.device != device:
                    self._data = xp.asarray(data.get_data_as_numpy(), dtype=dtype)
                else:
                    self._data = xp.array(data._data, dtype=dtype)
            else:
                # If data is from numpy/cupy, convert if necessary
                if isinstance(data, (np.ndarray, cp.ndarray if GPU_AVAILABLE else np.ndarray)):
                     self._data = xp.asarray(data, dtype=dtype)
                else: # Assume list of lists
                     self._data = xp.array(data, dtype=dtype)

            if self._data.ndim != 2:
                raise ValueError("Input data must be 2-dimensional.")

        elif shape is not None:
            if not isinstance(shape, tuple) or len(shape) != 2:
                raise ValueError("Shape must be a tuple of (rows, cols).")
            self._data = xp.zeros(shape, dtype=dtype)
        else:
            raise ValueError("Either data or shape must be provided.")

    @property
    def device(self):
        """Returns the device the matrix data is stored on ('cpu' or 'gpu')."""
        if GPU_AVAILABLE and isinstance(self._data, cp.ndarray):
            return 'gpu'
        return 'cpu'

    @property
    def shape(self):
        """Returns the shape of the matrix as a tuple (rows, cols)."""
        return self._data.shape

    @property
    def T(self):
        """Returns the transpose of the matrix."""
        return Matrix(self._data.T, device=self.device)

    @property
    def rows(self):
        """Returns the number of rows in the matrix."""
        return self._data.shape[0]

    @property
    def cols(self):
        """Returns the number of columns in the matrix."""
        return self._data.shape[1]

    @classmethod
    def zeros(cls, rows, cols, dtype=np.float64, device='cpu'):
        """Creates a matrix of zeros."""
        return cls(shape=(rows, cols), dtype=dtype, device=device)

    @classmethod
    def random(cls, rows, cols, distribution='uniform', dtype=np.float64, device='cpu'):
        """
        Creates a matrix with random values.

        Args:
            rows (int): Number of rows.
            cols (int): Number of columns.
            distribution (str): The random distribution ('uniform' or 'normal').
            dtype: The data type.
        """
        xp = cp if device == 'gpu' and GPU_AVAILABLE else np
        if distribution == 'uniform':
            data = xp.random.rand(rows, cols)
        elif distribution == 'normal':
            data = xp.random.randn(rows, cols)
        else:
            raise ValueError(f"Unknown distribution: {distribution}")
        return cls(data=data, dtype=dtype, device=device)

    @classmethod
    def eye(cls, size, dtype=np.float64, device='cpu'):
        """Creates an identity matrix of a given size."""
        xp = cp if device == 'gpu' and GPU_AVAILABLE else np
        return cls(data=xp.eye(size, dtype=dtype), device=device)

    def __getitem__(self, key):
        """Gets an element or slice from the matrix."""
        return self._data[key]

    def __setitem__(self, key, value):
        """Sets an element or slice in the matrix."""
        self._data[key] = value

    def __repr__(self):
        """Returns a string representation of the matrix."""
        return f"Matrix({self._data}, device='{self.device}')"

    def get_data_as_numpy(self):
        """Returns the matrix data as a NumPy array, regardless of its current device."""
        if self.device == 'gpu':
            return self._data.get()
        return self._data

    def to_gpu(self):
        """Returns a new Matrix instance with the data moved to the GPU."""
        if not GPU_AVAILABLE:
            raise RuntimeError("GPU (CuPy) not available.")
        if self.device == 'gpu':
            return self.copy()
        return Matrix(self._data, device='gpu')

    def to_cpu(self):
        """Returns a new Matrix instance with the data moved to the CPU."""
        if self.device == 'cpu':
            return self.copy()
        return Matrix(self._data.get(), device='cpu')

    def copy(self):
        """Returns a deep copy of the matrix."""
        return Matrix(data=self._data.copy())

    def __add__(self, other):
        """Performs element-wise addition."""
        if self.shape != other.shape:
            raise ValueError("Matrices must have the same dimensions for addition.")
        if self.device != other.device:
            raise TypeError(f"Cannot add matrices on different devices: '{self.device}' and '{other.device}'")
        return Matrix(self._data + other._data, device=self.device)

    def __sub__(self, other):
        """Performs element-wise subtraction."""
        if self.shape != other.shape:
            raise ValueError("Matrices must have the same dimensions for subtraction.")
        if self.device != other.device:
            raise TypeError(f"Cannot subtract matrices on different devices: '{self.device}' and '{other.device}'")
        return Matrix(self._data - other._data, device=self.device)

    def __mul__(self, other):
        """Performs element-wise (Hadamard) product or scalar multiplication."""
        if isinstance(other, (int, float)):
            return Matrix(self._data * other, device=self.device)
        elif isinstance(other, Matrix):
            if self.shape != other.shape:
                raise ValueError("Matrices must have the same dimensions for element-wise multiplication.")
            if self.device != other.device:
                raise TypeError(f"Cannot multiply matrices on different devices: '{self.device}' and '{other.device}'")
            return Matrix(self._data * other._data, device=self.device)
        else:
            return NotImplemented

    def __rmul__(self, other):
        """Handles scalar multiplication from the right."""
        return self.__mul__(other)

    def __iadd__(self, other):
        """Performs in-place addition."""
        if self.shape != other.shape:
            raise ValueError("Matrices must have the same dimensions for addition.")
        self._data += other._data
        return self

    def __isub__(self, other):
        """Performs in-place subtraction."""
        if self.shape != other.shape:
            raise ValueError("Matrices must have the same dimensions for subtraction.")
        self._data -= other._data
        return self

    def naive_multiply(self, other):
        """
        Performs naive matrix multiplication (O(n^3)).
        This is for educational purposes and is not performant.
        """
        if self.cols != other.rows:
            raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}")

        result = Matrix.zeros(self.rows, other.cols)
        for i in range(self.rows):
            for j in range(other.cols):
                for k in range(self.cols): # or other.rows
                    result[i, j] += self[i, k] * other[k, j]
        return result

    def strassen_multiply(self, other, threshold=64):
        """
        Performs matrix multiplication using Strassen's algorithm.
        """
        if self.cols != other.rows:
            raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}")

        A_padded_data = utils.pad_array(self._data)
        B_padded_data = utils.pad_array(other._data)

        # Perform multiplication
        C_padded = _strassen_multiply_recursive(Matrix(A_padded_data), Matrix(B_padded_data), threshold)

        # Unpad the result to the original target size
        result_shape = (self.rows, other.cols)
        result_data = utils.unpad_array(C_padded._data, result_shape)

        return Matrix(result_data)

    def __matmul__(self, other):
        """Performs matrix multiplication using the @ operator."""
        from .sparse import SparseMatrix

        if isinstance(other, SparseMatrix):
            # Dense @ Sparse -> convert sparse to dense and perform dense @ dense
            return self @ other.to_dense()

        if self.device != other.device:
            raise TypeError(f"Cannot multiply matrices on different devices: '{self.device}' and '{other.device}'")

        if self.device == 'gpu':
            # Use CuPy for GPU @ GPU multiplication
            return Matrix(self._data @ other._data, device='gpu')

        # --- CPU-based multiplication logic ---
        # For very small matrices, naive is often faster.
        # Strassen's algorithm is beneficial for larger matrices.
        if min(self.shape) < 64 and min(other.shape) < 64:
             return self.naive_multiply(other)
        return self.strassen_multiply(other)

    def block_multiply(self, other, block_size=64):
        """
        Performs cache-friendly blocked matrix multiplication.
        """
        if self.cols != other.rows:
            raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}")

        result = Matrix.zeros(self.rows, other.cols)

        for i_block in range(0, self.rows, block_size):
            for j_block in range(0, other.cols, block_size):
                for k_block in range(0, self.cols, block_size):

                    # Define the boundaries of the blocks
                    i_start, i_end = i_block, min(i_block + block_size, self.rows)
                    j_start, j_end = j_block, min(j_block + block_size, other.cols)
                    k_start, k_end = k_block, min(k_block + block_size, self.cols)

                    # Get blocks as numpy arrays for efficient inner loop
                    A_block = self._data[i_start:i_end, k_start:k_end]
                    B_block = other._data[k_start:k_end, j_start:j_end]

                    # Perform naive multiplication on the blocks
                    # and add to the corresponding block in the result matrix
                    if A_block.shape[1] == B_block.shape[0]: # Ensure blocks are compatible
                        result._data[i_start:i_end, j_start:j_end] += A_block @ B_block

        return result

    def parallel_multiply(self, other, num_workers=None):
        """
        Performs parallel matrix multiplication using multiprocessing.
        """
        if self.cols != other.rows:
            raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}")

        # Late import to avoid circular dependency issues at module load time
        from . import parallel

        result_data = parallel.multiply(self._data, other._data, num_workers)
        return Matrix(result_data)

    def block_multiply_parallel(self, other, block_size=64, num_workers=None):
        """
        Performs block-wise parallel matrix multiplication using multiprocessing.
        """
        if self.cols != other.rows:
            raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}")

        from . import parallel

        result_data = parallel.block_multiply_parallel(self._data, other._data, block_size, num_workers)
        return Matrix(result_data)

    def numba_multiply(self, other):
        """
        Performs matrix multiplication using a Numba JIT-compiled version
        of the naive algorithm.
        """
        if self.device != 'cpu' or other.device != 'cpu':
            raise TypeError("Numba multiplication is only supported for CPU matrices.")
        if self.cols != other.rows:
            raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}")

        result_data = _numba_matmul(self._data, other._data)
        return Matrix(result_data)

    def lu_decomposition(self):
        """
        Performs LU Decomposition with Partial Pivoting (Doolittle's method).
        Decomposes the matrix A into PA = LU, where:
        P is a permutation matrix,
        L is a lower triangular matrix with ones on the diagonal,
        U is an upper triangular matrix.

        Returns:
            tuple[Matrix, Matrix, Matrix, int]: A tuple containing (L, U, P, num_swaps).
        """
        if self.rows != self.cols:
            raise ValueError("LU decomposition requires a square matrix.")

        n = self.rows
        L = Matrix.eye(n)
        U = self.copy()
        P = Matrix.eye(n)
        num_swaps = 0

        for k in range(n - 1):
            # --- Pivoting ---
            # Find the row with the maximum value in column k (from row k downwards)
            pivot_row = k
            max_val = abs(U[k, k])
            for i in range(k + 1, n):
                if abs(U[i, k]) > max_val:
                    max_val = abs(U[i, k])
                    pivot_row = i

            # If the pivot row is not the current row, swap them
            if pivot_row != k:
                # Swap rows in U
                U._data[[k, pivot_row]] = U._data[[pivot_row, k]]
                # Swap rows in P
                P._data[[k, pivot_row]] = P._data[[pivot_row, k]]
                # Swap the corresponding part of L that has already been computed
                L._data[[k, pivot_row], :k] = L._data[[pivot_row, k], :k]
                num_swaps += 1

            # --- Elimination ---
            # Use the pivot to eliminate the elements below it
            for i in range(k + 1, n):
                # Calculate the multiplier
                multiplier = U[i, k] / U[k, k]
                # Store the multiplier in L
                L[i, k] = multiplier
                # Subtract the scaled row from the current row to eliminate the element
                U[i, k:] -= multiplier * U[k, k:]

        return L, U, P, num_swaps

    def det(self):
        """
        Calculates the determinant of the matrix using LU decomposition.
        """
        if self.rows != self.cols:
            raise ValueError("Determinant can only be calculated for a square matrix.")

        L, U, P, num_swaps = self.lu_decomposition()

        # The determinant of a triangular matrix is the product of its diagonal elements.
        det_U = np.prod(np.diag(U._data))

        # The determinant of a permutation matrix is (-1)^s, where s is the number of swaps.
        det_P = (-1)**num_swaps

        # Since PA = LU, det(P)det(A) = det(L)det(U).
        # det(L) is 1 (product of diagonal ones).
        # So, det(A) = det(U) / det(P).
        # Since det(P) is its own inverse (+1 or -1), det(A) = det(P) * det(U).

        return det_P * det_U

    def norm(self):
        """
        Calculates the L2 norm (Euclidean norm) of the matrix/vector.
        """
        return np.linalg.norm(self._data)

    def inv(self):
        """
        Calculates the inverse of the matrix using LU decomposition.
        """
        if self.rows != self.cols:
            raise ValueError("Inverse can only be calculated for a square matrix.")

        L, U, P, _ = self.lu_decomposition()
        n = self.rows

        # To find A_inv, we solve AX = I, which is LUX = P.
        # We solve this column by column for X.

        I = np.eye(n)
        inv_data = np.zeros((n, n))

        for i in range(n):
            # For each column of the identity matrix, we are solving Ax = p_col
            # where p_col is the i-th column of the permuted identity matrix P.
            p_col = P._data[:, i]

            # Step 1: Solve Ly = p_col for y using forward substitution
            y = utils.forward_substitution(L._data, p_col)

            # Step 2: Solve Ux = y for x using back substitution
            x = utils.back_substitution(U._data, y)

            # The solution x is the i-th column of the inverse matrix
            inv_data[:, i] = x

        return Matrix(inv_data)

    def power_iteration(self, max_iter=1000, tolerance=1e-10):
        """
        Finds the dominant eigenvalue and eigenvector of a matrix using the Power Iteration method.

        Returns:
            tuple[float, Matrix]: A tuple containing the dominant eigenvalue and the corresponding eigenvector.
        """
        if self.rows != self.cols:
            raise ValueError("Power iteration requires a square matrix.")

        # Start with a random vector
        v = Matrix.random(self.cols, 1)

        eigenvalue = 0.0

        for i in range(max_iter):
            # Multiply the matrix by the vector
            v_new = self @ v

            # The new eigenvalue is the norm of the resulting vector
            new_eigenvalue = v_new.norm()

            # Normalize the new vector to prevent it from growing/shrinking uncontrollably
            v_new = Matrix(v_new._data / new_eigenvalue)

            # Check for convergence
            if abs(new_eigenvalue - eigenvalue) < tolerance:
                break

            v = v_new
            eigenvalue = new_eigenvalue

        return eigenvalue, v

    def expm(self):
        """
        Computes the matrix exponential of a square matrix.

        This operation is performed on the CPU.
        """
        if self.rows != self.cols:
            raise ValueError("Matrix exponential is only defined for square matrices.")
        if self.device != 'cpu':
            raise TypeError("Matrix exponential is currently only supported for CPU matrices.")

        return Matrix(scipy_expm(self._data), device='cpu')
