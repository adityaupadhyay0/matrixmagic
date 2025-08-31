import numpy as np
from scipy.sparse import csr_matrix as scipy_csr_matrix

class SparseMatrix:
    """
    A sparse matrix class using the Compressed Sparse Row (CSR) format.
    """
    def __init__(self, arg, shape=None):
        """
        Initializes a SparseMatrix.

        Args:
            arg: Can be a dense matlib.Matrix, a numpy.ndarray,
                 a scipy.sparse matrix, or a tuple (data, (row, col))
                 for COO format.
            shape (tuple, optional): The shape of the matrix. Required if
                                     using COO format.
        """
        # To avoid circular imports, we import Matrix here
        from .core import Matrix

        if isinstance(arg, (Matrix, np.ndarray)):
            if isinstance(arg, Matrix):
                dense_array = arg.get_data_as_numpy()
            else: # is ndarray
                dense_array = arg

            scipy_matrix = scipy_csr_matrix(dense_array)
            self.data = scipy_matrix.data
            self.indices = scipy_matrix.indices
            self.indptr = scipy_matrix.indptr
            self._shape = scipy_matrix.shape

        elif isinstance(arg, tuple): # COO-like format
            if shape is None:
                raise ValueError("Shape must be provided for COO format.")
            scipy_matrix = scipy_csr_matrix(arg, shape=shape)
            self.data = scipy_matrix.data
            self.indices = scipy_matrix.indices
            self.indptr = scipy_matrix.indptr
            self._shape = scipy_matrix.shape

        elif isinstance(arg, scipy_csr_matrix):
            self.data = arg.data
            self.indices = arg.indices
            self.indptr = arg.indptr
            self._shape = arg.shape

        else:
            raise TypeError(f"Unsupported input type for SparseMatrix: {type(arg)}")

    @property
    def shape(self):
        """Returns the shape of the matrix as a tuple (rows, cols)."""
        return self._shape

    @property
    def nnz(self):
        """Returns the number of non-zero elements."""
        return len(self.data)

    def to_dense(self):
        """
        Converts the sparse matrix to a dense matlib.Matrix.
        """
        from .core import Matrix
        # Reconstruct the scipy csr_matrix to use its toarray() method
        scipy_matrix = scipy_csr_matrix((self.data, self.indices, self.indptr), shape=self.shape)
        return Matrix(scipy_matrix.toarray())

    def __repr__(self):
        """Returns a string representation of the sparse matrix."""
        return f"<SparseMatrix shape={self.shape} nnz={self.nnz}>"

    def __matmul__(self, other):
        """
        Performs matrix multiplication (self @ other).
        Currently supports Sparse @ Dense.
        """
        from .core import Matrix

        if isinstance(other, Matrix):
            # Ensure dimensions are compatible for multiplication
            if self.shape[1] != other.shape[0]:
                raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}")

            # Reconstruct a scipy csr_matrix to use its optimized __matmul__
            scipy_self = scipy_csr_matrix((self.data, self.indices, self.indptr), shape=self.shape)

            # The result of sparse @ dense is a dense array
            result_data = scipy_self @ other.get_data_as_numpy()

            return Matrix(result_data)

        # TODO: Add support for Sparse @ Sparse multiplication
        return NotImplemented
