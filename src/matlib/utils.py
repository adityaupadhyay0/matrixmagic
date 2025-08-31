import numpy as np
import math

def _next_power_of_2(n):
    """Calculates the next power of 2 for a given integer n."""
    if n == 0:
        return 1
    return 1 << (n - 1).bit_length()

def pad_array(array):
    """
    Pads a numpy array to a square shape with dimensions of the next power of 2.
    Returns the padded array.
    """
    orig_rows, orig_cols = array.shape
    n = max(orig_rows, orig_cols)
    m = _next_power_of_2(n)

    if m == orig_rows and m == orig_cols:
        return array

    padded_array = np.zeros((m, m), dtype=array.dtype)
    padded_array[0:orig_rows, 0:orig_cols] = array

    return padded_array

def unpad_array(padded_array, orig_shape):
    """
    Removes padding from a numpy array to restore its original dimensions.
    Returns a view of the original data.
    """
    orig_rows, orig_cols = orig_shape
    return padded_array[0:orig_rows, 0:orig_cols]

def split_array(array):
    """
    Splits a numpy array into four equal-sized quadrants.
    Assumes the array is square and its dimensions are a power of 2.
    """
    rows, cols = array.shape
    mid_row, mid_col = rows // 2, cols // 2

    # Return views of the original array, no copy
    A11 = array[0:mid_row, 0:mid_col]
    A12 = array[0:mid_row, mid_col:cols]
    A21 = array[mid_row:rows, 0:mid_col]
    A22 = array[mid_row:rows, mid_col:cols]

    return A11, A12, A21, A22

def forward_substitution(L, b):
    """
    Solves the system Ly = b for y, where L is a lower triangular matrix.
    """
    n = L.shape[0]
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])
        # L[i,i] is 1 in our LU decomposition, so no division needed.
        # If L[i,i] could be other values, we would divide by it:
        # y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]
    return y

def back_substitution(U, y):
    """
    Solves the system Ux = y for x, where U is an upper triangular matrix.
    """
    n = U.shape[0]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x
