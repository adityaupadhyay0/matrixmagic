import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory
from functools import partial

def _worker_multiply_chunk_shared(a_chunk, shm_name, shape, dtype):
    """
    Worker function that uses shared memory to access array B.
    """
    existing_shm = shared_memory.SharedMemory(name=shm_name)
    b_array = np.ndarray(shape, dtype=dtype, buffer=existing_shm.buf)

    result = a_chunk @ b_array

    # We don't close the shared memory here; the main process manages it.
    return result

def multiply(a_array, b_array, num_workers=None):
    """
    Performs parallel matrix multiplication using shared memory for array B.
    """
    if num_workers is None:
        try:
            num_workers = mp.cpu_count()
        except NotImplementedError:
            num_workers = 4

    # Create a shared memory block for array B
    shm = shared_memory.SharedMemory(create=True, size=b_array.nbytes)
    # Create a NumPy array backed by the shared memory buffer
    b_shared = np.ndarray(b_array.shape, dtype=b_array.dtype, buffer=shm.buf)
    # Copy the data from b_array into the shared memory array
    b_shared[:] = b_array[:]

    try:
        # Split array A into chunks
        row_chunks = np.array_split(a_array, num_workers)

        # Create a partial function with the shared memory info
        task_func = partial(_worker_multiply_chunk_shared,
                            shm_name=shm.name,
                            shape=b_array.shape,
                            dtype=b_array.dtype)

        with mp.Pool(processes=num_workers) as pool:
            result_chunks = pool.map(task_func, row_chunks)

        result = np.vstack(result_chunks)

    finally:
        # Ensure the shared memory is always cleaned up
        shm.close()
        shm.unlink() # Free the memory block

    return result

# --- Block-wise Parallel Multiplication ---

def _worker_multiply_block(indices, shm_A_name, shm_B_name, A_shape, B_shape, dtype, block_size):
    """
    Worker function for block-wise multiplication.
    Calculates one block of the result matrix C.
    """
    i_start, j_start = indices

    # Attach to shared memory for A and B
    shm_A = shared_memory.SharedMemory(name=shm_A_name)
    shm_B = shared_memory.SharedMemory(name=shm_B_name)
    A = np.ndarray(A_shape, dtype=dtype, buffer=shm_A.buf)
    B = np.ndarray(B_shape, dtype=dtype, buffer=shm_B.buf)

    # Determine the block boundaries
    i_end = min(i_start + block_size, A.shape[0])
    j_end = min(j_start + block_size, B.shape[1])

    # Initialize the result block
    c_block = np.zeros((i_end - i_start, j_end - j_start), dtype=dtype)

    # Loop over the k dimension to compute the full result for this block
    for k_start in range(0, A.shape[1], block_size):
        k_end = min(k_start + block_size, A.shape[1])

        a_block = A[i_start:i_end, k_start:k_end]
        b_block = B[k_start:k_end, j_start:j_end]

        c_block += a_block @ b_block

    return (i_start, j_start, c_block)


def block_multiply_parallel(a_array, b_array, block_size=64, num_workers=None):
    """
    Performs parallel matrix multiplication by splitting both matrices into blocks.
    """
    if num_workers is None:
        try:
            num_workers = mp.cpu_count()
        except NotImplementedError:
            num_workers = 4

    # Create shared memory for both A and B
    shm_A = shared_memory.SharedMemory(create=True, size=a_array.nbytes)
    A_shm = np.ndarray(a_array.shape, dtype=a_array.dtype, buffer=shm_A.buf)
    A_shm[:] = a_array[:]

    shm_B = shared_memory.SharedMemory(create=True, size=b_array.nbytes)
    B_shm = np.ndarray(b_array.shape, dtype=b_array.dtype, buffer=shm_B.buf)
    B_shm[:] = b_array[:]

    result_array = np.zeros((a_array.shape[0], b_array.shape[1]), dtype=a_array.dtype)

    # Create a list of tasks (one for each block in the result matrix)
    tasks = []
    for i in range(0, a_array.shape[0], block_size):
        for j in range(0, b_array.shape[1], block_size):
            tasks.append((i, j))

    task_func = partial(_worker_multiply_block,
                        shm_A_name=shm_A.name, shm_B_name=shm_B.name,
                        A_shape=a_array.shape, B_shape=b_array.shape,
                        dtype=a_array.dtype, block_size=block_size)

    try:
        with mp.Pool(processes=num_workers) as pool:
            results = pool.map(task_func, tasks)

        # Place the computed blocks into the result matrix
        for i_start, j_start, c_block in results:
            i_end = i_start + c_block.shape[0]
            j_end = j_start + c_block.shape[1]
            result_array[i_start:i_end, j_start:j_end] = c_block

    finally:
        shm_A.close()
        shm_A.unlink()
        shm_B.close()
        shm_B.unlink()

    return result_array
