import time
import statistics
import numpy as np
import matplotlib.pyplot as plt
from matlib.core import Matrix
from memory_profiler import memory_usage

def benchmark_multiplication(sizes, algorithms, iterations=5):
    """
    Compare different multiplication methods.

    Args:
        sizes (list[int]): A list of matrix sizes to test.
        algorithms (list[str]): A list of algorithm names to benchmark.
                                ('naive', 'strassen', 'block', 'numpy', 'parallel_row', 'parallel_block', 'numba')
        iterations (int): The number of times to run each multiplication for averaging.

    Returns:
        tuple[dict, dict]: A tuple of dictionaries containing the timing and memory results.
    """
    time_results = {algo: [] for algo in algorithms}
    mem_results = {algo: [] for algo in algorithms}
    time_results['sizes'] = sizes
    mem_results['sizes'] = sizes

    for size in sizes:
        print(f"Benchmarking size: {size}x{size}")

        # Create matrices outside the timing loop for a fair comparison
        A_data = np.random.rand(size, size)
        B_data = np.random.rand(size, size)
        A = Matrix(A_data)
        B = Matrix(B_data)

        for algo in algorithms:
            # --- Time Benchmarking ---
            times = []
            for i in range(iterations):
                start_time = time.perf_counter()

                if algo == 'naive':
                    _ = A.naive_multiply(B)
                elif algo == 'strassen':
                    _ = A.strassen_multiply(B)
                elif algo == 'block':
                    _ = A.block_multiply(B)
                elif algo == 'numba':
                    _ = A.numba_multiply(B)
                elif algo == 'numpy':
                    _ = A_data @ B_data
                elif algo == 'parallel_row':
                    _ = A.parallel_multiply(B)
                elif algo == 'parallel_block':
                    _ = A.block_multiply_parallel(B)

                end_time = time.perf_counter()
                times.append(end_time - start_time)

            avg_time = statistics.mean(times)
            time_results[algo].append(avg_time)
            print(f"  {algo} (time): {avg_time:.6f} seconds")

            # --- Memory Benchmarking ---
            # We only need to run this once, not multiple iterations
            mem_proc = {
                'naive': (A.naive_multiply, (B,)),
                'strassen': (A.strassen_multiply, (B,)),
                'block': (A.block_multiply, (B,)),
                'numba': (A.numba_multiply, (B,)),
                'numpy': (np.matmul, (A_data, B_data)),
                'parallel_row': (A.parallel_multiply, (B,)),
                'parallel_block': (A.block_multiply_parallel, (B,)),
            }
            target_func, args = mem_proc[algo]

            # memory_usage returns a list of memory measurements over time.
            # The peak memory is the max of this list.
            mem = memory_usage((target_func, args), interval=0.01, max_usage=True)
            peak_mem = max(mem) if isinstance(mem, list) else mem
            mem_results[algo].append(peak_mem)
            print(f"  {algo} (mem):  {peak_mem:.2f} MiB")

    return time_results, mem_results

def plot_time_results(time_results):
    """
    Plots the timing benchmark results.
    """
    plt.figure(figsize=(12, 8))

    for algo, times in time_results.items():
        if algo == 'sizes':
            continue
        plt.plot(time_results['sizes'], times, marker='o', linestyle='-', label=f"{algo} (time)")

    plt.xlabel("Matrix Size (N x N)")
    plt.ylabel("Average Execution Time (seconds)")
    plt.title("Matrix Multiplication Performance Comparison (Time)")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.xscale('log')
    plt.yscale('log')

    plot_filename = "time_benchmark.png"
    plt.savefig(plot_filename)
    print(f"\nTime benchmark plot saved to {plot_filename}")

def plot_memory_results(mem_results):
    """
    Plots the memory benchmark results.
    """
    plt.figure(figsize=(12, 8))

    for algo, mems in mem_results.items():
        if algo == 'sizes':
            continue
        plt.plot(mem_results['sizes'], mems, marker='o', linestyle='-', label=f"{algo} (memory)")

    plt.xlabel("Matrix Size (N x N)")
    plt.ylabel("Peak Memory Usage (MiB)")
    plt.title("Matrix Multiplication Performance Comparison (Memory)")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    # A linear scale is often better for memory
    plt.xscale('log')
    plt.yscale('linear')

    plot_filename = "memory_benchmark.png"
    plt.savefig(plot_filename)
    print(f"Memory benchmark plot saved to {plot_filename}")


if __name__ == "__main__":
    # Define benchmark parameters
    # Note: Larger sizes can be very slow. Reducing scope for automated run.
    matrix_sizes = [16, 32, 64, 128, 256]

    print("--- Running All Benchmarks ---")
    # Numba is fast, so we can include it in the main run.
    # Naive is very slow, so it's tested separately on smaller sizes.
    algorithms_to_run = ['numba', 'strassen', 'block', 'numpy', 'parallel_row', 'parallel_block']

    time_res, mem_res = benchmark_multiplication(matrix_sizes, algorithms_to_run, iterations=3)

    # Plot the results
    plot_time_results(time_res)
    plot_memory_results(mem_res)

    print("\n--- Running Naive Benchmark (smaller sizes only) ---")
    naive_sizes = [16, 32, 64]
    naive_time, naive_mem = benchmark_multiplication(naive_sizes, ['naive'], iterations=3)

    print("\n--- Summary ---")
    # A more robust summary could be added here if needed,
    # but the plots provide the best overview.
    print("Benchmark complete. Check the generated .png files for results.")
