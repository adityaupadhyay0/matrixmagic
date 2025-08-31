# MatLib: A High-Performance Matrix Operations Library

## 🎯 Project Overview

MatLib is a comprehensive Python library for efficient, scalable, and parallel matrix operations. This project was developed as a master's-level exercise to build a matrix library from the ground up, exploring a wide range of numerical computing and performance optimization techniques. It rivals the functionality of established libraries while providing deep educational insights into the underlying algorithms.

---

## ✨ Features

This library is built in distinct phases, covering everything from foundational data structures to advanced parallel and GPU computing.

### ✅ Core Functionality
- **Device-Aware `Matrix` Class**: Core data structure can manage data on both CPU (via NumPy) and GPU (via CuPy).
- **Pythonic API**: Clean, intuitive API with operator overloading (`@`, `+`, `-`, `*`) and properties (`.T`, `.shape`).
- **Sparse Matrix Support**: A memory-efficient `SparseMatrix` class using the Compressed Sparse Row (CSR) format, with seamless interoperability with dense matrices.

### ✅ High-Performance Multiplication Algorithms
- **Naive `O(n³)` Multiplication**: A baseline for educational comparison.
- **Strassen's Algorithm**: A recursive, divide-and-conquer algorithm with superior asymptotic complexity.
- **Cache-Friendly Block Multiplication**: An algorithm designed to maximize CPU cache hits.
- **Numba JIT-Compiled Multiplication**: A version of the naive loop accelerated to near-native speed with Numba's Just-In-Time compiler.
- **Parallel CPU Multiplication**:
    - **Row-wise & Block-wise Strategies**: Two different methods for distributing work across multiple CPU cores using `multiprocessing`.
    - **Shared Memory Optimization**: Avoids data serialization overhead by using `multiprocessing.SharedMemory` to give all processes direct access to matrix data.
- **GPU-Accelerated Multiplication**: Offloads matrix multiplication to the GPU using CuPy for massive performance gains.

### ✅ Advanced Linear Algebra Functions
- **LU Decomposition**: Full LU decomposition with partial pivoting (`PA = LU`).
- **Matrix Determinant**: Efficiently calculated using the results of LU decomposition.
- **Matrix Inverse**: Calculated using LU decomposition, forward substitution, and back substitution.
- **Eigenvalue Computation**: Includes the Power Iteration method to find the dominant eigenvalue and eigenvector.
- **Matrix Exponential**: `expm()` implemented by leveraging SciPy's robust numerical methods.

### ✅ Benchmarking & Analysis
- A comprehensive benchmarking suite to compare the performance (time and memory) of all implemented algorithms.
- Generates detailed plots for visualizing performance trade-offs.

---

## 🚀 Quick Start

### 1. Installation

First, ensure you have all dependencies installed. The project uses a standard `src` layout and can be installed in editable mode with `pip`.

```bash
# Install all dependencies from requirements.txt
pip install -r requirements.txt

# Install the matlib package in editable mode
pip install -e .
```

### 2. Usage

Here is a simple example demonstrating how to use the library:

```python
import numpy as np
from matlib import Matrix, SparseMatrix

# Create a dense matrix
A = Matrix([[1, 2, 3], [4, 5, 6]])
print("Dense Matrix A:\n", A)

# Use properties like .T for transpose
print("\nTranspose of A:\n", A.T)

# Perform matrix multiplication
B = Matrix.random(3, 2)
C = A @ B
print("\nResult of A @ B:\n", C)

# Create a sparse matrix and multiply
S_data = np.array([[1, 0, 0], [0, 5, 0], [0, 0, 9]])
S = SparseMatrix(S_data)
print("\nSparse Matrix S:", S)

D_dense = Matrix.random(3, 1)
result = S @ D_dense
print("\nSparse @ Dense Result:\n", result)

# Use GPU acceleration (if available)
try:
    A_gpu = A.to_gpu()
    B_gpu = B.to_gpu()
    C_gpu = A_gpu @ B_gpu
    C_cpu = C_gpu.to_cpu()
    print("\nGPU multiplication successful. Result shape:", C_cpu.shape)
except Exception as e:
    print("\nGPU not available:", e)
```

---

## 🧪 Testing & Benchmarking

### Running Tests

The project has a comprehensive test suite with over 60 unit tests. To run the tests, use `pytest`:

```bash
pytest
```

### Running Benchmarks

To compare the performance of the different multiplication algorithms, run the benchmark script:

```bash
python benchmarks/benchmark_multiplication.py
```
This will print the time and memory usage for each algorithm across various matrix sizes and generate `time_benchmark.png` and `memory_benchmark.png` plots in the root directory.
