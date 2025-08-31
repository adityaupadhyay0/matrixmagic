from setuptools import setup, find_packages

setup(
    name="matlib",
    version="0.1.0",
    description="A high-performance matrix operations library",
    package_dir={'': 'src'},
    packages=find_packages(where='src'),
    install_requires=[
        "numpy",
        "pytest",
        "cython",
        "numba",
        "memory_profiler",
        "matplotlib",
        "cupy-cuda12x",
        "scipy",
    ],
    python_requires=">=3.8",
)
