# GNBG-II: Vectorized Numerical Benchmark Suite 
**2025 CEC & GECCO Competitions** : https://dsmlossf.github.io/GNBG-Competition-2025/

## Abstract
This repository provides the Python implementation for the Generalized Numerical Benchmark Generator (GNBG-II), consisting of 24 well-defined, box-constrained problem instances designed for the 2025 CEC and GECCO competitions. 

The benchmarks build upon the 2024 variants, maintaining salient features such as ruggedness, conditioning, symmetry, variable interactions, modality, deceptiveness, and basin linearity. This current suite offers higher levels of difficulty with added problem characteristics for rigorous evaluation and comparative analysis of optimization algorithms. 

**Adaptation Note (March 2026):** This codebase has been refactored for the course *8INF852 - Métaheuristiques en optimization*. It features strict compatibility with current NumPy and SciPy environments and introduces fully vectorized fitness evaluation. This allows population-based algorithms to evaluate entire matrices of candidate solutions simultaneously, bypassing Python's internal loops for massive C-level speedups.

---

## Repository Structure

* `gnbgii.py`: The core module containing the `GNBG` class. It handles the loading of benchmark parameters, coordinate transformations, and the fully vectorized fitness calculations.
* `main.py`: A skeleton execution script demonstrating how to initialize a problem instance, define bounds, and run a population-based optimizer (e.g., Differential Evolution) against the benchmark.
* `mat/`: A directory containing the pre-configured parameter files (`f1.mat` to `f24.mat`) that define the mathematical landscape of each problem instance.
* `figures/`: A directory containing 3D visual representations of each benchmark function's fitness landscape to aid in topographical intuition.

---

## Prerequisites

Ensure your environment has the following dependencies installed:
* `numpy`
* `scipy`
* `matplotlib`

---

## Installation

This project is built to be easily reproducible. We highly recommend using [`uv`](https://github.com/astral-sh/uv), an incredibly fast Python package installer and resolver, to manage the environment.

### Clone the repository and navigate into it:

First things first:

```bash
git clone <your-repository-url>
cd gnbg-ii-python
```

### Setup with `uv` (Recommended)

1. **Install `uv`** (if not already installed on your system):
   ```bash
   # On Linux
   curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
   
   # On Windows
   powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
   ```


2. **Sync the project**:
    Run the following command. `uv` will automatically read the `pyproject.toml`, create an isolated virtual environment (`.venv`), and install all required dependencies (NumPy, SciPy, Matplotlib) at lightning speed.

    ```bash
    uv sync
    ```

3. **Run the benchmark**:
    You can now execute scripts seamlessly within the managed environment using `uv run`:

    ```bash
    uv run main.py
    ```

### Standard Setup (pip)
If you prefer standard pip, you can install the dependencies directly using the provided locked `requirements.txt` file to guarantee environment consistency.

1. **Create and activate a virtual environment (Recommended):**
    ```bash
    python3 -m venv .venv
    # On Linux
    source .venv/bin/activate

    # On Windows
    .venv\Scripts\activate
    ```

2. **Install the dependencies**:
    ```bash
    pip install -r requirements.txt
    # or, as a jankier alternative
    pip install numpy>=2.4.2 scipy>=1.17.1 matplotlib>=3.10.8
    ```

## Usage & Quick Start

The benchmark is designed to be plug-and-play with your optimization loops. 

To run the provided example using SciPy's Differential Evolution:
```bash
python main.py
# or, if you're using uv
uv run main.py
```

## Initializing a Problem Instance

To integrate GNBG-II with your own algorithm, import the class and initialize it using the parameters from the corresponding .mat file (instances 1 through 24):
```python
Python
from gnbgii import GNBG
from scipy.io import loadmat

# Load parameters for Problem 1
GNBG_tmp = loadmat('f1.mat')['GNBG']
# ... (extract parameters as shown in main.py) ...

# Initialize the environment
gnbg = GNBG(MaxEvals, AcceptanceThreshold, Dimension, CompNum, ...)
```

## Notes on Vectorization and Matrix Shapes

For those utilizing this suite to evaluate custom metaheuristic algorithms, the `gnbg.fitness(X)` function is fully vectorized and designed to accept population matrices.

**Standard Input Shape**: The function natively expects your population matrix X to follow the standard AI/Machine Learning convention of `(N, D)`, where:
* N = Population size (number of candidate solutions)
* D = Problem dimension (number of decision variables)

**SciPy Compatibility**: Classic optimization libraries (like`scipy.optimize`) often pass batched solutions as transposed matrices `(D, N)`. The fitness method automatically detects and aligns this shape. If you are using SciPy's algorithms, ensure you pass the `vectorized=True` flag to unlock the performance benefits.

**History & Convergence**: The class tracks the total number of function evaluations (`gnbg.FE`) and the historical fitness values (`gnbg.FEhistory`). Because vectorized batches evaluate $N$ solutions at once, the `FE` counter increments by the batch size.

# References

If you are using GNBG and this code in your work, please cite the following:

1. D. Yazdani, M. N. Omidvar, D. Yazdani, K. Deb, and A. H. Gandomi, "*GNBG: A Generalized and Configurable Benchmark Generator for Continuous Numerical Optimization*", arXiv preprint arXiv:2312.07083, 2023.

2. A. H. Gandomi, D. Yazdani, M. N. Omidvar, and K. Deb, "*GNBG-Generated Test Suite for Box-Constrained Numerical Global Optimization*GNBG-Generated Test Suite for Box-Constrained Numerical Global Optimization", arXiv preprint arXiv:2312.07034, 2023.

**License**: GNU General Public License (http://www.gnu.org/copyleft/gpl.html).

**Original Author**: Danial Yazdani