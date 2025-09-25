# Gaussian Universality

Research code for studying Gaussian universality in neural network dynamics and SGD optimization.

## Overview

This repository contains utilities and research code for analyzing the theoretical foundations of neural network training dynamics, focusing on Gaussian universality principles in stochastic gradient descent (SGD) optimization.

## Quick Start

```bash
# Navigate to the GaussianUniversality directory
cd /path/to/GaussianUniversality

# Create a virtual environment
uv venv

# Activate the virtual environment
source .venv/bin/activate  # On Linux/macOS
# On Windows: .venv\Scripts\activate

# Verify activation (optional - should show (.venv) in prompt)
which python  # Should show: /path/to/GaussianUniversality/.venv/bin/python

# Install the project in development mode
uv pip install -e .
```

For detailed setup instructions, see [SETUP.md](SETUP.md).

## Installation Options

### Basic Installation
```bash
uv pip install -e .
```


## Dependencies

Core dependencies:
- `numpy>=1.20.0` - Numerical computing
- `scipy>=1.7.0` - Scientific computing
- `torch>=1.12.0` - Deep learning framework
- `torchvision>=0.13.0` - Computer vision utilities
- `matplotlib>=3.3.0` - Plotting
- `pandas>=1.3.0` - Data manipulation
- `tqdm>=4.60.0` - Progress bars
- `opt-einsum>=3.3.0` - Optimized tensor operations
- `scikit-learn>=1.0.0` - Machine learning utilities

## Project Structure

```
utils/
├── __init__.py                     # Package initialization
├── model.py                        # Neural network models (TeacherNet, StudentNet)
├── orderparams.py                  # Order parameter calculations
├── sgd_dynamics.py                 # SGD dynamics simulation
├── gaussian_mixture.py             # Gaussian mixture model utilities
├── ode_numerical.py                # Numerical ODE solvers
├── visualization.py                # Plotting utilities
├── kl_div.py                      # KL divergence calculations
└── utils_mnist.py                 # MNIST dataset utilities
```

## Usage Examples

### Basic Model Usage

```python
from utils.model import TeacherNet, StudentNet
from utils.gaussian_mixture import GaussianMixture
import torch

# Initialize models
teacher = TeacherNet(D=100, N=1000, M=2, activation="ReLU")
student = StudentNet(N=1000, K=2, activation="ReLU")

# Create Gaussian mixture distribution
gm = GaussianMixture(D=100, Nm=3, option=1, mu_range=2.0, std_cap=1.5)

# Generate samples
samples = gm.sample(1000)
```

### SGD Dynamics Simulation

```python
from utils.sgd_dynamics import run_several
import torch

config = {
    "manifold-dimension": 100,
    "realworld-dimension": 1000,
    "teacher-hidden": 2,
    "student-hidden": 2,
    "learning-rate": 0.01,
    "max-timestep": 10000,
    "dataset-size": 500,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    # ... other config parameters
}

# Run SGD simulation
student_model = run_several(config, "results/sgd_results.npy")
```

## Research Notebooks

### _0. Basic Analysis
- **`_0.kl_div.ipynb`** - KL divergence calculation between Gaussian mixture models

### _1. Dynamics Simulations
- **`_1.sgd_dynamics_simulation_gaussian.ipynb`** - SGD dynamics on standard Gaussian distributions
- **`_1.sgd_dynamics_simulation_gaussian_mixture.ipynb`** - SGD dynamics on Gaussian mixture distributions
- **`_1.sgd_dynamics_simulation_distribution.ipynb`** - SGD dynamics across various probability distributions
- **`_1.ode_simulation.ipynb`** - ODE-based theoretical predictions for comparison baseline

### _2. Comparative Analysis
- **`_2.comparing_dynamics_full.ipynb`** - Comprehensive SGD vs ODE results comparison and visualization

### _3. Advanced Models
- **`_3.block_covariate_sgd_ode_simulation.ipynb`** - SGD/ODE analysis with block-structured covariance matrices

### _4. Real-world Applications
- **`_4.mnist_dynamics_simulation.ipynb`** - MNIST-based dynamics simulation experiments
- **`_4.mnist_example_results.ipynb`** - MNIST experiments analyzing SGD-ODE agreement
- **`_4.mnist_results.ipynb`** - MNIST results analysis with correlation loss effects