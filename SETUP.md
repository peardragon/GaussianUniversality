# Setup Instructions

Detailed setup instructions for the Gaussian Universality project.

## Prerequisites

- Python >= 3.8
- Git (for cloning the repository)
- `uv` package manager (recommended) or `pip`

### Installing uv

If you don't have `uv` installed:

```bash
pip install uv
```

## Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd GaussianUniversality
```

### 2. Create Virtual Environment

```bash
# Create a virtual environment
uv venv

# Activate the virtual environment
source .venv/bin/activate  # On Linux/macOS
# On Windows: .venv\Scripts\activate
```

### 3. Verify Virtual Environment

```bash
# Verify activation (should show (.venv) in prompt)
which python  # Should show: /path/to/GaussianUniversality/.venv/bin/python
# On Windows: where python

# Check Python version
python --version
```

### 4. Install the Project

Choose one of the following installation options:

#### Basic Installation (Core dependencies only)
```bash
uv pip install -e .
```

### 5. Verify Installation

```bash
# Test that the utils package is importable
python -c 
# List installed packages
uv pip list
```

## Jupyter Notebook Setup

### 1. Select Kernel in VS Code
1. Open any .ipynb file in VS Code
2. Click on the kernel selector in the top-right corner of the notebook
3. Choose "GaussianUniversality" from the list
4. VS Code will now use your project environment for all notebook cells

### 2. Configure Jupyter Kernel (Manual)


```
# Make sure your virtual environment is activated
source .venv/bin/activate  # UV environment
# OR
source venv/bin/activate   # Standard venv

# Install ipykernel in your environment (should already be installed via requirements.txt)
pip install ipykernel

# Register the kernel with Jupyter
python -m ipykernel install --user --name GaussianUniversality --display-name "GaussianUniversality"
```


## Uninstall

To remove the virtual environment:
```bash
# Deactivate virtual environment
deactivate

# Remove the virtual environment directory
rm -rf .venv  # Linux/macOS
# rmdir /s .venv  # Windows
```

To uninstall the package:
```bash
uv pip uninstall gaussian-universality
# or
pip uninstall gaussian-universality
```