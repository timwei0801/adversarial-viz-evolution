#!/bin/bash
# =============================================================================
# Linux Server Setup Script (CUDA 13.0 / A6000)
# Adversarial Self-Evolving Visualization System
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENV_NAME="adviz"
MINICONDA_PATH="$HOME/miniconda3"

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}  Adversarial Viz Evolution - Linux Setup${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

# -----------------------------------------------------------------------------
# Step 1: Check prerequisites
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[1/8] Checking prerequisites...${NC}"

# Check NVIDIA driver
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}Error: nvidia-smi not found. Please install NVIDIA drivers.${NC}"
    exit 1
fi
echo -e "${GREEN}  ✓ NVIDIA driver found${NC}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | while read line; do
    echo -e "${GREEN}    GPU: $line${NC}"
done

# Check CUDA version
CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
echo -e "${GREEN}  ✓ CUDA Version: $CUDA_VERSION${NC}"

# -----------------------------------------------------------------------------
# Step 2: Install Miniconda if not present
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[2/8] Checking conda installation...${NC}"

if ! command -v conda &> /dev/null; then
    echo "  Installing Miniconda..."

    # Download Miniconda
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh

    # Install
    bash /tmp/miniconda.sh -b -p "$MINICONDA_PATH"
    rm /tmp/miniconda.sh

    # Initialize conda
    "$MINICONDA_PATH/bin/conda" init bash

    # Source bashrc to get conda
    source "$HOME/.bashrc"

    echo -e "${GREEN}  ✓ Miniconda installed at $MINICONDA_PATH${NC}"
else
    echo -e "${GREEN}  ✓ conda found: $(conda --version)${NC}"
fi

# Ensure conda is in path
export PATH="$MINICONDA_PATH/bin:$PATH"
source "$(conda info --base)/etc/profile.d/conda.sh"

# -----------------------------------------------------------------------------
# Step 3: Check Ollama
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[3/8] Checking Ollama installation...${NC}"

if ! command -v ollama &> /dev/null; then
    echo -e "${YELLOW}  ! Ollama not found in PATH.${NC}"
    echo "  Checking if installed via snap..."

    if [ -f /snap/bin/ollama ]; then
        echo -e "${GREEN}  ✓ Ollama found at /snap/bin/ollama${NC}"
        # Add snap bin to path
        export PATH="/snap/bin:$PATH"
    else
        echo "  Installing Ollama..."
        curl -fsSL https://ollama.com/install.sh | sh
    fi
else
    echo -e "${GREEN}  ✓ ollama found${NC}"
fi

# -----------------------------------------------------------------------------
# Step 4: Create conda environment
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[4/8] Creating conda environment '${ENV_NAME}'...${NC}"

# Remove existing environment if it exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}  Removing existing environment...${NC}"
    conda env remove -n "$ENV_NAME" -y
fi

# Create new environment
conda env create -f "$SCRIPT_DIR/environment.yml"
echo -e "${GREEN}  ✓ Environment created${NC}"

# -----------------------------------------------------------------------------
# Step 5: Activate environment and install project
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[5/8] Installing project in editable mode...${NC}"

conda activate "$ENV_NAME"

# Install project
cd "$PROJECT_ROOT"
pip install -e .
echo -e "${GREEN}  ✓ Project installed${NC}"

# -----------------------------------------------------------------------------
# Step 6: Setup pre-commit hooks
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[6/8] Setting up pre-commit hooks...${NC}"

pre-commit install
echo -e "${GREEN}  ✓ Pre-commit hooks installed${NC}"

# -----------------------------------------------------------------------------
# Step 7: Create .env file if not exists
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[7/8] Setting up environment variables...${NC}"

if [ ! -f "$PROJECT_ROOT/.env" ]; then
    cp "$PROJECT_ROOT/.env.example" "$PROJECT_ROOT/.env"
    echo -e "${GREEN}  ✓ Created .env file from template${NC}"
    echo -e "${YELLOW}  ! Please edit .env to add your API keys${NC}"
else
    echo -e "${GREEN}  ✓ .env file already exists${NC}"
fi

# -----------------------------------------------------------------------------
# Step 8: Verify installation
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[8/8] Verifying installation...${NC}"

# Test Python imports and CUDA
python -c "
import torch
import pandas
import matplotlib
import anthropic
import ollama
print('  ✓ All core packages imported successfully')
print(f'  ✓ PyTorch version: {torch.__version__}')
print(f'  ✓ CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  ✓ CUDA device count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'    GPU {i}: {torch.cuda.get_device_name(i)}')
"

# Run tests
echo ""
echo "  Running tests..."
pytest --co -q 2>/dev/null || echo "  (No tests found yet)"

# -----------------------------------------------------------------------------
# Done!
# -----------------------------------------------------------------------------
echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Setup Complete!${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo "To activate the environment:"
echo -e "  ${BLUE}conda activate ${ENV_NAME}${NC}"
echo ""
echo "To start Ollama service:"
echo -e "  ${BLUE}ollama serve${NC}"
echo ""
echo "To pull recommended models:"
echo -e "  ${BLUE}ollama pull llama3.2${NC}"
echo -e "  ${BLUE}ollama pull llava${NC}"
echo -e "  ${BLUE}ollama pull qwen2.5:14b${NC}  (larger model for server)"
echo ""
echo "To run the project:"
echo -e "  ${BLUE}python -m src.main${NC}"
echo ""
echo "Don't forget to:"
echo "  1. Edit .env with your API keys (if using Claude API)"
echo "  2. Configure wandb: wandb login"
echo "  3. Add conda to your .bashrc if not already done"
echo ""
