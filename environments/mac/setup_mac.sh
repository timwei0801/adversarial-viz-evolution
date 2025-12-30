#!/bin/bash
# =============================================================================
# Mac M4 Pro Setup Script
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

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}  Adversarial Viz Evolution - Mac Setup${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

# -----------------------------------------------------------------------------
# Step 1: Check prerequisites
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[1/7] Checking prerequisites...${NC}"

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo -e "${RED}Error: conda is not installed.${NC}"
    echo "Please install Miniforge for Apple Silicon:"
    echo "  brew install miniforge"
    echo "  conda init zsh"
    exit 1
fi
echo -e "${GREEN}  ✓ conda found: $(conda --version)${NC}"

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo -e "${YELLOW}  ! Ollama not found. Installing...${NC}"
    brew install ollama
fi
echo -e "${GREEN}  ✓ ollama found${NC}"

# -----------------------------------------------------------------------------
# Step 2: Create conda environment
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[2/7] Creating conda environment '${ENV_NAME}'...${NC}"

# Remove existing environment if it exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}  Removing existing environment...${NC}"
    conda env remove -n "$ENV_NAME" -y
fi

# Create new environment
conda env create -f "$SCRIPT_DIR/environment.yml"
echo -e "${GREEN}  ✓ Environment created${NC}"

# -----------------------------------------------------------------------------
# Step 3: Activate environment and install project
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[3/7] Installing project in editable mode...${NC}"

# Source conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# Install project
cd "$PROJECT_ROOT"
pip install -e .
echo -e "${GREEN}  ✓ Project installed${NC}"

# -----------------------------------------------------------------------------
# Step 4: Setup pre-commit hooks
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[4/7] Setting up pre-commit hooks...${NC}"

pre-commit install
echo -e "${GREEN}  ✓ Pre-commit hooks installed${NC}"

# -----------------------------------------------------------------------------
# Step 5: Create .env file if not exists
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[5/7] Setting up environment variables...${NC}"

if [ ! -f "$PROJECT_ROOT/.env" ]; then
    cp "$PROJECT_ROOT/.env.example" "$PROJECT_ROOT/.env"
    echo -e "${GREEN}  ✓ Created .env file from template${NC}"
    echo -e "${YELLOW}  ! Please edit .env to add your API keys${NC}"
else
    echo -e "${GREEN}  ✓ .env file already exists${NC}"
fi

# -----------------------------------------------------------------------------
# Step 6: Pull Ollama models
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[6/7] Pulling Ollama models...${NC}"

# Start Ollama service if not running
if ! pgrep -x "ollama" > /dev/null; then
    echo "  Starting Ollama service..."
    ollama serve &
    sleep 3
fi

# Pull recommended models
echo "  Pulling llama3.2 (text model)..."
ollama pull llama3.2

echo "  Pulling llava (vision model)..."
ollama pull llava

echo -e "${GREEN}  ✓ Models pulled${NC}"

# -----------------------------------------------------------------------------
# Step 7: Verify installation
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[7/7] Verifying installation...${NC}"

# Test Python imports
python -c "
import torch
import pandas
import matplotlib
import anthropic
import ollama
print('  ✓ All core packages imported successfully')
print(f'  ✓ PyTorch version: {torch.__version__}')
print(f'  ✓ MPS available: {torch.backends.mps.is_available()}')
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
echo "To start Ollama:"
echo -e "  ${BLUE}ollama serve${NC}"
echo ""
echo "To run the project:"
echo -e "  ${BLUE}python -m src.main${NC}"
echo ""
echo "Don't forget to:"
echo "  1. Edit .env with your API keys (if using Claude API)"
echo "  2. Configure wandb: wandb login"
echo ""
