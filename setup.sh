#!/bin/bash

# Setup script for Vertex AI RAG project with conda

echo "Creating conda environment 'vertex-rag'..."
conda env create -f environment.yml

echo ""
echo "Activating environment..."
conda activate vertex-rag

echo ""
echo "Installing system dependencies for PDF processing..."
# For Ubuntu/Debian
if command -v apt-get &> /dev/null; then
    sudo apt-get update
    sudo apt-get install -y poppler-utils
# For macOS
elif command -v brew &> /dev/null; then
    brew install poppler
# For RHEL/CentOS/Fedora
elif command -v yum &> /dev/null; then
    sudo yum install -y poppler-utils
fi

echo ""
echo "Registering Jupyter kernel..."
python -m ipykernel install --user --name vertex-rag --display-name "Python (vertex-rag)"

echo ""
echo "✅ Setup complete!"
echo ""
echo "To activate the environment, run:"
echo "  conda activate vertex-rag"
echo ""
echo "To start Jupyter:"
echo "  jupyter notebook"
echo ""
echo "Make sure to select the 'Python (vertex-rag)' kernel in your notebook."
