#!/bin/bash
# Build script for Render deployment
set -e

# Install Python deps
pip install -r backend/requirements.txt

# Build React dashboard
cd dashboard
npm install
npm run build
cd ..

echo "Build complete!"
