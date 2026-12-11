#!/usr/bin/env bash
# Download the FinQA dataset (MIT licence, Chen et al. 2021) into data/raw/
set -e
mkdir -p "$(dirname "$0")/../data/raw"
cd "$(dirname "$0")/../data/raw"
for s in train dev test; do
  curl -sSL -o "$s.json" "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/$s.json"
done
echo "FinQA downloaded to data/raw/"
