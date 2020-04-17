#!/usr/bin/env bash
# convenience wrapper around train.py
set -e
CONFIG="${1:-configs/default.yaml}"
echo "training with $CONFIG"
python -m src.train --config "$CONFIG"
