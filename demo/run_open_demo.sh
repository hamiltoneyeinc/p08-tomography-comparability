#!/usr/bin/env bash
# Open reproducibility replay guide for Project P08 (Lane B open benchmark).
set -euo pipefail
echo "See lean/ and sim/ directories to replay Lean 4.12.0 certificates and JAX 6-DOF verification."
python3 demo/toy_csv_comparator.py
