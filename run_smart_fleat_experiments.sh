#!/bin/bash
# Runs all Smart FLEAT experiments sequentially.
# Expected total duration: 5-15 minutes depending on hardware.
# Run from the repository root directory.

set -e

echo "=== Smart FLEAT Experiments ==="
echo ""

echo "[1/4] Running full pipeline experiment (SmartFLEAT vs FedAvg vs MC2MKP vs MarIn)..."
python3 experiment_smart_fleat_full_pipeline.py
echo "  Done. Output: results_smart_fleat_full_pipeline.csv"
echo ""

echo "[2/4] Running DETA-PS threshold sweep experiment..."
python3 experiment_deta_ps.py
echo "  Done. Output: results_experiment_deta_ps.csv"
echo ""

echo "[3/4] Running EPGA gradient aggregation experiment..."
python3 experiment_epga.py
echo "  Done. Output: results_experiment_epga.csv"
echo ""

echo "[4/4] Running PFTS prediction accuracy experiment..."
python3 experiment_pfts.py
echo "  Done. Output: results_experiment_pfts.csv"
echo ""

echo "=== All Smart FLEAT experiments complete ==="
echo "Run analysis with:"
echo "  python3 smart_fleat_results/Analysis\\ of\\ smart_fleat.py"
