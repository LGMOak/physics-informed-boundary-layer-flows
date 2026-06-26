#!/bin/bash
# Minimal script to run XFOIL and generate inviscid Cp data

# Default parameters (NACA 0012 at alpha = 0.0) if none are passed in
NACA=${1:-"0012"}
ALPHA=${2:-"0.0"}
OUT_FILE="cp_naca${NACA}_alpha${ALPHA}.txt"

# Feed the commands directly into the interactive XFOIL CLI
xfoil << EOF
NACA $NACA
PANE
OPER
ITER 100
ALFA $ALPHA
CPWR $OUT_FILE

QUIT
EOF

echo "Saved reference data to $OUT_FILE"