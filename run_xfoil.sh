#!/bin/bash

# 1. Run the Symmetric Case
xfoil << EOF
LOAD data/foil_symmetric.dat
PANE
OPER
PACC
data/xfoil_polar_symmetric.txt

ALFA 0.0
CPWR data/xfoil_cp_symmetric.txt
PACC
QUIT
EOF

# 2. Run the Cambered Case
xfoil << EOF
LOAD data/foil_cambered.dat
PANE
OPER
PACC
data/xfoil_polar_cambered.txt

ALFA 0.0
CPWR data/xfoil_cp_cambered.txt
PACC
QUIT
EOF