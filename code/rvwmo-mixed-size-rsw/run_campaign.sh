#!/bin/sh
# Every model on every generated test, as in the paper (a bit over an hour on two cores).
set -e
cd "$(dirname "$0")"
export NPROC=2 TMO=600
MODELS=ax,axL,axLfix,axP,axPfix,axS,opM,opR python3 search.py family4
MODELS=ax,axL,axLfix,axP,axPfix,axS,opM,opR,opMx python3 search.py random 3000 7
MODELS=ax,axL,axLfix,axP,axPfix,axS,opM,opR python3 search.py family
