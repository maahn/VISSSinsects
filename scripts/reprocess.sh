#!/bin/bash
# Season processing through one task queue drained by VISSSlib workers on SLURM
# (visssinsects.reprocess, settings in insects.processing). Runs the driver in the
# background on this host; it submits the worker jobs, fills the queue step by step and
# waits until each step is drained. A day whose task fails twice is left out of the later
# steps; the driver exits non-zero and lists those days at the end of its log.
#
#   scripts/reprocess.sh                                   # whole season, all steps, skip existing
#   scripts/reprocess.sh 20240611-20241009 --force         # redo everything
#   scripts/reprocess.sh 20240611-20241009 --force --steps track,rotation,match,level3   # rematch
#   scripts/reprocess.sh 20240611-20241009 --force --steps bodywing,track,rotation,match,level3
#   scripts/reprocess.sh 20240616 --steps quicklook --force
#
# Workers stop taking new tasks once the file STOP exists in the queue directory.

REPO=$(cd "$(dirname "$0")/.." && pwd)
SETTINGS=$REPO/config/auwald_insects.yaml
CASE=${1:-20240611-20241009}
shift
PYTHON=/projekt4/ag_maahn/mmaahn/miniforge/envs/py313/bin/python
LOG=/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/logs/reprocess-$(date -u +%Y%m%d-%H%M%S).log

echo "visssinsects $(git -C $REPO rev-parse --short HEAD), log $LOG"
cd $REPO
PYTHONPATH=$REPO/src nohup $PYTHON -m visssinsects reprocess $SETTINGS $CASE "$@" > $LOG 2>&1 &
echo "driver PID $!"
