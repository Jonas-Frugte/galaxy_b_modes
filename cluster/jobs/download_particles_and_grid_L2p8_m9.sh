#!/bin/bash
# One array task per snapshot (z = 0.0, 0.2, ..., 2.0), all 11 run at the same time.
# Submit all:        qsub download_particles_and_grid_L2p8_m9.sh
# Submit a subset:   qsub -t 1-2 download_particles_and_grid_L2p8_m9.sh    (task 1 = snapshot 78, 2 = 74, ...)
#$ -N particles_grid
#$ -t 1-11
#$ -o /nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/particles_grid.$TASK_ID.out
#$ -e /nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/particles_grid.$TASK_ID.err
#$ -q itf-fat.q
#$ -l h_rt=72:00:00
#$ -l h_vmem=32G
#$ -cwd
#$ -V
#$ -m ae
#$ -M j.s.a.frugte@uu.nl

set -e

SNAPSHOTS=(78 74 70 66 62 58 54 50 46 42 38)
SNAPSHOT=${SNAPSHOTS[$((SGE_TASK_ID - 1))]}

source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate b-modes

cd /nethome/frugt001/galaxy_b_modes/cluster/scripts

python3 -u download_particles_and_grid.py L2p8_m9 $SNAPSHOT
