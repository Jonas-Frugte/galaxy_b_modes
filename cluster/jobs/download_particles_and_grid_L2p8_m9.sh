#!/bin/bash
# One array task per snapshot: all 41 snapshots with z = 0.0, 0.05, ..., 2.0, at most 11 running at once.
# Submit all:        qsub download_particles_and_grid_L2p8_m9.sh
# Submit a subset:   qsub -t 1-2 download_particles_and_grid_L2p8_m9.sh    (task t = snapshot 79 - t, at z = 0.05 * (t - 1))
#$ -N particles_grid
#$ -t 1-41
#$ -tc 11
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

SNAPSHOT=$((79 - SGE_TASK_ID))

source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate b-modes

cd /nethome/frugt001/galaxy_b_modes/cluster/scripts

python3 -u download_particles_and_grid.py L2p8_m9 $SNAPSHOT
