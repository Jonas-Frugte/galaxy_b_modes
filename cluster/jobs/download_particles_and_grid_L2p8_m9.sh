#!/bin/bash
# One array task per snapshot: all 41 snapshots with z = 0.0, 0.05, ..., 2.0, at most 11 running at once.
# Submit all:        sbatch download_particles_and_grid_L2p8_m9.sh
# Submit a subset:   sbatch --array=1-2 download_particles_and_grid_L2p8_m9.sh    (task t = snapshot 79 - t, at z = 0.05 * (t - 1))
#SBATCH --job-name=particles_grid
#SBATCH --array=1-41%11
#SBATCH --output=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/particles_grid.%a.out
#SBATCH --error=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/particles_grid.%a.err
#SBATCH --time=72:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=j.s.a.frugte@uu.nl

set -e

SNAPSHOT=$((79 - SLURM_ARRAY_TASK_ID))

source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate b-modes

cd /nethome/frugt001/galaxy_b_modes/cluster/scripts

python3 -u download_particles_and_grid.py L2p8_m9 $SNAPSHOT
