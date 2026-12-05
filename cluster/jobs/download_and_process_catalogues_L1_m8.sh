#!/bin/bash
#SBATCH --job-name=download_and_process_L1_m8
#SBATCH --output=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/download_and_process_L1_m8.out
#SBATCH --error=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/download_and_process_L1_m8.err
#SBATCH --time=72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=j.s.a.frugte@uu.nl

set -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate b-modes

cd /nethome/frugt001/galaxy_b_modes/cluster/scripts

# n_shells_lightcone (79) is the L2p8_m9 default, unconfirmed for L1_m8 -- update if it differs
python3 -u process_observers.py L1_m8 0 1 60 79
