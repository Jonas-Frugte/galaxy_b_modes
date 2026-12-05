#!/bin/bash
#SBATCH --job-name=download_and_process
#SBATCH --output=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/download_and_process.out
#SBATCH --error=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/download_and_process.err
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

# remove old resolved subhalos so they are rebuilt with the new fields (process_resolved_subhalos skips existing ones)
rm -rf /scratch/frugt001/L2p8_m9/real_cat_*/shells_resolved.hdf5 /scratch/frugt001/L2p8_m9/real_cat_*/shells_resolved_parts

python3 -u process_observers.py L2p8_m9 0 7
