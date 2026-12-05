#!/bin/bash
#SBATCH --job-name=network_test
#SBATCH --output=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/network_test.out
#SBATCH --error=/nethome/frugt001/galaxy_b_modes/cluster/jobs/logs/network_test.err
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G

source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate b-modes

cd /nethome/frugt001/galaxy_b_modes
python3 -c "import hdfstream; r=hdfstream.open('cosma','/'); print('network OK', r['FLAMINGO'])"
