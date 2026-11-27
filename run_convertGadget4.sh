#!/bin/bash
#SBATCH -J An_test0
#SBATCH -A ehpc377
#SBATCH -q gp_ehpc
#SBATCH --cpus-per-task=112
#SBATCH --ntasks=1
#SBATCH --time=48:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=santi.roca_fabrega@fysik.lu.se
module load miniforge
module load gsl
module load hdf5
source /gpfs/apps/MN5/GPP/MINIFORGE/24.3.0-0/etc/profile.d/conda.sh
conda activate yt_py3.12
cd /gpfs/projects/ehpc377/HARKONENS/Analysis || exit 1

srun  $CONDA_PREFIX/bin/python3.12 RAMSES_to_Gadget4.py

#snapshots_concatenate snapshot_gas.hdf5 snapshot_dm.hdf5 snapshot_stars.hdf5 -o snapshot.hdf5
