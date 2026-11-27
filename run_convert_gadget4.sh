#!/bin/bash
#SBATCH -J ramses_to_g4
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

# Usage:
#   sbatch run_convert_gadget4.sh /path/to/output_00060 -o /path/to/snapshot_00060.hdf5
#   sbatch run_convert_gadget4.sh /path/to/output_0006* --out-dir /path/to/out

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <ramses-to-gadget4 arguments...>" >&2
    exit 1
fi

CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate ramses_to_gadget4

srun ramses-to-gadget4 --verify -v "$@"
