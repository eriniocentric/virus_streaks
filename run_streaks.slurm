#!/bin/bash
# Slurm array job: each task processes every N-th shot of the list, N = array size.
# Edit the paths and the partition/account lines for your cluster, then:
#     ls /path/to/release/*.h5 > shots.txt
#     sbatch run_streaks.slurm
# When all tasks have finished, merge the per-shot outputs into one catalog:
#     python run_streaks.py --merge-only $OUTDIR
#SBATCH -J virus_streaks
#SBATCH -o logs/streaks_%A_%a.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8                 # cores per task (processes run in parallel inside a task)
#SBATCH -t 12:00:00
#SBATCH --array=0-19         # 20 tasks
##SBATCH -p normal           # partition (TACC: e.g. normal / skx)
##SBATCH -A your_allocation

set -euo pipefail
CODE=$HOME/virus_streaks            # where you cloned or unpacked the code
OUTDIR=$SCRATCH/virus_streaks_out   # results (per-shot FITS, plots, catalog)
LIST=$CODE/shots.txt                # one .h5 path per line

mkdir -p "$OUTDIR" logs
# module load python3                # if your cluster needs it
# source $HOME/venvs/streaks/bin/activate

# each process holds one shot (band fluxes + fibre table, read in chunks); if a task runs out of memory, lower -c
python "$CODE/run_streaks.py" --filelist "$LIST" --outdir "$OUTDIR" \
    --nproc "${SLURM_CPUS_PER_TASK:-8}" --plots --no-merge \
    --shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}"
