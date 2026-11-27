#!/usr/bin/env bash
# Evaluate saved upstream checkpoints with CPU FFTs when GPU cuFFT is unstable.
#SBATCH --job-name=paper_test_metrics_cpu
#SBATCH --account=adelab
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-11%1
set -eo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
set -u
module load python/3.12.9
run=${1:?Usage: evaluate_sweep_candidate_cpu.sh RUN_DIRECTORY cohn|ensembl}
benchmark=${2:?}
index=${SLURM_ARRAY_TASK_ID:?Submit as an array}
[[ "$benchmark" == cohn || "$benchmark" == ensembl ]]
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PAPER_EVAL_DEVICE=cpu
export CUDA_HOME="$run/cuda-root/usr/local/cuda-11.7"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$run/code:$run/upstream:${PYTHONPATH:-}"
cd "$run/upstream"
exec "$run/env/bin/python" "$run/code/evaluate_candidate.py" "$run" "$benchmark" "$index"
