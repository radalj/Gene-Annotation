#!/usr/bin/env bash
# Resume data validation after the environment and extensions have built.
set -eo pipefail
source /etc/profile
set -u
run=${1:?Usage: finish_setup.sh RUN_DIRECTORY}
export CUDA_HOME="$run/cuda-root/usr/local/cuda-11.7"
export PATH="$run/env/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python="$run/env/bin/python"
"$python" "$run/code/prepare_data.py" --run "$run"
cd "$run/upstream"
"$python" -c 'import train, dropout_layer_norm, flash_attn; print("Original trainer and fused extensions imported successfully")'
"$python" "$run/code/validate_config.py" "$run"
touch "$run/SETUP_OK"
