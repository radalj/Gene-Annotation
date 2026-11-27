#!/usr/bin/env bash
set -eo pipefail
source /etc/profile
set -u
run=${1:?Usage: run.sh RUN_DIRECTORY cohn|ensembl smoke|train|config-check}
benchmark=${2:?}
mode=${3:?}
export PAPER_RUN="$run" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1
export CUDA_HOME="$run/cuda-root/usr/local/cuda-11.7"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONPATH="$run/code:$run/upstream:${PYTHONPATH:-}"
test -f "$run/SETUP_OK"
python="$run/env/bin/python"
index=${SLURM_ARRAY_TASK_ID:-0}
mapfile -t settings < <("$python" - "$run/code/candidates.json" "$index" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))[int(sys.argv[2])]
for key in ("name", "lr", "batch", "weight_decay", "embed_dropout", "resid_dropout", "rc_aug"):
    print(str(c[key]).lower())
PY
)
test "${#settings[@]}" -eq 7
name=${settings[0]}
if [[ "$benchmark" == cohn ]]; then
    dataset=human_enhancers_cohn
    length=500
elif [[ "$benchmark" == ensembl ]]; then
    dataset=human_enhancers_ensembl
    length=573
else
    exit 2
fi
out="$run/$benchmark/$name"
extra=()
if [[ "$mode" == smoke ]]; then
    out="$run/$benchmark/smoke"
    extra+=(trainer.max_epochs=1 trainer.limit_train_batches=3 trainer.limit_val_batches=2)
elif [[ "$mode" == config-check ]]; then
    out="$run/config_checks/$benchmark/$name"
    extra+=(train.gpu_mem=0)
elif [[ "$mode" != train ]]; then
    exit 2
else
    test -f "$run/$benchmark/SMOKE_OK"
fi
mkdir -p "$out"
# Never silently resume/overwrite a prior experiment.
if [[ "$mode" != config-check ]]; then
    test ! -e "$out/started_job.txt"
fi
cd "$run/upstream"
args=(--config-path "$run/upstream/configs"
    wandb=null experiment=hg38/genomic_benchmark
    "dataset.dataset_name=$dataset" "dataset.dest_path=$run/data/genomic_benchmark"
    "dataset.max_length=$length" model.layer.l_max=1026
    "dataset.batch_size=${settings[2]}" "optimizer.lr=${settings[1]}"
    "optimizer.weight_decay=${settings[3]}" "model.embed_dropout=${settings[4]}"
    "model.resid_dropout=${settings[5]}" "dataset.rc_aug=${settings[6]}"
    "train.pretrained_model_path=$run/data/weights.ckpt" train.seed=2222
    "hydra.run.dir=$out" hydra.job.chdir=true
    "callbacks.model_checkpoint.dirpath=$out/checkpoints"
    "+callbacks.paper_audit.output=$out" +trainer.enable_progress_bar=false
    "${extra[@]}")
printf '%q ' "$python" "$run/code/run_upstream.py" "${args[@]}" > "$out/command.sh"
printf '\n' >> "$out/command.sh"
"$python" "$run/code/run_upstream.py" "${args[@]}" --cfg job --resolve > "$out/resolved_config.yaml"
if [[ "$mode" == config-check ]]; then
    exit 0
fi
(set -o noclobber; printf '%s\n' "${SLURM_JOB_ID:-manual}" > "$out/started_job.txt")
"$python" "$run/code/run_upstream.py" "${args[@]}"
test -s "$out/result.json"
if [[ "$mode" == smoke ]]; then
    touch "$run/$benchmark/SMOKE_OK"
fi
