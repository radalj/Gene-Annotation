#!/usr/bin/env bash
# CPU setup job. Compile the authors' pinned FlashAttention and fused layer norm.
set -eo pipefail
source /etc/profile
module load python/3.12.9
set -u
run=${1:?Usage: setup.sh RUN_DIRECTORY}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MAX_JOBS=4
# Use the toolkit matching PyTorch's cu117 wheels, independently of site modules.
export CUDA_HOME="$run/cuda-root/usr/local/cuda-11.7"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST='7.0;7.5;8.0;8.6'
export UV_PYTHON_INSTALL_DIR="$run/python"
export UV_PYTHON_BIN_DIR="$run/python-bin"
export UV_CACHE_DIR="$run/uv-cache"
export TMPDIR="$run/tmp"
mkdir -p "$TMPDIR" "$run/bootstrap" "$run/upstream" "$run/data" "$run/vendor"
cd "$run"
"$HOME/vqvae-gpu/bin/python" "$run/code/prepare_cuda.py" "$run"
"$CUDA_HOME/bin/nvcc" --version
mkdir -p "$run/toolchain/packages"
if [[ ! -x "$run/toolchain/usr/bin/g++-11" ]]; then
    (
        cd "$run/toolchain/packages"
        apt-get download gcc-11 g++-11 cpp-11 gcc-11-base libgcc-11-dev libstdc++-11-dev
        for package in *.deb; do dpkg-deb -x "$package" "$run/toolchain"; done
    )
fi
export CC="$run/toolchain/usr/bin/gcc-11"
export CXX="$run/toolchain/usr/bin/g++-11" CUDAHOSTCXX="$run/toolchain/usr/bin/g++-11"
mkdir -p "$run/toolchain/usr/lib/x86_64-linux-gnu"
cp -L /usr/lib/x86_64-linux-gnu/libstdc++.so.6 "$run/toolchain/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
"$CXX" --version
printf '#include <iostream>\nint main(){std::cout << "compiler OK\\n";}\n' > "$TMPDIR/compiler_check.cpp"
"$CXX" "$TMPDIR/compiler_check.cpp" -o "$TMPDIR/compiler_check"
"$TMPDIR/compiler_check"
printf '%s\n' '099c1c93b23f8c782a719ee5164758b6dbda7a3d1990cb85bbda1085f0364475  upstream.tar.gz' | sha256sum -c
tar -xzf upstream.tar.gz -C upstream
if [[ ! -x "$run/bootstrap/bin/uv" ]]; then
    "$HOME/vqvae-gpu/bin/python" -m pip install --target "$run/bootstrap" 'uv==0.9.13'
fi
uv="$run/bootstrap/bin/uv"
"$uv" python install 3.10.19
if [[ ! -x "$run/env/bin/python" ]]; then
    "$uv" venv --seed --python 3.10.19 "$run/env"
fi
python="$run/env/bin/python"
export PATH="$run/env/bin:$PATH"
"$uv" pip install --python "$python" --index-url https://download.pytorch.org/whl/cu117 \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
    'torch==1.13.1+cu117' 'torchvision==0.14.1+cu117' 'torchtext==0.14.1'
"$uv" pip install --python "$python" -r "$run/code/requirements.txt"
if [[ ! -d "$run/vendor/flash-attention/.git" ]]; then
    git init "$run/vendor/flash-attention"
    git -C "$run/vendor/flash-attention" remote add origin https://github.com/HazyResearch/flash-attention.git
fi
git -C "$run/vendor/flash-attention" fetch --depth=1 origin 9818f85fee29ac6b60c9214bce841f8109a18b1b
git -C "$run/vendor/flash-attention" checkout --detach FETCH_HEAD
git -C "$run/vendor/flash-attention" submodule update --init --depth=1
"$uv" pip install --python "$python" --no-build-isolation "$run/vendor/flash-attention"
mkdir -p "$run/wheels"
(
    cd "$run/vendor/flash-attention/csrc/layer_norm"
    PAPER_RUN="$run" "$python" "$run/code/build_layer_norm.py" bdist_wheel --dist-dir "$run/wheels"
)
"$uv" pip install --python "$python" "$run"/wheels/dropout_layer_norm-*.whl
"$python" -m pip freeze > "$run/environment.txt"
git -C "$run/vendor/flash-attention" rev-parse HEAD > "$run/flash_attention_commit.txt"
git -C "$run/vendor/flash-attention" submodule status --recursive > "$run/flash_attention_submodules.txt"
(cd "$run/upstream"; find . -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum) > "$run/upstream_source_sha256sums.txt"
cp "$HOME/Gene-Annotation/regulatory-runs/run_SKYqEq/data/weights.ckpt" "$run/data/weights.ckpt"
printf '%s\n' '1aab9cfb42b3c8deb60dfec94cc8df9dcacbe3a23b8e346e3c18cec3b764b0ad  data/weights.ckpt' | sha256sum -c
"$python" "$run/code/prepare_data.py" --run "$run"
cd "$run/upstream"
"$python" -c 'import train; import dropout_layer_norm; import flash_attn; print("Original trainer and fused extensions imported successfully")'
"$python" "$run/code/validate_config.py" "$run"
touch "$run/SETUP_OK"
