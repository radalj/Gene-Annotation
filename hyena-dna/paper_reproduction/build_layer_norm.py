"""Build the original norm kernels needed for width 128, without editing them.

The pinned ln_api.cpp rounds hidden widths <=1536 up to a multiple of 256.
Both ordinary and parallel residual variants are retained for that kernel size.
"""
import hashlib
import json
import os
from pathlib import Path
import runpy

import torch.utils.cpp_extension as extensions


original_extension = extensions.CUDAExtension


def width_256_extension(*args, **kwargs):
    targets = [path for path in kwargs["sources"] if path == "ln_api.cpp" or path.endswith("_256.cu")]
    assert set(targets) == {"ln_api.cpp", "ln_fwd_256.cu", "ln_bwd_256.cu", "ln_parallel_fwd_256.cu", "ln_parallel_bwd_256.cu"}
    kwargs["sources"] = targets
    manifest = {"model_width": 128, "dispatch_width": 256, "kernel_sources_edited": False,
        "sources_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in targets}}
    (Path(os.environ["PAPER_RUN"]) / "layer_norm_build_targets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return original_extension(*args, **kwargs)


extensions.CUDAExtension = width_256_extension
runpy.run_path("setup.py", run_name="__main__")
