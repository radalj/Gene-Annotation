"""Unpack a hash-pinned CUDA 11.7 toolkit into the run directory without root."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request


PACKAGES = {
    "cuda-nvcc-11-7_11.7.99-1_amd64.deb": "0ac1d895a2b48f9c0f340c8f6ce8449ed8f3b56ad033aed99f7a2365cd27d10e",
    "cuda-cudart-dev-11-7_11.7.99-1_amd64.deb": "009bcb79e737118f79d21e6e429ec13e746f2385bc3dc08967ed6e9b259c198c",
    "cuda-cudart-11-7_11.7.99-1_amd64.deb": "0d33b2d7202ef3cd1eba215ff1c16c91202a1e980613d6767c959ed0112e3dc7",
    "cuda-driver-dev-11-7_11.7.99-1_amd64.deb": "1547acec47fc8177c15a6281d305d8369a0dc09e65cce32969103ff587c2a0f9",
    "cuda-cccl-11-7_11.7.91-1_amd64.deb": "6b0f572c4eadf2088059191c4e33feee4f7b5b69e228487f36da4f165ebcaab0",
    "libcublas-dev-11-7_11.10.3.66-1_amd64.deb": "a4f6013d055ae1b990cfbc1b96497c9b8d9889974b61c8bdae1edbcdbcda0ce5",
    "libcusparse-dev-11-7_11.7.4.91-1_amd64.deb": "c8b00519f8fc3d207d32aa79a0d84077c7e28eb52fcedc44e6c2c7bbe00455d6",
    "libcusolver-dev-11-7_11.4.0.1-1_amd64.deb": "bcea3e78da155399cc3b81d51c10294759098b65ebb837c333d924fecb666147",
    "libcurand-dev-11-7_10.2.10.91-1_amd64.deb": "6db6a38a9423dd3698fe3a3a4433910b28d6668cb0b2bc38ff61ffdbf86169b5",
}


def prepare(run):
    packages = run / "cuda-packages"
    packages.mkdir(exist_ok=True)
    for name, expected in PACKAGES.items():
        path = packages / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            url = f"https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/{name}"
            with urllib.request.urlopen(url, timeout=180) as source, path.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"CUDA package checksum mismatch: {name}")
        subprocess.run(["dpkg-deb", "-x", str(path), str(run / "cuda-root")], check=True)
    (run / "cuda_packages.json").write_text(json.dumps(PACKAGES, indent=2) + "\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
