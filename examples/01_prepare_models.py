"""Create the models used by the examples, in <repo>/models/.

Usage:
    python examples/01_prepare_models.py            # tiny + resnet18 (small)
    python examples/01_prepare_models.py tinyllama  # ~2 GB download, takes a while
    python examples/01_prepare_models.py all

Requires: pip install -e ".[export]"  (for resnet18 / tinyllama, which use optimum-cli)
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops

MODELS = Path(__file__).resolve().parent.parent / "models"


def make_tiny() -> None:
    """Parameter -> MatMul(Constant) -> Add(Constant) -> Result, saved uncompressed so
    that Constants feed the operations directly (as in the assignment's pictures)."""
    param = ops.parameter([1, 768], np.float32, name="input")
    w = ops.constant(np.zeros((768, 1024), np.float32), name="w")
    mm = ops.matmul(param, w, False, False)
    mm.set_friendly_name("mm")
    bias = ops.constant(np.zeros((1, 1024), np.float32), name="bias")
    add = ops.add(mm, bias)
    add.set_friendly_name("add")
    model = ov.Model([ops.result(add, name="output")], [param], "tiny")
    MODELS.mkdir(exist_ok=True)
    ov.save_model(model, str(MODELS / "tiny.xml"), compress_to_fp16=False)
    print(f"created {MODELS / 'tiny.xml'}")

def make_shared() -> None:
    """One Constant (w) feeds two MatMuls: demonstrates the (shared: <id>) marker."""
    param = ops.parameter([1, 64], np.float32, name="input")
    w = ops.constant(np.zeros((64, 64), np.float32), name="w")
    mm1 = ops.matmul(param, w, False, False)
    mm1.set_friendly_name("mm1")
    mm2 = ops.matmul(mm1, w, False, False)
    mm2.set_friendly_name("mm2")
    model = ov.Model([ops.result(mm2, name="output")], [param], "shared")
    MODELS.mkdir(exist_ok=True)
    ov.save_model(model, str(MODELS / "shared.xml"), compress_to_fp16=False)
    print(f"created {MODELS / 'shared.xml'}")

def export_with_optimum(hf_name: str, target: str, extra: list[str]) -> None:
    exe = shutil.which("optimum-cli")
    if exe is None:
        sys.exit('optimum-cli not found. Run: python -m pip install -e ".[export]"')
    cmd = [exe, "export", "openvino", "--model", hf_name, *extra,
           "--weight-format", "fp16", str(MODELS / target)]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def make_resnet18() -> None:
    export_with_optimum("microsoft/resnet-18", "resnet18", ["--task", "image-classification"])


def make_tinyllama() -> None:
    export_with_optimum("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "tinyllama", [])


BUILDERS = {"tiny": make_tiny, "shared": make_shared, "resnet18": make_resnet18, "tinyllama": make_tinyllama}


def main() -> None:
    wanted = sys.argv[1:] or list(BUILDERS)
    if wanted == ["all"]:
        wanted = list(BUILDERS)
    for name in wanted:
        if name not in BUILDERS:
            sys.exit(f"unknown model '{name}'. Choose from: {', '.join(BUILDERS)}, all")
        BUILDERS[name]()


if __name__ == "__main__":
    main()