"""Generic VeOmni-xpu entry point.

Enables the XPU compatibility layer (veomni.xpu) and runs the standard
tasks/omni/train_omni.py entry. Works for any model/config supported by
VeOmni, including all DeepSeek-V4.1 checkpoints.

Usage:
    VEOMNI_XPU_COMPAT=1 python -m torch.distributed.run ... \
        tasks/omni/train_xpu.py <config.yaml> [train_omni overrides...]
"""

import os
import runpy

os.environ.setdefault("VEOMNI_XPU_COMPAT", "1")

import veomni  # noqa: F401,E402  (applies XPU patches via VEOMNI_XPU_COMPAT)

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_omni.py"),
    run_name="__main__",
)
