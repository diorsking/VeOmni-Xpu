"""Backward-compatible alias for the generic VeOmni-xpu entry point.

Prefer tasks/omni/train_xpu.py (or the standard tasks/omni/train_omni.py with
VEOMNI_XPU_COMPAT=1).
"""

import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_xpu.py"),
    run_name="__main__",
)
