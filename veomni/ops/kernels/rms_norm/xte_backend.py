# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Lazy loader for TransformerEngine XPU RMSNorm kernels."""

from __future__ import annotations

import torch

_KERNELS = None
_CHECKED = False


def te_rmsnorm_kernels():
    """Return ``(rmsnorm_fwd, rmsnorm_bwd)`` when the TE extension is available."""
    global _KERNELS, _CHECKED
    if _CHECKED:
        return _KERNELS
    if not torch.cuda.is_available():
        return None
    try:
        import transformer_engine.pytorch  # noqa: F401  (loads the TE extension)
        from transformer_engine_torch import rmsnorm_bwd, rmsnorm_fwd
    except ImportError:
        kernels = None
    else:
        kernels = (rmsnorm_fwd, rmsnorm_bwd)
    _CHECKED = True
    _KERNELS = kernels
    return _KERNELS

