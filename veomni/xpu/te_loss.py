# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Lazy loader for TransformerEngine XPU cross-entropy."""

from __future__ import annotations

import torch

_PARALLEL_CE = None
_CHECKED = False


def te_parallel_cross_entropy():
    """Return ``parallel_cross_entropy`` when TE is available, else None."""
    global _PARALLEL_CE, _CHECKED
    if _CHECKED:
        return _PARALLEL_CE
    if not torch.cuda.is_available():
        return None
    try:
        from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy
    except ImportError:
        fn = None
    else:
        fn = parallel_cross_entropy
    _CHECKED = True
    _PARALLEL_CE = fn
    return _PARALLEL_CE

