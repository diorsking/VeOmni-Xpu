# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lazy loader for the okeanos_dl fused mHC XPU kernels."""

from __future__ import annotations

import torch

_BACKEND = None
_CHECKED = False

_REQUIRED_OPS = (
    "mhc_proj_rms_compute_h_forward",
    "mhc_proj_rms_compute_h_backward",
    "mhc_sinkhorn_forward",
    "mhc_sinkhorn_backward",
    "mhc_aggregate_forward",
    "mhc_aggregate_backward",
    "mhc_post",
    "mhc_post_backward",
)


def fused_mhc_backend():
    """Return ``okeanos_dl.megatron.mhc`` when its native ops are available."""
    global _BACKEND, _CHECKED
    if _CHECKED:
        return _BACKEND
    if not torch.cuda.is_available():
        return None
    try:
        import okeanos_dl
        from okeanos_dl.megatron import mhc as okeanos_mhc
    except ImportError:
        okeanos_mhc = None
    else:
        okeanos_dl._native.load()
        if not okeanos_mhc._custom_ops_available(*_REQUIRED_OPS):
            okeanos_mhc = None
    _CHECKED = True
    _BACKEND = okeanos_mhc
    return _BACKEND

