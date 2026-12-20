# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm#60731 at 5f0a1dd04d (Apache-2.0):
# vllm/models/deepseek_v41/amd/mono/common/gfx942.py
"""What the GLM-5.3-Flash kernel emits on gfx942 (MI300X, MI325X) beyond the shared
helpers.

The stand-ins for the gfx950 instructions gfx942 lacks are ``common.ops``'s gfx942
forms, which the kernel of this directory imports: ``mfma_bf16`` (two K 16 MFMAs),
``mfma_fp8_k128`` (four K 32 FP8 MFMAs), ``xred`` (a shuffle for the lane swaps),
``fp8_to_bf16x8``, ``fp8_pack4`` and ``fnuz_saturate``. They follow the process's
target (``common.arch.GFX942``), which ``build_flash_kernel`` asserts.

FP8 on gfx942 is FNUZ: the same bit patterns as OCP E4M3 stand for half the OCP
value, 0x80 is NaN and there is no -0. The kernel quantizes an activation against
FNUZ's largest value, 240 (``config.ACT_MAX``, as AITER's ``per_1x128`` does); the
conversion to FP8 does not saturate, so a value that is not quantized against a scale
is held to the FNUZ range first (``common.ops.fnuz_saturate``).
"""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T


def fp8_pack2(a, b):
    """Two f32 (already in range) -> their two FNUZ bytes in the low half of a dword,
    a low, rounded to nearest even; the high half is zero (``common.ops.fp8_pack4``
    packs four)."""
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False)) & 0xFFFF
