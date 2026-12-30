# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash monokernels (RFC #43949): the spec and its SGLang glue in
``spec``, and the kernel and host runner of each ISA in its directory: ``gfx950``
(MI355X) and ``gfx942`` (MI300X). A process runs one of them, picked here once
(``ISA``).

Adapted from vLLM's GLM-5.3-Flash MonoKernel decode (vllm-project/vllm at
ca328e297b, Apache-2.0), whose kernel comes from ROCm/aiter#6173 at c39b56c36
(Apache-2.0, Copyright (c) 2025 FlyDSL Project Contributors); each file names its
origin.
"""

import importlib

from sgl_amd_mono.common.arch import GFX942

# The ISA directory this process's launches come from. ``common/arch.py`` names the
# target once at import (the device's, or SGLANG_AMD_MONO_ARCH for a build without it)
ISA = "gfx942" if GFX942 else "gfx950"


def isa_module(name: str):
    """This process's ISA directory's module ``name`` (``gfx950/`` or ``gfx942/``)."""
    return importlib.import_module(f"{__name__}.{ISA}.{name}")
