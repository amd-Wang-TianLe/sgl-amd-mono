# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 monokernels (RFC #43949): the spec and its SGLang glue in ``spec``, and
each ISA's kernel and host runner in its directory: ``gfx950`` (MI355X), where every
layer is a launch from the step's tokens, and ``gfx942`` (MI300X), where every layer
is a launch too, from the step's tokens or from SGLang's embedding rows, or only the
layers that reuse a top-k where a launch cannot share SGLang's index key cache
(``mixed``).

The kernel comes from ROCm/aiter#6173 at 56d6390def (Apache-2.0, Copyright (c)
2025 FlyDSL Project Contributors); each file names its origin.
"""

import importlib

from sgl_amd_mono.common.arch import GFX942

# The ISA directory this process builds from, picked once from the target: the spec
# and the check take their kernels, layouts and host runner through ``isa``
ISA = "gfx942" if GFX942 else "gfx950"


def isa(name: str):
    """This ISA's module ``name`` (``gfx950/<name>.py`` or ``gfx942/<name>.py``)."""
    return importlib.import_module(f"{__name__}.{ISA}.{name}")
