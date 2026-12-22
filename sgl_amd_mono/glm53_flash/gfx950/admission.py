# SPDX-License-Identifier: Apache-2.0
"""What the gfx950 launches of GLM-5.3-Flash serve: the values ``spec.py`` reads
from its ISA's directory (``isa_module("admission")``), where another ISA's differ
(``gfx942/admission.py``)."""

from __future__ import annotations

# kernel widths; a step of fewer rows runs at the next width, the rest pad rows
# (12: two MTP5 or three MTP3 requests)
WIDTHS = (2, 4, 8, 12, 16)
# above this width the MoE runs expert-major (``FlashBuild.grouped``)
GROUPED_FROM = 9
ROWS = tuple(range(1, max(WIDTHS) + 1))
TP_SIZES = (2, 4, 8)
# the rows a step runs on the kernels at most at this TP size: at TP2 a sparse-
# attention launch of 8 rows does not fit the LDS, so wider steps run the model's
# forward
TP_MAX_ROWS = {2: 4}
# the layer kinds (``_Layer.kind``) that run as launches: all three
LAUNCHED = ("dense", "kda", "dsa")
# every expert is sliced by TP: the launches take no part in expert parallel
EXPERT_PARALLEL = False
