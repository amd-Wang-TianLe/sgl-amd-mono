"""The DeepSeek-V4-Pro servers the serving tests launch: MI355X, TP8, with DSpark
(verify steps of 7 rows a request), as InferenceX's agentic recipe serves it
(``dsv4-fp4-mi355x-sglang-agentic-mtp``)."""

import os

MODEL = os.environ.get("DEEPSEEK_V4_PRO_MODEL_PATH", "deepseek-ai/DeepSeek-V4-Pro-0813")
# where SGLang looks for a DSpark draft that is a folder of the target's checkpoint
DRAFT_SUBFOLDER = "dspark"


def draft_checkpoint_problem(model_path: str = MODEL):
    """Why a server of this recipe cannot start on ``model_path``, or None.

    The recipe names no draft checkpoint, so SGLang has to find the DSpark draft with
    the target's (``srt/arg_groups/speculative_hook.py``, ``_handle_dspark``): the
    target's config marks a bundled draft (``checkpoint_bundles_dspark_draft``: its
    ``dspark_*`` keys, as deepseek-ai/DeepSeek-V4-Pro-0813 has them), or the checkpoint
    has a ``dspark/`` subfolder with a config of its own; else SGLang refuses the
    server. A local directory is looked at here, with SGLang's own loader and rule, so
    that a job whose variable names a checkpoint without the draft says so before it
    loads one. A Hub name, and a directory whose config SGLang's loader does not read,
    are left to SGLang."""
    if not os.path.isdir(model_path):
        return None
    if os.path.isfile(os.path.join(model_path, DRAFT_SUBFOLDER, "config.json")):
        return None
    from sglang.srt.hf_transformers import get_config
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
    )

    try:  # the target's config as the server loads it (the recipe trusts remote code)
        bundled = checkpoint_bundles_dspark_draft(
            get_config(model_path, trust_remote_code=True)
        )
    except Exception:  # noqa: BLE001 (not for this check to say: the server will)
        return None
    if bundled:
        return None
    return (
        "DEEPSEEK_V4_PRO_MODEL_PATH has to name a checkpoint that carries the DSpark "
        "draft (for example deepseek-ai/DeepSeek-V4-Pro-0813): the recipe passes no "
        f"--speculative-draft-model-path, and {model_path} neither marks a bundled "
        f"draft in its config (dspark_* keys) nor has a {DRAFT_SUBFOLDER}/ subfolder "
        "with a config.json"
    )


ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_ROCM700A": "0",
    # aiter's MoE with MXFP8 activations at every row count (A8W4): the kernels' numerics
    "AITER_BF16_FP8_MOE_BOUND": "0",
    # the unified FP8 KV cache and the attention's weight layouts
    "SGLANG_HACK_FLASHMLA_BACKEND": "unified_kv_triton",
    "SGLANG_DSV4_UNIFIED_KV_FP8": "1",
    "SGLANG_OPT_FP8_WO_A_FUSED_INVROPE": "1",
    # the recipe's GEMMs and the CSA indexer's row groups, as it is served
    "SGLANG_OPT_USE_AITER_BATCHED_GEMM": "1",
    "SGLANG_HIP_DSV4_C4_INDEXER_ROWGROUP": "1",
    "SGLANG_ENABLE_UNIFIED_RADIX_TREE": "1",
    "SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS": "1",
    "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    "HSA_NO_SCRATCH_RECLAIM": "0",
    "GPU_MAX_HW_QUEUES": "2",
}
COMMON = [
    "--trust-remote-code",
    "--tp",
    "8",
    "--attention-backend",
    "dsv4",
    "--enable-deepseek-v4-fp4-indexer",
    "--page-size",
    "256",
    "--swa-full-tokens-ratio",
    "0.1",
    "--kv-cache-dtype",
    "fp8_e4m3",
    # the shared expert as expert 384 of the MXFP4 experts: 7 picks a row
    "--enforce-shared-experts-fusion",
    "--chunked-prefill-size",
    "16384",
    "--mem-fraction-static",
    "0.86",
    "--cuda-graph-backend-prefill",
    "breakable",
    # DSpark: verify steps of 7 rows a request (a block of 6 drafts and the anchor)
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-dspark-block-size",
    "6",
    "--speculative-num-steps",
    "1",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "7",
]
# no --enable-amd-monokernel, so a test can launch the normal path too.
# One request a step runs the monokernels (7 rows, the one width); a step of two or
# more requests is past it and runs SGLang's own path
ARGS = COMMON + [
    "--cuda-graph-max-bs-decode",
    "8",
    "--max-running-requests",
    "8",
]
# one request at a time (the monokernels' step), a second one stepping past it
SINGLE_ARGS = COMMON + [
    "--cuda-graph-max-bs-decode",
    "2",
    "--max-running-requests",
    "2",
]
