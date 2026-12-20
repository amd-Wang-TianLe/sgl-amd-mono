# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash on gfx942 (MI300X) at TP4: every launch kind the spec builds there
at its two widths (6 rows: one EAGLE request; 12: two) compiles for gfx942 with a
clean LLVM log and fits a resident workgroup: 64 KB of LDS, 256 vector registers and
accumulators, no stack. The MoE is built under expert parallel (``_ep``: the MI300X
recipe's ``--ep-size 4``, 72 whole routed experts a rank and its slice of the shared
one), row-major and expert-major (``_epm``: an expert's weights read once for every
row that picks it); a key whose experts are sliced by TP is refused with the reason,
and so is a sparse-attention key (SGLang's own layer runs those layers on gfx942).

Compile only: FlyDSL builds each launch for gfx942 and LLVM writes its code. Nothing
is launched and no GPU is needed, so this says that the code fits the target, not
that it computes the layer (``test_glm53_flash_gfx942_kernels.py`` does, on MI300X).
A launch compiles in a process of its own: the target is chosen when the package is
imported, and LLVM aborts the process on an instruction the target lacks."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LDS_BYTES = 64 * 1024
REGISTERS = 256
# layers of each kind a step (the epoch's layer stride), as glm53_flash/spec.py builds
LAYERS = {"embed": 1, "dense": 2, "kda": 31, "dsa": 11, "ffn": 1, "head": 1}
# the public benchmark's launch parameters: its served context / KPOOL, rounded to 256
MAX_POOLS = 262144

_COMPILE = r"""
import inspect, json, sys

from sgl_amd_mono.glm53_flash.gfx942 import kernel

launch, _, _ = kernel.build_flash_kernel(kernel.FlashBuild(**json.loads(sys.argv[1])))
names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
launch(*([0] * len(names)))
print("DESCRIPTOR " + json.dumps(kernel.assert_resident(launch)))
"""


def _key(kind: str, rows: int, verify: int = 6) -> dict:
    """The FlashBuild fields of a launch for the public benchmark's launch parameters
    at TP4: block FP8 experts and projections (AITER's preshuffled layout), EAGLE of 6
    rows. A kind ``<kind>_ep`` holds its experts as expert parallel does;
    ``<kind>_epm`` runs them expert-major."""
    major = kind.endswith("_epm")
    ep = major or kind.endswith("_ep")
    kind = kind.removesuffix("_epm").removesuffix("_ep")
    dense = kind in ("dense", "embed")
    if kind == "head":
        return dict(rows=rows, tp=4, launches_per_step=1, inter=512, head=True)
    experts = dict(inter=512, grouped=rows >= 9 and not dense)
    if ep:
        experts = dict(inter=2048, experts=72, shared_inter=512, grouped=major)
    return dict(
        rows=rows,
        tp=4,
        launches_per_step=LAYERS[kind],
        **experts,
        kda=kind in ("embed", "dense", "kda"),
        dsa=kind == "dsa",
        max_pools=MAX_POOLS if kind == "dsa" else 0,
        qkv_shuffled=True,
        qb_shuffled=True,
        o_shuffled=True,
        dense=dense,
        dense_shuffled=dense,
        tokens=kind == "embed",
        verify=verify if kind != "ffn" else 1,
        expert_fp8=not dense,
        kv_fp8=kind == "dsa",
    )


def _compile(key: dict, tmp_path: Path):
    """Compile one launch for gfx942: (return code, output, its assembly or None)."""
    env = dict(os.environ)
    env.update(
        SGLANG_AMD_MONO_ARCH="gfx942",
        ARCH="gfx942",
        FLYDSL_GPU_ARCH="gfx942",
        COMPILE_ONLY="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(tmp_path / "dump"),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "cache"),
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p
        ),
    )
    env.pop("SGLANG_AMD_MONO_BLOCKS", None)
    run = subprocess.run(
        [sys.executable, "-c", _COMPILE, json.dumps(key)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=900,
    )
    isa = sorted((tmp_path / "dump").rglob("*_final_isa.s"))
    text = "\n".join(f.read_text(errors="replace") for f in isa) if isa else None
    return run.returncode, run.stdout + run.stderr, text


def _field(isa: str, name: str) -> int:
    return max(int(x) for x in re.findall(rf"\.amdhsa_{name}\s+(\d+)", isa))


@pytest.mark.parametrize("rows", [6, 12])
@pytest.mark.parametrize(
    "kind", ["embed", "dense", "head", "kda_ep", "ffn_ep", "kda_epm", "ffn_epm"]
)
@pytest.mark.parametrize("verify", [6, 1])
def test_launch_fits_gfx942(kind, rows, verify, tmp_path):
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    if verify == 1 and kind in ("head", "ffn", "ffn_ep", "ffn_epm"):
        pytest.skip("no verify variant")
    rc, out, isa = _compile(_key(kind, rows, verify), tmp_path)
    assert rc == 0 and isa is not None, out[-3000:]
    # LLVM reports an instruction the target lacks, or an LDS past its limit, and may
    # still write code: a clean log is part of "it compiles"
    from sgl_amd_mono.common.precompile import llvm_complaints

    said = llvm_complaints(out)
    assert not said, said[:4]
    assert 'amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx942"' in isa
    lds = _field(isa, "group_segment_fixed_size")
    assert lds <= LDS_BYTES, f"{kind} at {rows} rows: {lds} bytes of LDS"
    # next_free_vgpr counts the accumulators (they follow the vector registers)
    regs = _field(isa, "next_free_vgpr")
    assert regs <= REGISTERS, f"{kind} at {rows} rows: {regs} registers"
    stack = _field(isa, "private_segment_fixed_size")
    assert stack == 0, f"{kind} at {rows} rows: {stack} bytes of stack (spills)"
    # the builder's own check read the same numbers from the code object
    got = json.loads(re.search(r"DESCRIPTOR (\{.*\})", out).group(1))
    assert got["lds_bytes"] == lds and got["stack"] == 0
    assert regs <= got["registers"] <= REGISTERS


@pytest.mark.parametrize("rows", [6, 12])
def test_builder_refuses_the_sparse_attention_kind(rows, tmp_path):
    """gfx942 has no sparse-attention launch (the step runs SGLang's own layer for
    those layers): the key is refused, with the reason, before anything is compiled."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    rc, out, isa = _compile(_key("dsa_ep", rows), tmp_path)
    assert rc != 0 and isa is None, out[-3000:]
    assert "a sparse-attention layer has no launch" in out, out[-3000:]


@pytest.mark.parametrize("kind", ["kda", "ffn"])
def test_builder_refuses_experts_sliced_by_tp(kind, tmp_path):
    """gfx942 has the MoE's stages under expert parallel only (what SGLang serves on
    MI300X): a key without ``experts`` is refused before anything is compiled."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    rc, out, isa = _compile(_key(kind, 12), tmp_path)
    assert rc != 0 and isa is None, out[-3000:]
    assert "the MoE is built under expert parallel only" in out, out[-3000:]


def test_the_lds_plan_is_gfx942s():
    """The plan the builder asserts, without FlyDSL: every kind at both widths within
    64 KB, a launch past it refused; sparse attention and experts sliced by TP
    (row-major or expert-major) refused, each with its reason."""
    os.environ.setdefault("SGLANG_AMD_MONO_ARCH", "gfx942")
    from sgl_amd_mono.glm53_flash.gfx942 import layout as L

    assert L.LDS_BYTES == LDS_BYTES and L.REGISTERS == REGISTERS
    ep = dict(experts=72, shared_inter=512)
    for rows in (6, 12):
        for kind in ("embed", "dense", "head"):
            plan = L.lds_plan(
                rows,
                4,
                512,
                kda=kind != "head",
                dense=kind != "head",
                head=kind == "head",
                verify=6,
            )
            assert plan["work_bytes"] <= LDS_BYTES, (kind, rows, plan)
        # expert parallel: one row's FP8 input and one slot's mid at a time
        for kda in (True, False):
            plan = L.lds_plan(rows, 4, 2048, kda=kda, verify=6 if kda else 1, **ep)
            assert plan["work_bytes"] <= LDS_BYTES and plan["x"]["down"] * 4 == 2048, (
                plan
            )
            # expert-major: a unit's rows' FP8 input, and their mid, at a time
            plan = L.lds_plan(
                rows, 4, 2048, kda=kda, verify=6 if kda else 1, grouped=True, **ep
            )
            assert plan["work_bytes"] <= LDS_BYTES, plan
            assert plan["x"]["xq"] * 4 == L.ep_unit_rows(rows) * 4096, plan
        # an expert too wide for the LDS (its mid is staged a slot at a time)
        with pytest.raises(AssertionError, match="bytes of LDS"):
            L.lds_plan(rows, 4, 131072, experts=72, shared_inter=512)
        for refused in (
            lambda: L.lds_plan(rows, 4, 2048, dsa=True, verify=6, **ep),
            lambda: L.stage_tasks(rows, 2048, 4, dsa=True, **ep),
            lambda: L.layout(rows, 4, 2048, dsa=True, **ep),
        ):
            with pytest.raises(AssertionError, match="sparse-attention layer has no"):
                refused()
        # experts sliced by TP (no ``experts``), row-major or expert-major: no stages
        with pytest.raises(AssertionError, match="expert parallel only"):
            L.lds_plan(rows, 4, 512, kda=True, verify=6)
        with pytest.raises(AssertionError, match="expert parallel only"):
            L.stage_tasks(rows, 512, 4, kda=True)
        with pytest.raises(AssertionError, match="expert parallel only"):
            L.lds_plan(rows, 4, 512, kda=True, grouped=True, verify=6)
