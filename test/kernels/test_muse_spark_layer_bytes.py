# SPDX-License-Identifier: Apache-2.0
"""The bytes a Muse Spark layer step leaves on gfx950, for a change that moves work
between CTAs or reorders a task's requests without changing a value: such a change
must leave every byte as the build before it did.

Each case runs fixed, seeded inputs through the launch twice from a clean state. On
its own (pytest, or the script without ``--dump``) a case holds the launch to being
repeatable to the last bit, with no error word, no NaN, the picks the case sets, every
rank's outputs equal and, for the attention launch, within the fp32 attention's bound.
That says nothing yet about another build's bytes: no digest is stored in the tree.
The comparison is between two trees: ``--dump DIR`` writes the SHA-256 of every output
of a case, and of what the experts' stages leave behind, in check_layer.py's dump
format (with the run's verdict, fingerprints of the inputs and the kernel sources'
digest); dump the base branch's build and the change's with this same file, then
``--compare A B`` the two directories: exit 1 on any difference, and on a run that
failed on either side. ``--perturb`` negates one input value after the fingerprints
are taken, a negative control: its dump must differ from the unperturbed one in the
outputs (the dump says that it is a perturbed run's, and ``--compare`` names it).

``python test/kernels/test_muse_spark_layer_bytes.py GROUP [--dump DIR] [--perturb]``.
The eight-GPU groups (one process a GPU, a gloo group for the peer buffer, the same
tensors on every rank) run the build keys the runner launches: TP experts, the layer
kind's own build, the code prefetch on.

``tp8``: one request a step (8 rows). The sliding layers' build (window 2047) and the
full layers' (requests of 1 to 12 chunks an attention task), each with the step's
picks set through the router's weights (each row's stream carries a +-1 pattern, an
expert's weight row adds the patterns of the rows that pick it and subtracts the
others'), so a case has exactly D distinct experts and the test reads the picks back.
K3 hands a plan's dn items out differently when its last ug round is partial, a full
round came before it and the other CTAs' shares hold that round's items: at TP 8 that
is D = 25, 33 of the cases' D. D = 8 and 12 have a partial round and no full one: such
a plan must keep its shares in place order, and the case says so.
``tp8c2``: two requests a step (16 rows): the full layers' build with the ug queue,
as served, and the sliding and full builds without it.
``tp8bf16``: the last layer (bf16 experts in place, full attention, no next K1).
``tp8wide``: 32 rows (full and sliding builds) and 64 rows (the any-layer build), with
the replicated pooler the runner builds past 16 rows.
``tp8ep``: EP (each rank its own experts) at 8 and 16 rows.
``tp8plain``: one row a request (no speculative decoding), 8 requests; at D = 8 every
request picks the same experts.
``tp8any``: the any-layer build at 8 rows.
``one``: TP experts on one GPU (a group of one: 128 items a tile, where no 8-row plan
changes its dn shares; the rest of the dn stage is the eight-GPU build's).
``attn``: the full layers' attention launch alone on one GPU, by the chunks a task
holds (the ring is three chunks deep), a last partition shorter than the others, a
last chunk that is not whole, a partition count that is not a multiple of 8, requests
of different lengths; also against the fp32 attention.

The standalone K3 on eight GPUs: ``test_muse_spark_k3_tp8.py ... --dump DIR``."""

import argparse
import hashlib
import json
import os
import queue
import struct
import sys
import time
from typing import NamedTuple, Optional

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_muse_spark_layer as TL  # noqa: E402  (the layer harness: weights, caches, a step's arguments)

gfx950 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx950 GPU",
)
NP = 8
eight_gpus = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.device_count() >= NP),
    reason="needs eight GPUs",
)

QL = 8  # rows a request of a verify step
WINDOW = 2047  # the sliding layers' window, in keys
GAIN = 24.0  # an expert's router logit on a row that picks it (- on the others)
STREAM = 6.0  # the rows' +-1 patterns in the residual stream
STEPS = 2  # the second step's tags differ from the first's
ATTN_STEPS = 3  # launches of an attention case through one scratch, two queries in turn
CHUNK = 256  # keys a chunk (layout.ATTN_CHUNK)
OUTPUTS = ("res", "attn_in", "ids", "scores", "xin", "o", "q1", "k1", "v1", "g1", "K1 cache", "V1 cache")  # fmt: skip
# what a TP-experts launch leaves of the experts' stages: every pick's mid blocks,
# finalized values and per-item sums of squares in the peer buffer, the finalized rows
INTERMEDIATES = ("midx", "vx", "ssx", "k3_fbuf")


class Case(NamedTuple):
    """A whole-layer case: the build and the step it runs."""

    name: str
    rows: int
    # the layer kind's build: "sliding" (window WINDOW), "full" or "" (any layer)
    kind: str
    # each request's keys with the step's rows (None: the harness's)
    lens: Optional[list] = None
    # distinct experts the step picks (None: the layer's own router)
    D: Optional[int] = None
    # "tpx" (TP experts), "ep" (the rank's own experts), "bf16" (its own, bf16, in place)
    experts: str = "tpx"
    q_len: int = QL
    ug_queue: bool = True  # the runner's default: the build uses the queue at 16 rows
    last: bool = False  # the model's last layer: no next K1, the last-layer rule
    # True: here for a plan whose dn shares leave place order; False: for one with a
    # partial last ug round that keeps place order (no full round); None: not held
    spread: Optional[bool] = None


# of the cases' D at TP 8: the plans whose dn shares leave place order, and the plans
# with a partial ug round and no full one, which keep it
SPREAD_D, PLACE_D = (25, 33), (8, 12)
FULL_8 = ((8, 20000), (16, 300), (25, 92000), (33, 387000), (40, 70000), (64, 50000))


def _spread_of(D):
    return True if D in SPREAD_D else False if D in PLACE_D else None


def _c1(kind, D, keys=None):
    """A one-request case of a layer kind's build with D distinct experts."""
    name = f"{kind}/d{D}" + (f"/{keys}" if keys else "")
    return Case(name, 8, kind, [keys] if keys else None, D, spread=_spread_of(D))


GROUPS = {
    "tp8": [
        *(_c1("sliding", D) for D in (8, 12, 16, 25, 33, 40, 64)),
        *(_c1("full", D, keys) for D, keys in FULL_8),
    ],
    "tp8c2": [
        Case("full/95000+60000", 16, "full", [95000, 60000]),
        Case("full/300+20000/noq", 16, "full", [300, 20000], ug_queue=False),
        Case("sliding/noq", 16, "sliding", ug_queue=False),
    ],
    "tp8bf16": [
        Case("l61/92000", 8, "full", [92000], experts="bf16", last=True),
        Case("l61/95000+60000", 16, "full", [95000, 60000], experts="bf16", last=True),
    ],
    "tp8wide": [
        Case("w32/full", 32, "full"),
        Case("w32/sliding", 32, "sliding"),
        Case("w64", 64, ""),
    ],
    "tp8ep": [
        Case("ep/sliding/d25", 8, "sliding", None, 25, "ep"),
        Case("ep/full/d33", 8, "full", [92000], 33, "ep"),
        Case("ep/full/95000+60000", 16, "full", [95000, 60000], None, "ep"),
    ],
    "tp8plain": [
        Case(f"plain/d{D}", 8, "", None, D, q_len=1, spread=_spread_of(D))
        for D in (8, 25, 33)
    ],
    "tp8any": [
        Case(f"any/d{D}", 8, "", None, D, spread=_spread_of(D)) for D in (8, 25, 33)
    ],
    "one": [Case(f"tpx1/d{D}", 8, "", None, D) for D in (8, 25, 33, 64)],
}
ONE_GPU = ("one",)
# (rows, each request's keys with the step's rows, chunks a task): 8 rows are one
# request. [300]: two partitions, the second chunk 44 keys; [20000]: 79 partitions (a
# tail group of 7), the last chunk 32 keys; [70000]: 92 partitions, the last one a
# single chunk; [387000, 9]: a request of one chunk beside a long one; 32 rows: the
# page ids no longer come from the speculative registers
ATTN_CASES = (
    (8, [300], 1),
    (8, [20000], 1),
    (8, [50000], 2),
    (8, [70000], 3),
    (8, [92000], 3),
    (8, [387000], 12),
    (16, [95000, 60000], 5),
    (16, [387000, 9], 12),
    (16, [300, 20000], 1),
    (32, [95000, 60000, 300, 20000], 6),
)
ATTN_PAGES = 32768  # cache pages of the attention cases' K / V planes (524k keys)


# ---------------------------------------------------------------- digests
def _bits(t):
    """A tensor's bytes on the host (NaN payloads and signed zeros included)."""
    return t.detach().contiguous().view(torch.uint8).reshape(-1).cpu().clone()


def digest(t) -> str:
    """The SHA-256 of a tensor's bytes."""
    return hashlib.sha256(_bits(t).numpy().tobytes()).hexdigest()


def fingerprint(t) -> str:
    """An input's fingerprint: its byte count and sum, and the SHA-256 of at most
    ~4 MB of its bytes taken at an even stride."""
    b = t.detach().contiguous().view(torch.uint8).reshape(-1)
    part = b[:: max(b.numel() >> 22, 1)]
    return f"{b.numel()}:{int(b.sum(dtype=torch.int64))}:{digest(part)[:32]}"


def sources() -> dict:
    """The kernel sources' digest of this tree (the launches' cache key holds it)."""
    from sgl_amd_mono.muse_spark.gfx950 import layer

    return {"layer": layer.SOURCES}


RUN_OK = {"errs": "[0, 0, 0]", "failures": "0", "ranks_differ": "0"}  # a run's verdict


def write_dump(
    dump_dir: str, run: str, rank: int, digests: dict, perturbed: bool = False
) -> None:
    """``digests`` ({key: {name: digest}}) as check_layer.py writes a dump, with the
    tree's ``sources`` under "build" and, for a ``--perturb`` run, a "perturbed"
    record (its input records are the unperturbed run's)."""
    os.makedirs(dump_dir, exist_ok=True)
    marks = {"build": sources(), **({"perturbed": {"input": "1"}} if perturbed else {})}
    with open(os.path.join(dump_dir, f"digests_{run}_r{rank}.json"), "w") as f:
        json.dump({**digests, **marks}, f, indent=0, sort_keys=True)


def compare(a_dir: str, b_dir: str) -> int:
    """Two dump directories, by check_layer.py's rule: 1 on any difference, and on a
    run that failed on either side (two runs that fail alike are not a match). The
    records of the inputs and of the runs' verdicts are counted apart from the
    outputs'; dumps of the same kernel sources are named (nothing was compared), and
    so is a perturbed run's dump (a negative control, not a build's reference)."""
    equal = differ = one_sided = other = failed = 0
    names, same_build, perturbed = [], 0, set()
    files = sorted(f for f in os.listdir(a_dir) if f.startswith("digests_"))
    if not files or sorted(os.listdir(b_dir)) != sorted(os.listdir(a_dir)):
        print(f"COMPARE the dump files differ: {a_dir} {b_dir}")
        return 1
    for f in files:
        with open(os.path.join(a_dir, f)) as fa, open(os.path.join(b_dir, f)) as fb:
            A, B = json.load(fa), json.load(fb)
        same_build += A.pop("build", 0) == B.pop("build", 1)
        perturbed |= {d for d, side in ((a_dir, A), (b_dir, B)) if side.pop("perturbed", None)}  # fmt: skip
        for key in sorted(set(A) | set(B)):
            a, b = A.get(key, {}), B.get(key, {})
            aside = key.endswith(("/in", "/run"))
            if key.endswith("/run") and any(side.get(k, v) != v for side in (a, b) for k, v in RUN_OK.items()):  # fmt: skip
                failed += 1
                names.append(f"{f}:{key} (a failed run: {a} | {b})")
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    one_sided += 1
                    names.append(f"{f}:{key}:{k} (one side)")
                elif a[k] == b[k]:
                    equal += not aside
                elif aside:
                    other += 1
                    names.append(f"{f}:{key}:{k} (not an output)")
                else:
                    differ += 1
                    names.append(f"{f}:{key}:{k}")
    print(f"COMPARE outputs equal={equal} differ={differ} one_sided={one_sided} inputs_or_verdicts_differ={other} failed_runs={failed}")  # fmt: skip
    if same_build:
        print(f"COMPARE {same_build} of {len(files)} files are of the same kernel sources on both sides")  # fmt: skip
    for d in sorted(perturbed):
        print(f"COMPARE {d} holds a --perturb run's dump: a negative control, not a build's reference")  # fmt: skip
    for n in names[:20]:
        print("  differs:", n)
    return 1 if differ or one_sided or other or failed else 0


def _two_runs(snaps_a, snaps_b):
    """A case's result from two runs' snapshots ([{buffer: bytes}] a step): the first
    run's digests and the bytes in which the second differs."""
    repeat = {}
    for step, (a, b) in enumerate(zip(snaps_a, snaps_b)):
        for name in a:
            n = int((a[name] != b[name]).sum())
            if n:
                repeat[f"{name} (step {step})"] = n
    digests = {
        f"s{step}": {name: hashlib.sha256(v.numpy().tobytes()).hexdigest() for name, v in a.items()}
        for step, a in enumerate(snaps_a)
    }  # fmt: skip
    return {"digests": digests, "repeat": repeat}


def _failures(name, res, rank=0):
    """What a case's result fails on (empty: it passes)."""
    why = []
    if any(res["errs"]):
        why.append(f"{name} rank {rank}: a wait failed {res['errs']}")
    if res["repeat"]:
        why.append(f"{name} rank {rank}: the second run differs from the first: {res['repeat']}")  # fmt: skip
    if res.get("picks_ok") is False:
        why.append(f"{name} rank {rank}: the step picked {res.get('D')} experts, not the case's")  # fmt: skip
    got, want = res.get("spread"), res.get("spread_want")
    if got is not None and want is not None and got != want:
        here = "leave place order, the case is here for one that keeps it" if got else "are in place order, the case is here for one that is not"  # fmt: skip
        why.append(f"{name} rank {rank}: the plan's dn shares {here}")
    if res.get("nan"):
        why.append(f"{name} rank {rank}: NaN in {res['nan']}")
    if "off" in res and (res["off"] != 0.0 or not res["cos"] > 0.999):
        why.append(f"{name}: not the fp32 attention ({res['off']:.2%} of the outputs off, least row cosine {res['cos']:.5f})")  # fmt: skip
    if res.get("chunks_ok") is False:
        why.append(f"{name}: not the chunks a task the case is here for")
    return why


def _records(name, res, rank=0, ranks_differ=0):
    """A case's dump records: its outputs a step, its inputs, the run's verdict
    (``ranks_differ``: the outputs in which a rank differs from rank 0)."""
    out = {f"{name}/{step}": d for step, d in res["digests"].items()}
    out[f"{name}/in"] = res["inputs"]
    out[f"{name}/run"] = {
        "errs": str(res["errs"]),
        "failures": str(len(_failures(name, res, rank))),
        "ranks_differ": str(ranks_differ),
    }
    assert set(out[f"{name}/run"]) == set(RUN_OK)
    return out


# ---------------------------------------------------------------- the whole layer
def picks_of(S, D):
    """S rows' picks, 8 experts a row, exactly D distinct experts (8 <= D <= 8 S): row
    t takes 8 consecutive ones of the D from t x stride (mod D), the D spread over the
    expert table."""
    from sgl_amd_mono.muse_spark.gfx950.config import EXPERTS, TOP_K

    assert TOP_K == 8 and 8 <= D <= 8 * S, D
    stride = -(-(D - 8) // (S - 1))
    experts = [(37 * i + 5) % EXPERTS for i in range(D)]
    rows = [[experts[(t * stride + k) % D] for k in range(TOP_K)] for t in range(S)]
    assert len({e for r in rows for e in r}) == D and all(len(set(r)) == 8 for r in rows)  # fmt: skip
    return rows


def _fp4(experts, rows, k, dev, gen):
    packed = torch.randint(0, 256, (experts, rows, k // 2), device=dev, dtype=torch.uint8, generator=gen)  # fmt: skip
    scales = torch.randint(118, 128, (experts, rows, k // 32), device=dev, dtype=torch.uint8, generator=gen)  # fmt: skip
    return packed, scales


def pooler_sharded(npes, case) -> bool:
    """Whether the case's build shards the pooler by rows over the ranks: on eight
    ranks up to 16 rows, as the runner does (``MuseMonoRunner._pshard``: 32 and 64
    rows keep the replicated pooler)."""
    return npes == NP and case.rows <= 16


def make_layer(dev, npes, case, seed=4100):
    """The harness's layer (``test_muse_spark_layer.Layer``: one rank's shapes, random
    weights and caches of the model's magnitudes) as the case's build reads it: TP
    experts' slices of every expert or the rank's own experts (bf16: in place), the
    rank's pooler rows where the runner shards the pooler (``pooler_sharded``), and,
    with ``case.D``, the router and stream that make the step pick
    ``picks_of(rows, D)``."""
    from sgl_amd_mono.muse_spark.gfx950.config import (
        EXPERTS,
        HIDDEN,
        INTER,
        LOCAL_EXPERTS,
        MOE_HIDDEN,
    )
    from sgl_amd_mono.muse_spark.weights import tile_shuffle

    S, D = case.rows, case.D
    tag = S + (D or 0) + sum(case.lens or [0]) % 97 + case.q_len
    window = WINDOW if case.kind == "sliding" else 0
    L = TL.Layer(S, case.q_len, dev, seed=seed + tag, lens=case.lens, window=window)
    gen = torch.Generator(device=dev).manual_seed(seed + 1000 + tag)
    if case.experts == "tpx":
        # every expert's 1 / npes of the gate | up rows and of the down rows, tile-shuffled
        # as ``weights.tp_expert_copies`` lays them out (the same slices on every rank: the
        # launch sums npes equal parts, which is as good an input as distinct ones)
        w13, L.s13 = _fp4(EXPERTS, 2 * INTER // npes, MOE_HIDDEN, dev, gen)
        w2, L.s2 = _fp4(EXPERTS, MOE_HIDDEN // npes, INTER, dev, gen)
        L.w13, L.w2 = tile_shuffle(w13), tile_shuffle(w2)
        del w13, w2
    elif case.experts == "bf16":
        # the rank's bf16 experts in place: w13 [E, 2I, H], w2 [E, H, I] (no scales)
        L.w13 = (torch.randn(LOCAL_EXPERTS, 2 * INTER, MOE_HIDDEN, device=dev, generator=gen) * 0.02).to(torch.bfloat16)  # fmt: skip
        L.w2 = (torch.randn(LOCAL_EXPERTS, MOE_HIDDEN, INTER, device=dev, generator=gen) * 0.02).to(torch.bfloat16)  # fmt: skip
    if pooler_sharded(npes, case):  # the rank's row slice
        L.w2k["w_pool"] = L.w2k["w_pool"][: MOE_HIDDEN // npes].contiguous()
    L.picks = None
    if D is not None:
        # the routing: row t's stream is STREAM u_t + noise (u_t +-1), expert e's weight
        # row GAIN / HIDDEN (sum of u_t over the rows that pick e - the others'), so its
        # logit on row t is ~ +-GAIN: sigmoid(GAIN ROUTER_MULT) ~ 0.99 on a row's own
        # picks, ~ 0.01 on the rest (the bias is added after the sigmoid: zero here)
        rows = picks_of(S, D)
        cpu = torch.Generator().manual_seed(seed + 2000 + tag)
        u = (torch.randint(0, 2, (S, HIDDEN), generator=cpu) * 2 - 1).float()
        sign = -torch.ones(S, EXPERTS)
        for t, r in enumerate(rows):
            sign[t, r] = 1.0
        w = (GAIN / HIDDEN) * (sign.T @ u)  # [EXPERTS, HIDDEN], exact in bf16
        w_hi = w.to(torch.bfloat16)
        L.w2k["w_hi"] = w_hi.contiguous().to(dev)
        L.w2k["w_lo"] = (w - w_hi.float()).to(torch.bfloat16).contiguous().to(dev)
        L.w2k["bias"] = torch.zeros(EXPERTS, device=dev)
        L.res0 = (STREAM * u + 0.5 * torch.randn(S, HIDDEN, generator=cpu)).to(dev)
        L.picks = rows
    return L


def _layer_inputs(L):
    named = {
        "x0": L.x0, "res0": L.res0, "w_qkvg": L.w_qkvg, "w_qkvg1": L.w_qkvg1,
        "k_cache": L.k_cache, "v_cache": L.v_cache, "table": L.table, "swa_map": L.swa_map,
        "positions": L.positions, "w13": L.w13, "w2": L.w2, "s13": L.s13, "s2": L.s2,
    }  # fmt: skip
    named.update({f"k2.{k}": v for k, v in L.w2k.items()})
    named.update({f"k3.{k}": v for k, v in L.w3k.items()})
    return {k: fingerprint(v) for k, v in named.items()}


class Bufs(TL.Buffers):
    """A rank's step buffers on a group of ``npes``, cleared before each run; the K1
    scratch is the runner's, with the code prefetch's table behind it (its entries
    zero, as before the runner fills them: nothing is prefetched)."""

    def __init__(self, case, dev, npes, group, rank):
        from sgl_amd_mono.muse_spark.gfx950.layer import (
            pf_table_bytes,
            pf_table_offset,
        )
        from sgl_amd_mono.muse_spark.gfx950.stages.ffn import (
            k3_scratch_layout,
            k3_sym_layout,
        )

        super().__init__(case.rows, case.q_len, dev, npes, group, rank)
        self.dev = dev
        self.sym, self.k3_layout = k3_sym_layout(npes), k3_scratch_layout()
        self.scratch_k1 = torch.zeros(pf_table_offset() + pf_table_bytes(), dtype=torch.uint8, device=dev)  # fmt: skip
        self.reset()

    def reset(self):
        """The state every run starts from: NaN / -7 outputs, zeroed scratch and peer
        memory (so a run sees no word another left)."""
        nan = float("nan")
        for t in (self.q, self.k, self.v, self.g, self.o, self.xin, self.attn_in):
            t.fill_(nan)
        self.scores.fill_(nan)
        self.ids.fill_(-7)
        self.res.zero_()
        for name in ("scratch_k1", "scratch_a", "scratch_k2", "scratch_k3"):
            getattr(self, name).zero_()
        self.peers.bytes.zero_()

    def region(self, name):
        if name in self.sym:
            off, n = self.sym[name]
            return self.peers.bytes[off : off + n]
        off, n = self.k3_layout[name]
        return self.scratch_k3[off : off + n]


def layer_kernels(npes, case):
    """(K1, the whole-layer launch) of a case on a group of ``npes``: on eight ranks
    the build key the runner launches for such a layer."""
    from sgl_amd_mono.muse_spark.gfx950.layer import (
        K1Build,
        LayerBuild,
        build_k1,
        build_layer,
    )

    bf16 = case.experts == "bf16"
    layer = build_layer(
        LayerBuild(
            tokens=case.rows,
            q_len=case.q_len,
            npes=npes,
            next_k1=not case.last,
            tpx=case.experts == "tpx",
            xq_pre=not bf16,
            ug_dyn=case.ug_queue and not bf16,
            pshard=pooler_sharded(npes, case),
            pf=npes == NP,
            bf16_exp=bf16,
            **({"kind": case.kind} if case.kind else {}),
        )
    )
    return build_k1(K1Build(tokens=case.rows)), layer


def _build_key(case):
    return (case.rows, case.q_len, case.kind, case.experts, case.ug_queue, case.last)


def spread_plan(npes, n_tiles):
    """Whether K3's dn shares of a TP-experts plan of ``n_tiles`` differ from place
    order, by the kernel's own arithmetic on plain ints; None on a tree without that
    arithmetic (``dn_share_place`` / ``dn_place``: the shares are then in place order
    by construction)."""
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.muse_spark.gfx950.stages import ffn

    if not (hasattr(ffn, "dn_share_place") and hasattr(ffn, "dn_place")):
        return None
    c = {"tpx": True, "ug_dyn": False, "xq_pre": True, **ffn.tpx_dims(npes)}
    caps = ffn.dn_caps(n_tiles, c["ug_t"], c["dn_t"])
    td = n_tiles * c["dn_t"]
    for bid in range(BLOCKS):
        d0, d1 = ffn.dn_place(ffn.dn_share_place(bid, caps[0], caps[3]), caps, td)
        if ffn.dn_range({**c, "bid": bid}, n_tiles) != (d0, d1 - d0):
            return True
    return False


def _layer_run(k1, layer, L, B, case, rank, sync):
    """``STEPS`` layer steps from a clean state: K1 of the layer on the step's input,
    then the whole-layer launch. Returns the snapshot after each step, the picks and
    the guard's error words."""
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.muse_spark.gfx950.config import LOCAL_EXPERTS

    S = case.rows
    B.reset()
    L.k_cache1.zero_()
    L.v_cache1.zero_()
    epoch = TL._epoch(B.dev)
    stream = torch.cuda.current_stream()
    a3 = list(TL._k3_args(L, B))
    if case.experts != "tpx":
        a3[0] = LOCAL_EXPERTS * rank  # the rank's first expert
    if case.experts == "bf16":
        a3[2] = a3[4] = 0  # (no scales)
    snaps = []
    for _ in range(STEPS):
        B.res.copy_(L.res0)
        torch.cuda.synchronize()
        sync()  # every rank launches the step together
        TL._k1(k1, L, B, L.x0, L.w_qkvg, L.k_cache, L.v_cache, epoch, TL.LAYER, 0, stream)  # fmt: skip
        layer(
            *TL._attn_args(L, B), *TL._k2_args(L, B), *a3, *TL._k1_next_args(L, B),
            B.peers.local, B.peers.addresses.data_ptr(), rank, epoch.data_ptr(), TL.LAYER,
            int(case.last), 0, 0, -1, stream=stream,
        )  # fmt: skip
        epoch[0] += 1
        torch.cuda.synchronize()
        sync()
        rows = L.swa_map[L.slots]
        out = {
            "res": B.res, "attn_in": B.attn_in[:S], "ids": B.ids[:S], "scores": B.scores[:S],
            "xin": B.xin[:S], "o": B.o[:S], "q1": B.q[:S], "k1": B.k[:S], "v1": B.v[:S],
            "g1": B.g[:S], "K1 cache": L.k_cache1[rows], "V1 cache": L.v_cache1[rows],
        }  # fmt: skip
        assert tuple(out) == OUTPUTS
        if case.experts == "tpx":
            out.update({name: B.region(name) for name in INTERMEDIATES})
        snaps.append({k: _bits(v) for k, v in out.items()})
    errs = epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1].tolist()
    return snaps, B.ids[:S].cpu().tolist(), errs


def _nan_outputs(snap, last):
    """The outputs holding a NaN (a row the launch did not write; the last layer runs
    no next K1)."""
    bad = []
    for name in OUTPUTS:
        if name in ("ids", "K1 cache", "V1 cache") or (last and name in ("q1", "k1", "v1", "g1")):  # fmt: skip
            continue
        v = snap[name]
        f = v.view(torch.float32) if name in ("res", "scores") else v.view(torch.bfloat16).float()  # fmt: skip
        if bool(f.isnan().any()):
            bad.append(name)
    return bad


def run_layer_case(dev, npes, case, kernels, group=None, rank=0, sync=lambda: None, perturb=False):  # fmt: skip
    """One whole-layer case on this rank: two runs of ``STEPS`` steps."""
    L = make_layer(dev, npes, case)
    inputs = _layer_inputs(L)
    if perturb:
        L.res0[0, 0] = -L.res0[0, 0]
    B = Bufs(case, dev, npes, group, rank)
    try:
        a, ids, errs = _layer_run(*kernels, L, B, case, rank, sync)
        b, _, errs_b = _layer_run(*kernels, L, B, case, rank, sync)
        res = _two_runs(a, b)
        res["errs"] = [x | y for x, y in zip(errs, errs_b)]
        res["inputs"] = inputs
        res["D"] = len({e for r in ids for e in r})
        if L.picks is not None:
            res["picks_ok"] = [sorted(r) for r in ids] == [sorted(r) for r in L.picks]
        if case.spread is not None:
            res["spread"], res["spread_want"] = spread_plan(npes, res["D"]), case.spread
        res["nan"] = _nan_outputs(a[-1], case.last)
        return res
    finally:
        B.close()


def run_one_gpu(group, perturb=False):
    """{case: result} of a one-GPU group's whole-layer cases."""
    dev = torch.device("cuda")
    out, kernels = {}, {}
    for case in GROUPS[group]:
        if _build_key(case) not in kernels:
            kernels[_build_key(case)] = layer_kernels(1, case)
        out[case.name] = run_layer_case(dev, 1, case, kernels[_build_key(case)], perturb=perturb)  # fmt: skip
    return out


def _tp8_worker(rank, group, port, q, perturb):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=NP)
    dev = torch.device("cuda", rank)
    try:
        kernels = {}
        for case in GROUPS[group]:
            if _build_key(case) not in kernels:
                kernels[_build_key(case)] = layer_kernels(NP, case)
            res = run_layer_case(
                dev, NP, case, kernels[_build_key(case)], dist.group.WORLD, rank,
                sync=dist.barrier, perturb=perturb,
            )  # fmt: skip
            q.put((rank, case.name, res))
    except Exception as e:  # noqa: BLE001 - the parent reports it
        q.put((rank, None, repr(e)))
        raise
    finally:
        dist.destroy_process_group()


GROUP_LIMIT_S = 1500  # a group's builds and runs on eight GPUs take a few minutes


def run_tp8(group, perturb=False):
    """{(case, rank): result} of a group's cases on eight GPUs. A rank that ends
    without its results (a stopped launch kills the process) ends the run, and so
    does the group's time limit (ranks that are alive and stuck)."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29500 + (os.getpid() % 2000)
    procs = [ctx.Process(target=_tp8_worker, args=(r, group, port, q, perturb)) for r in range(NP)]  # fmt: skip
    for p in procs:
        p.start()
    out, want, why = {}, NP * len(GROUPS[group]), None
    until = time.monotonic() + GROUP_LIMIT_S
    while len(out) < want and why is None:
        try:
            rank, name, res = q.get(timeout=5)
        except queue.Empty:
            dead = [r for r, p in enumerate(procs) if p.exitcode not in (None, 0)]
            if dead:
                why = f"rank(s) {dead} ended without a result (exit codes {[procs[r].exitcode for r in dead]})"  # fmt: skip
            elif time.monotonic() > until:
                why = f"{want - len(out)} of {want} results missing after {GROUP_LIMIT_S} s"  # fmt: skip
            continue
        if name is None:
            why = f"rank {rank}: {res}"
        else:
            out[(name, rank)] = res
    if why is not None:
        for p in procs:
            p.terminate()
        raise RuntimeError(why)
    for p in procs:
        p.join(timeout=120)
    return out


def _ranks_differ(out, group):
    """{case: the outputs in which a rank differs from rank 0} (every rank holds the
    same tensors and sums the same parts in rank order: none)."""
    why = {}
    for case in GROUPS[group]:
        d0 = out[(case.name, 0)]["digests"]
        for rank in range(1, NP):
            for step, got in out[(case.name, rank)]["digests"].items():
                differ = [k for k in OUTPUTS if got[k] != d0[step][k]]
                if differ:
                    why.setdefault(case.name, []).append(f"{case.name} {step}: rank {rank}'s {differ} differ from rank 0's")  # fmt: skip
    return why


# ---------------------------------------------------------------- the attention launch
def chunks_a_task(lens):
    """The chunks a task of a full NT = 4 build holds for requests of ``lens`` keys
    (``attention.run_kattn``'s sizing on plain ints: one task a CTA, at most
    ``ATTN_MAX_PARTS`` partitions a request, a task a (KV head, partition))."""
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.muse_spark.gfx950.config import LOCAL_KV_HEADS
    from sgl_amd_mono.muse_spark.gfx950.layout import ATTN_MAX_PARTS

    spans = [-(-n // CHUNK) for n in lens]

    def tasks(pc):
        return sum(-(-s // pc) for s in spans) * LOCAL_KV_HEADS

    pc = max(-(-sum(spans) * LOCAL_KV_HEADS // BLOCKS), -(-max(spans) // ATTN_MAX_PARTS), 1)  # fmt: skip
    if len(lens) > 1:
        for _ in range(3):
            pc += tasks(pc) > BLOCKS
    return pc


def attn_kernel(S):
    from sgl_amd_mono.muse_spark.gfx950.layer import KAttnBuild, build_kattn

    return build_kattn(KAttnBuild(tokens=S, q_len=QL, nt=4, kind="full"))


def run_attn_case(S, lens, launch, perturb=False):
    """One case of the full layers' attention launch: two runs of ``ATTN_STEPS``
    launches through one scratch, and the last output against the fp32 attention."""
    from test_muse_spark_kattn import _epoch, _reference

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.muse_spark.gfx950.config import (
        HEAD_DIM,
        LOCAL_KV_HEADS,
        Q_K,
        SOFTMAX_SCALE,
    )
    from sgl_amd_mono.muse_spark.gfx950.layout import (
        kattn_scratch_layout,
        scratch_bytes,
    )

    R = S // QL
    assert len(lens) == R
    torch.manual_seed(977 * S + sum(lens))
    dev = torch.device("cuda")
    bf = torch.bfloat16
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    qs = [(torch.randn(S, Q_K, device=dev) * 5.47).to(bf) for _ in range(2)]
    k_cache = (torch.randn(ATTN_PAGES * 16, LOCAL_KV_HEADS, HEAD_DIM, device=dev) * 2).to(torch.float8_e4m3fn)  # fmt: skip
    v_cache = torch.randn(ATTN_PAGES * 16, LOCAL_KV_HEADS, HEAD_DIM, device=dev).to(torch.float8_e4m3fn)  # fmt: skip
    perm = torch.randperm(ATTN_PAGES - 1, device=dev) + 1
    table = torch.zeros(R, ATTN_PAGES, dtype=torch.int32, device=dev)
    at = 0
    for r in range(R):
        n = (lens[r] + 15) // 16
        assert at + n <= ATTN_PAGES - 1, "the test's pages do not cover these lengths"
        table[r, :n] = perm[at : at + n].to(torch.int32)
        at += n
    inputs = {
        "q0": fingerprint(qs[0]), "q1": fingerprint(qs[1]), "k_cache": fingerprint(k_cache),
        "v_cache": fingerprint(v_cache), "table": fingerprint(table),
    }  # fmt: skip
    if perturb:
        qs[0][0, 0] = -qs[0][0, 0]
    layout = kattn_scratch_layout(S, QL)
    p0, pn = layout["attn_part"]
    scale_bits = struct.unpack("i", struct.pack("f", SOFTMAX_SCALE))[0]
    prefix = (seq_lens - QL).contiguous()  # the keys before the step's rows
    runs, errs = [], [0, 0, 0]
    for _ in range(2):
        o = torch.full((S, Q_K), float("nan"), device=dev, dtype=bf)
        scratch = torch.zeros(scratch_bytes(layout), dtype=torch.uint8, device=dev)
        epoch = _epoch(dev)
        snaps = []
        for step in range(ATTN_STEPS):
            o.fill_(float("nan"))
            launch(
                qs[step % 2].data_ptr(), o.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
                table.data_ptr(), ATTN_PAGES, table.numel() * 4, prefix.data_ptr(), 0,
                QL, 0, 0, scale_bits, scratch.data_ptr(), epoch.data_ptr(), 11,
                stream=torch.cuda.current_stream(),
            )  # fmt: skip
            epoch[0] += 1
            torch.cuda.synchronize()
            snaps.append({"o": _bits(o), "partial rows": _bits(scratch[p0 : p0 + pn])})
        runs.append(snaps)
        e = epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1].tolist()
        errs = [x | y for x, y in zip(errs, e)]
    res = _two_runs(*runs)
    res["errs"] = errs
    res["inputs"] = inputs
    # the launch is the attention: against the fp32 one, as test_muse_spark_kattn holds it
    ref = _reference(qs[(ATTN_STEPS - 1) % 2], k_cache, v_cache, table, seq_lens, QL, 0, SOFTMAX_SCALE)  # fmt: skip
    got = o.float()
    res["nan"] = ["o"] if bool(got.isnan().any()) else []
    err = (got - ref).abs()
    res["off"] = (err > ref.abs() * (1 / 32) + 2e-2).float().mean().item()
    res["cos"] = torch.nn.functional.cosine_similarity(got, ref, dim=-1).min().item()
    return res


def _attn_name(S, lens):
    return f"attn/w{S}/{'+'.join(map(str, lens))}"


def run_attn(perturb=False):
    out, kernels = {}, {}
    for S, lens, pc in ATTN_CASES:
        if S not in kernels:
            kernels[S] = attn_kernel(S)
        out[_attn_name(S, lens)] = res = run_attn_case(S, lens, kernels[S], perturb)
        res["chunks_ok"] = chunks_a_task(lens) == pc
    return out


# ---------------------------------------------------------------- pytest
# the PR test (MONO_CI_QUICK_KERNELS=1) runs the served builds' groups; the weekly
# run every group
QUICK = bool(os.environ.get("MONO_CI_QUICK_KERNELS"))
TP8_GROUPS = ["tp8", "tp8c2"] if QUICK else [g for g in GROUPS if g not in ONE_GPU]


@gfx950
@eight_gpus
@pytest.mark.parametrize("group", TP8_GROUPS)
def test_the_layer_on_eight_gpus(group):
    out = run_tp8(group)
    why = [w for (name, rank), res in sorted(out.items()) for w in _failures(name, res, rank)]  # fmt: skip
    why += [w for ws in _ranks_differ(out, group).values() for w in ws]
    assert not why, why


@gfx950
@pytest.mark.parametrize("group", ONE_GPU)
def test_the_tp_experts_layer_on_one_gpu(group):
    why = [w for name, res in run_one_gpu(group).items() for w in _failures(name, res)]
    assert not why, why


@gfx950
@pytest.mark.parametrize("S,lens,pc", ATTN_CASES[:: 3 if QUICK else 1])
def test_the_full_layers_attention(S, lens, pc):
    assert chunks_a_task(lens) == pc, "the case no longer holds the chunks a task it is here for"  # fmt: skip
    res = run_attn_case(S, lens, attn_kernel(S))
    why = _failures(_attn_name(S, lens), res)
    assert not why, why


def test_compare_finds_one_changed_digest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys.modules[__name__], "sources", lambda: {"layer": "x"})
    dirs = {n: str(tmp_path / n) for n in "abcdefghi"}
    rec = {"case/s0": {"res": "00", "o": "11"}, "case/in": {"x0": "22"}, "case/run": dict(RUN_OK)}  # fmt: skip
    failed = {**rec, "case/run": {**RUN_OK, "failures": "1"}}
    variants = {
        "a": rec,
        "b": rec,
        "c": {**rec, "case/s0": {"res": "00", "o": "12"}},  # an output's digest
        "d": failed,  # a failed run on one side
        "e": failed,  # ... and the same failure on the other
        "f": {**rec, "case/s0": {"res": "00"}},  # an output on one side only
        "g": {**rec, "case/in": {"x0": "23"}},  # another input, the outputs alike
        "h": {**rec, "case/run": {**RUN_OK, "ranks_differ": "2"}},  # the ranks apart
    }
    for n, v in variants.items():
        write_dump(dirs[n], "run", 0, v)
    write_dump(dirs["i"], "run", 0, {**rec, "case/s0": {"res": "00", "o": "12"}}, perturbed=True)  # fmt: skip

    def said(x, y):
        capsys.readouterr()
        return compare(dirs[x], dirs[y]), capsys.readouterr().out

    assert said("a", "b")[0] == 0
    assert said("a", "c")[0] == 1
    assert said("a", "d")[0] == 1
    rc, text = said("d", "e")
    assert rc == 1 and "differ=0" in text and "failed_runs=1" in text
    rc, text = said("a", "f")
    assert rc == 1 and "one_sided=1" in text
    rc, text = said("a", "g")
    assert rc == 1 and "differ=0" in text and "inputs_or_verdicts_differ=1" in text
    assert said("a", "h")[0] == 1
    rc, text = said("a", "i")
    assert rc == 1 and "differ=1" in text and f"{dirs['i']} holds a --perturb run's dump" in text  # fmt: skip
    write_dump(dirs["b"], "run", 1, rec)  # a rank more on one side
    assert said("a", "b")[0] == 1


# ---------------------------------------------------------------- script
def _line(name, res, rank=0):
    extra = ""
    if "D" in res:
        extra += f" D {res['D']} picks_ok {res.get('picks_ok')}"
    if "spread" in res:
        extra += f" spread {res['spread']}"
    if "off" in res:
        extra += f" fp32: off {res['off']:.2%} cos {res['cos']:.5f} chunks_ok {res.get('chunks_ok')}"  # fmt: skip
    last = res["digests"][sorted(res["digests"])[-1]]
    print(
        f"{name} rank {rank}: errs {res['errs']} nan {res['nan']}{extra} | second run "
        + ("IDENTICAL" if not res["repeat"] else f"DIFFERS {res['repeat']}")
        + f" | o {last['o'][:12]}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("group", nargs="?", choices=(*GROUPS, "attn"))
    ap.add_argument("--dump", default="", help="write the digests into DIR")
    ap.add_argument("--perturb", action="store_true", help="negate one input value")
    ap.add_argument("--compare", nargs=2, metavar=("A_DIR", "B_DIR"))
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not args.group:
        ap.error("a group, or --compare A_DIR B_DIR")
    bad, apart = [], {}
    if args.group == "attn":
        ranks = {(name, 0): res for name, res in run_attn(args.perturb).items()}
    elif args.group in ONE_GPU:
        ranks = {(name, 0): res for name, res in run_one_gpu(args.group, args.perturb).items()}  # fmt: skip
    else:
        ranks = run_tp8(args.group, args.perturb)
        apart = _ranks_differ(ranks, args.group)
        bad += [w for ws in apart.values() for w in ws]
    dumps = {}
    for (name, rank), res in sorted(ranks.items()):
        _line(name, res, rank)
        bad += _failures(name, res, rank)
        dumps.setdefault(rank, {}).update(_records(name, res, rank, len(apart.get(name, ()))))  # fmt: skip
    if args.dump:
        for rank, d in dumps.items():
            write_dump(args.dump, args.group, rank, d, args.perturb)
    print("PASS" if not bad else "FAIL:")
    for w in bad:
        print("  " + w)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
