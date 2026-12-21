# SPDX-License-Identifier: Apache-2.0
"""K3's balanced dn shares on CPU (Muse Spark gfx950): the kernel's own arithmetic
(``ffn.dn_range`` and what it calls) on plain ints. Every dn item is some CTA's
exactly once at every plan size; under TP experts each CTA of the plan's last,
partial ug round holds exactly one dn item, the one of its own last ug item's tile,
and the other CTAs share the earlier items within their cap; a plan without a full
ug round, and EP, keep the shares in place order."""

import pytest

from sgl_amd_mono.common.plan import BLOCKS

TILES = range(0, 129)  # (a 16-row step's plan has at most 128 tiles)
# the plans of TILES whose shares leave place order, by TP size (TP 8: up to 64
# tiles, an 8-row step's plans; past them, a 16-row step's without the ug queue)
TP8_8 = [17, 18, 19, 20, 21, 22, 23, 25, 26, 33, 34, 35, 36, 37, 49, 50, 51, 52]
TP8_16 = [65, 66, 67, 81, 82, 97, 98, 113, 114]
CHANGED = {
    1: [],
    2: [5, 9, 13],
    4: [9, 10, 11, 13, 17, 18, 25, 26, 33, 41, 49, 57],
    8: TP8_8 + TP8_16,
}


def _ffn():
    # The stage modules build FlyDSL kernels with AITER's buffer ops: the CPU runner
    # has no AITER, the unit tests in the SGLang ROCm image run this.
    pytest.importorskip("aiter")
    from sgl_amd_mono.muse_spark.gfx950.stages import ffn

    return ffn


def _ctx(ffn, npes=8, tpx=True):
    dims = ffn.tpx_dims(npes) if tpx else {"ug_t": ffn.UG_T, "dn_t": ffn.DN_T}
    return {"tpx": tpx, "ug_dyn": False, "xq_pre": True, **dims}


def _plan(ffn, c, n_tiles):
    """Every CTA's dn items of a plan of ``n_tiles``: ``dn_range`` a CTA."""
    td = n_tiles * c["dn_t"]
    out = []
    for bid in range(BLOCKS):
        d0, n = ffn.dn_range({**c, "bid": bid}, n_tiles)
        assert 0 <= d0 <= d0 + n <= td, (n_tiles, bid, d0, n)
        out.append(range(d0, d0 + n))
    return out


def _in_place_order(ffn, c, n_tiles):
    """The shares in place order (``dn_place`` without the spread), and the caps."""
    caps = ffn.dn_caps(n_tiles, c["ug_t"], c["dn_t"])
    td = n_tiles * c["dn_t"]
    out = []
    for bid in range(BLOCKS):
        j = ffn.dn_share_place(bid, caps[0], caps[3])
        out.append(range(*ffn.dn_place(j, caps, td)))
    return out, caps


@pytest.mark.parametrize("npes,tpx", [(1, True), (2, True), (4, True), (8, True), (8, False)])  # fmt: skip
def test_every_dn_item_is_handed_out_once(npes, tpx):
    ffn = _ffn()
    c = _ctx(ffn, npes, tpx)
    for n_tiles in TILES:
        seen = sorted(q for r in _plan(ffn, c, n_tiles) for q in r)
        assert seen == list(range(n_tiles * c["dn_t"])), n_tiles


@pytest.mark.parametrize("npes", [1, 2, 4, 8])
def test_tp_experts_hand_the_last_ug_round_one_item_a_cta(npes):
    ffn = _ffn()
    c = _ctx(ffn, npes)
    ug_t, dn_t = c["ug_t"], c["dn_t"]
    assert ffn.dn_spread(c)
    assert ug_t == dn_t and BLOCKS % ug_t == 0  # a tile's ug items run in one round
    changed = []
    for n_tiles in TILES:
        plan = _plan(ffn, c, n_tiles)
        shares, (na, cap_a, _, h) = _in_place_order(ffn, c, n_tiles)
        # the ug items are round-robin (CTA bid's k-th: bid + BLOCKS k): the plan's
        # last h are the partial round's, one a heavy CTA (bid < h)
        early = n_tiles * ug_t - h
        if h == 0 or early == 0 or na * cap_a < early:
            # no partial round, no full round, or the caps are short
            assert plan == shares, n_tiles
            continue
        if plan != shares:
            changed.append(n_tiles)
        for bid, r in enumerate(plan):
            if bid < h:
                # a heavy CTA: the dn item of its own last ug item's tile, alone
                assert list(r) == [early + bid], (n_tiles, bid)
                assert r[0] // dn_t == (early + bid) // ug_t
            else:
                # a light CTA: early items only, within its cap; without an item its
                # range starts past the plan (the prefetch an empty share makes)
                assert len(r) <= cap_a and (not r or r[-1] < early), (n_tiles, bid)
                assert r or r.start == n_tiles * dn_t, (n_tiles, bid)
    assert changed == CHANGED[npes]


def test_the_spread_at_tp8():
    """An 8-row step at TP 8: a plan of fewer than 16 tiles (no full ug round) stays
    in place order, and so does one of exactly 16 (no partial round); the 33-tile
    plan: in place order six CTAs hold the last tile's 16 items (three each on five
    of them) while 80 CTAs have none; spread, the 16 CTAs that ran its ug items take
    one each."""
    ffn = _ffn()
    c = _ctx(ffn, 8)
    for n in range(0, 17):
        assert _plan(ffn, c, n) == _in_place_order(ffn, c, n)[0], n
    assert _plan(ffn, c, 17) != _in_place_order(ffn, c, 17)[0]
    last = range(32 * 16, 33 * 16)  # the 33rd tile's items

    def holders(plan):
        return sorted(sum(q in last for q in r) for r in plan if any(q in last for q in r))  # fmt: skip

    shares, _ = _in_place_order(ffn, c, 33)
    spread = _plan(ffn, c, 33)
    assert holders(shares) == [1, 3, 3, 3, 3, 3] and sum(not r for r in shares) == 80
    assert holders(spread) == [1] * 16 and sum(not r for r in spread) == 69
    assert all(len(r) <= 3 for r in spread)


def test_ep_keeps_the_shares_in_place_order():
    ffn = _ffn()
    c = _ctx(ffn, tpx=False)
    assert not ffn.dn_spread(c)
    for n_tiles in TILES:
        assert _plan(ffn, c, n_tiles) == _in_place_order(ffn, c, n_tiles)[0], n_tiles
