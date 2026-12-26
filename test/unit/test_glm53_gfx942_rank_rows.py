# SPDX-License-Identifier: Apache-2.0
"""The split of a GLM-5.3 gfx942 launch's rows among the ranks for index scoring
(``gfx942/layout.py``), on Python ints: every row has one rank and one place among that
rank's rows; a request's verify rows fall to different ranks; a rank has its share of
the rows at the most, at TP8 one row up to 8 rows and two at 12 and at 16; and a launch
below ``INDEX_RANK_ROWS`` rows, or one without peers, keeps every row on every rank."""

import pytest

from sgl_amd_mono.glm53.gfx942 import layout as L
from sgl_amd_mono.glm53.gfx942.admission import TP_SIZES, WIDTHS

# the TP size gfx942 serves, and the ranks of a kernel test that gives each of 2 or 4
# GPUs a TP8 shard
RANKS = sorted({2, 4, *TP_SIZES})
SPLIT = [rows for rows in WIDTHS if rows >= L.INDEX_RANK_ROWS]


@pytest.mark.parametrize("npes", RANKS)
@pytest.mark.parametrize("rows", SPLIT)
def test_every_row_has_one_rank_and_one_place_among_its_rows(rows, npes):
    seats = [
        (L.index_row_rank(s, npes), L.index_row_place(s, npes)) for s in range(rows)
    ]
    assert len(set(seats)) == rows
    most = L.index_rank_rows(rows, npes)
    for s, (rank, place) in enumerate(seats):
        assert 0 <= rank < npes and 0 <= place < most
        # the row a rank's place stands for
        assert place * npes + rank == s


@pytest.mark.parametrize("npes", RANKS)
@pytest.mark.parametrize("rows", SPLIT)
def test_a_rank_scores_its_share_of_the_rows(rows, npes):
    mine = [0] * npes
    for s in range(rows):
        mine[L.index_row_rank(s, npes)] += 1
    assert sum(mine) == rows
    assert max(mine) == L.index_rank_rows(rows, npes) == -(-rows // npes)
    # the ranks differ by a row at the most
    assert max(mine) - min(mine) <= 1


@pytest.mark.parametrize("tokens", [4, 6])
def test_a_requests_verify_rows_fall_to_different_ranks(tokens):
    # MTP's verify rows: ``tokens`` consecutive rows a request, which score the
    # request's keys. At TP8 each of them has a rank of its own
    (npes,) = TP_SIZES
    for rows in SPLIT:
        for first in range(0, rows - tokens + 1, tokens):
            ranks = {L.index_row_rank(first + j, npes) for j in range(tokens)}
            assert len(ranks) == tokens


def test_tp8_scores_one_row_a_rank_up_to_8_rows_and_two_at_12_and_16():
    (npes,) = TP_SIZES
    assert {rows: L.index_rank_rows(rows, npes) for rows in WIDTHS} == {
        2: 2,
        4: 1,
        8: 1,
        12: 2,
        16: 2,
    }
    # over the widths a rank's rows are 8 where every rank scoring every row has 42
    assert sum(L.index_rank_rows(rows, npes) for rows in WIDTHS) == 8
    assert sum(WIDTHS) == 42


def test_a_launch_below_the_split_or_without_peers_keeps_every_row():
    assert L.INDEX_RANK_ROWS == 4
    for npes in RANKS:
        assert L.index_rank_rows(2, npes) == 2
    for rows in WIDTHS:
        assert L.index_rank_rows(rows, 1) == rows
