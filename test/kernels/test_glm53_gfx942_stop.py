# SPDX-License-Identifier: Apache-2.0
"""A stalled rank stops every rank of a GLM-5.3 gfx942 launch that splits its rows.

From 4 rows a launch that runs an indexer gives each row one rank, which pushes the
row's top-k list to the others; a rank's wait for the other rows' lists is the first
of a launch that depends on another GPU. An injected fault
(``SGLANG_AMD_MONO_FAULT_INJECT``) stalls rank 1 at its first wait, before it pushes
its rows' lists: at its deadline rank 1 stops and flags its peers, so each rank must
stop without finishing the step. Rank 1's deadline is the short one and the other
ranks keep the default: they stop on rank 1's flag, well inside a deadline of their
own. With one deadline for every rank the others' waits time out as well, about when
rank 1's does, and a rank whose own wait times out flags every rank each time that
wait checks (the shared guard's ``fail``): the runtime can then report a fault of it
on a page of the guard's flags, where a deliberate stop reports the null page. The
kernel log holds only the first reports of a burst of faults, so the address the
runtime prints for a rank is the one to read. The harness spawns and waits for each
rank itself: a torchrun-style launcher tears the group down when a rank dies, which
would hide whether each rank stopped on its own.

On a host with fewer GPUs than the TP size the ranks are 4 or 2, each holding a shard
of the TP size (``--shard-tp``), as in ``test_glm53_gfx942_kernels.py``."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

from sgl_amd_mono.glm53.gfx942 import admission

WORKER = Path(__file__).with_name("glm53_gfx942") / "check_stop.py"
STEPS = 12  # a clean run's steps; more than the latest injected `after`
DEADLINE_S = 6.0  # the stalled rank's wait deadline (check_stop.SHORT_DEADLINE_S)
# host slack over one such deadline for a peer to see the flag and tear down
STOP_MARGIN_S = 15.0


def _gfx942_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx942" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


(TP,) = admission.TP_SIZES
RANKS = next((n for n in (TP, 4, 2) if n <= _gfx942_gpus()), 0)


@unittest.skipIf(RANKS < 2, "needs gfx942 GPUs: 8 for TP8, at least 2")
class TestStalledRankStopsASplitLaunch(CustomTestCase):
    def _spawn(self, fault, hard_timeout):
        """Spawn one worker a rank and wait for each on its own; return per-rank dicts
        of the stop time in seconds from the spawn (absent for a rank killed at the
        hang limit), the return code and the completed steps."""
        progress = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, progress, ignore_errors=True)
        procs = {}
        for r in range(RANKS):
            env = {**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}
            if fault:
                env["SGLANG_AMD_MONO_FAULT_INJECT"] = fault  # rank:site:after
            procs[r] = subprocess.Popen(
                [sys.executable, str(WORKER),
                 "--rank", str(r), "--world-size", str(RANKS),
                 "--shard-tp", str(TP if RANKS != TP else 0),
                 "--init-file", str(progress / "init"), "--steps", str(STEPS),
                 "--progress-dir", str(progress)],
                env=env,
            )  # fmt: skip
        t0 = time.monotonic()
        stop = {}
        while len(stop) < RANKS and time.monotonic() - t0 < hard_timeout:
            for r, p in procs.items():
                if r not in stop and p.poll() is not None:
                    stop[r] = time.monotonic() - t0
            time.sleep(0.1)
        # the hang limit only: a rank that never stopped is killed
        for r, p in procs.items():
            if r not in stop:
                p.kill()
                p.wait()
        done = {}
        for r in range(RANKS):
            f = progress / f"rank{r}.log"
            done[r] = sum(1 for _ in open(f)) if f.exists() else 0
        rc = {r: procs[r].returncode for r in range(RANKS)}
        return stop, rc, done

    def test_a_clean_run_finishes_every_rank(self):
        # every list arrives: no fault, every rank finishes every step and exits 0
        stop, rc, done = self._spawn(None, hard_timeout=900)
        self.assertEqual(set(stop), set(range(RANKS)), "a rank hung on the clean run")
        for r in range(RANKS):
            self.assertEqual(rc[r], 0, f"rank {r} clean exit {rc[r]}")
            self.assertEqual(done[r], STEPS, f"rank {r} did {done[r]} steps")

    def test_a_stalled_rank_stops_every_rank(self):
        # rank 1 has rows 1 and 3 at 2 ranks, row 1 at more: an early and a late stall
        for after in (3, 6):
            tag = f"after{after}"
            stop, rc, done = self._spawn(f"1:1:{after}", hard_timeout=420)
            print(f"{tag}: steps done {done}, stopped at {stop} s, exit codes {rc}")
            self.assertEqual(
                set(stop),
                set(range(RANKS)),
                f"{tag}: a rank hung {sorted(set(range(RANKS)) - set(stop))}",
            )
            for r in range(RANKS):
                self.assertGreaterEqual(
                    done[r], after, f"{tag}: rank {r} ran {done[r]} < {after}"
                )
                self.assertLess(done[r], STEPS, f"{tag}: rank {r} finished all")
                # no rank finishes a step whose lists the stalled rank did not push
                self.assertEqual(
                    done[r], done[1], f"{tag}: rank {r} ran {done[r]} != {done[1]}"
                )
                self.assertNotEqual(rc[r], 0, f"{tag}: rank {r} exited 0")
            bound = stop[1] + DEADLINE_S + STOP_MARGIN_S  # the faulted rank is rank 1
            for r in range(RANKS):
                self.assertLessEqual(
                    stop[r],
                    bound,
                    f"{tag}: rank {r} stopped at {stop[r]:.1f}s > {bound:.1f}s",
                )


if __name__ == "__main__":
    unittest.main()
