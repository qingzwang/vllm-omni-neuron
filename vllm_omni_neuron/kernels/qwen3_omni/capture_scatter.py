# SPDX-License-Identifier: Apache-2.0
"""Row scatter ``buf[rows[i], :] = src[i, :]`` for the thinker prefill hidden-state capture.

``torch.index_copy_`` on a [2048, 2048] bf16 source lowers to ~45 ms on trn2; this is one
indirect-DMA store per 128-row tile (tiles split across the LNC cores). ``buf`` is written
in place. The kernel returns a [1, H] zero row that the caller adds to the hidden state,
so the write cannot be dead-code eliminated and is ordered before later layers.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

P = 128


def _scatter(buf, src, rows, c: int, n_prgs: int):
    N, H = src.shape
    n_tiles = (N + P - 1) // P
    for t in range(c, n_tiles, n_prgs):
        o = t * P
        sz = min(P, N - o)
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx[0:sz, 0:1], src=rows[o : o + sz, 0:1])
        x = nl.ndarray((P, H), dtype=src.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x[0:sz, :], src=src[o : o + sz, :])
        nisa.dma_copy(
            dst=buf.ap(
                pattern=[[H, sz], [1, H]],
                offset=0,
                vector_offset=idx.ap(pattern=[[1, sz], [1, 1]], offset=0),
                indirect_dim=0,
            ),
            src=x[0:sz, :],
            dge_mode=nisa.dge_mode.swdge,
        )


@nki.jit
def capture_scatter(buf, src, rows):
    """buf: [R, H] (HBM, written in place); src: [N, H] same dtype; rows: [N, 1] int32 (unique)."""
    H = src.shape[1]
    _, n_prgs, c = get_verified_program_sharding_info("capture_scatter", (0, 1), 2)
    dep = nl.ndarray((1, H), dtype=src.dtype, buffer=nl.shared_hbm)
    _scatter(buf, src, rows, c, n_prgs)
    if c == 0:
        z = nl.ndarray((1, H), dtype=src.dtype, buffer=nl.sbuf)
        nisa.memset(dst=z, value=0.0)
        nisa.dma_copy(dst=dep, src=z)
    return dep


@nki.jit
def capture_scatter_test(src, rows, n_rows: int):
    """Test entry: returns a fresh [n_rows, H] buffer with the scattered rows (others undefined)."""
    H = src.shape[1]
    _, n_prgs, c = get_verified_program_sharding_info("capture_scatter", (0, 1), 2)
    out = nl.ndarray((n_rows, H), dtype=src.dtype, buffer=nl.shared_hbm)
    _scatter(out, src, rows, c, n_prgs)
    return out
