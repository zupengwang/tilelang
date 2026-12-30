"""CUDA scalar FMA fallback GEMM.

Used when a tensor-core MMA path is unavailable for the requested dtype, layout,
or shape combination (e.g. BF16 on SM70 Volta, or shapes that do not satisfy the
SM70 MMA tile constraints). Each thread computes a strided subset of the output
tile using ordinary CUDA-core fused multiply-add instructions.
"""

from __future__ import annotations

from math import gcd, prod

from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.utils.language import is_fragment, is_full_region
from tilelang import language as T
from tilelang.transform.simplify import _Simplify
from tvm.target import Target
from tvm.ir import Range
from tvm import tirx


GEMM_INST_FMA = "cuda.fma"


def _row_fragment(shape, thread_nums: int) -> T.Fragment:
    """Keep each row on the same group of lanes across different column extents."""
    rows, cols = prod(map(int, shape[:-1])), int(shape[-1])
    threads = int(thread_nums)
    # Fragment inversion needs a rectangular domain. Use equally sized row
    # groups even when the row count is not a multiple of the block size.
    groups = min(rows, threads)
    while rows % groups:
        groups -= 1
    # Row reductions shuffle within power-of-two groups of lanes, and
    # require a whole number of participating warps for cross-lane reductions.
    lanes = 1
    while lanes < 32 and rows * (2 * lanes) <= threads:
        lanes *= 2
    if groups * lanes % 32:
        lanes = 1
    # If a row cannot be split evenly, replicate its column partitions so
    # that every lane in the group still owns that row.
    split = gcd(lanes, cols)
    replicas = lanes // split

    def forward(*args):
        indices = args[: len(shape)]
        replica = args[-1].var if replicas > 1 else 0
        row = 0
        for index, extent in zip(indices[:-1], shape[:-1], strict=True):
            row = row * extent + index
        col = indices[-1]
        thread = (row % groups) * lanes + replica * split + col % split
        local = (row // groups) * (cols // split) + col // split
        return thread, local

    return T.Fragment(shape, forward_fn=forward, replicate=replicas)


def _owned_elements(layout, thread_var):
    """Invert (register, thread) to the matrix coordinates and replica id."""
    inverse = layout.inverse()
    size, threads = inverse.get_input_shape()

    def indices(local):
        # GEMM regions have unit leading extents. The inverse appends the
        # replica id after the logical buffer coordinates.
        return inverse.map_forward_index([local, thread_var])[-3:]

    return size, threads, indices


class GemmFMA(GemmBase):
    """CUDA scalar FMA fallback for GEMM combinations without tensor-core MMA."""

    def infer_layout(self, target: Target, thread_nums: int):
        """Group fragment operands by their physical rows, before transposing."""
        return {buf: _row_fragment(buf.shape, thread_nums) for buf in (self.A, self.B, self.C) if is_fragment(buf)}

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_var: tirx.Var,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        """Emit the FMA-fallback GEMM prim_func.

        Each thread accumulates its assigned output elements with a scalar loop
        over ``K``. Shared operands are read directly; fragment operands are
        staged into shared memory first so all threads can read the full tile.
        Casts widen operands to ``accum_dtype`` before multiplication so narrow
        input dtypes stay numerically sound (e.g. BF16 to FP32 accumulation on
        Volta). This path favors correctness and coverage over peak throughput.
        """
        M, N, K = self.M, self.N, self.K
        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion

        A_buf = A_region.buffer
        B_buf = B_region.buffer
        C_buf = C_region.buffer

        assert len(A_region.region) >= 2, "FMA GEMM requires at least 2D A"
        assert len(B_region.region) >= 2, "FMA GEMM requires at least 2D B"
        assert len(C_region.region) >= 2, "FMA GEMM requires at least 2D C"
        if is_fragment(self.A):
            assert is_full_region(A_region), "Fragment input A must be a full region"
        if is_fragment(self.B):
            assert is_full_region(B_region), "Fragment input B must be a full region"
        if is_fragment(self.C):
            assert is_full_region(C_region), "Fragment output C must be a full region"

        stage_A = is_fragment(self.A)
        stage_B = is_fragment(self.B)
        a_rows = A_region.region[-2].extent
        a_cols = A_region.region[-1].extent
        b_rows = B_region.region[-2].extent
        b_cols = B_region.region[-1].extent
        A_other = [r.min for r in A_region.region[:-2]]
        B_other = [r.min for r in B_region.region[:-2]]
        C_other = [r.min for r in C_region.region[:-2]]
        a0 = A_region.region[-2].min
        a1 = A_region.region[-1].min
        b0 = B_region.region[-2].min
        b1 = B_region.region[-1].min
        c0 = C_region.region[-2].min
        c1 = C_region.region[-1].min

        trans_A = self.trans_A
        trans_B = self.trans_B
        clear_accum = self.clear_accum
        a_dtype = self.a_dtype
        b_dtype = self.b_dtype
        accum_dtype = self.accum_dtype
        thread_nums = thread_bounds.extent
        thread_var = thread_var - thread_bounds.min

        c_fragment = is_fragment(C_buf)
        c_layout = layout_map[C_buf] if c_fragment else _row_fragment([M, N], thread_nums)
        c_size, c_threads, c_indices = _owned_elements(c_layout, thread_var)
        a_prefix = () if stage_A else tuple(A_other)
        b_prefix = () if stage_B else tuple(B_other)

        @T.macro
        def stage(src, dst, prefix):
            # Follow the producer's actual layout. Only one replica may write
            # each shared element, even if multiple lanes have a copy.
            size, threads, indices = _owned_elements(layout_map[src], thread_var)
            if thread_var < threads:
                for local in T.serial(size):
                    row, col, replica = indices(local)
                    if replica == 0:
                        dst[row, col] = src[tuple(prefix) + (row, col)]

        @T.prim_func
        def _gemm_fma() -> None:
            A = T.alloc_shared((a_rows, a_cols), a_dtype) if stage_A else A_buf
            B = T.alloc_shared((b_rows, b_cols), b_dtype) if stage_B else B_buf
            accum = T.alloc_local((1,), accum_dtype)

            if stage_A:
                stage(A_buf, A, A_other)
            if stage_B:
                stage(B_buf, B, B_other)
            if stage_A or stage_B:
                T.sync_threads()

            if thread_var < c_threads:
                for local in T.serial(c_size):
                    i, j, replica = c_indices(local)
                    if c_fragment or replica == 0:
                        if clear_accum:
                            accum[0] = T.cast(0, accum_dtype)
                        else:
                            accum[0] = T.cast(C_buf[tuple(C_other) + (c0 + i, c1 + j)], accum_dtype)
                        for k in T.serial(K):
                            a_i = k if trans_A else i
                            a_j = i if trans_A else k
                            b_i = j if trans_B else k
                            b_j = k if trans_B else j
                            accum[0] += T.cast(A[a_prefix + (a0 + a_i, a1 + a_j)], accum_dtype) * T.cast(
                                B[b_prefix + (b0 + b_i, b1 + b_j)], accum_dtype
                            )
                        C_buf[tuple(C_other) + (c0 + i, c1 + j)] = accum[0]

        return _Simplify(_gemm_fma, inline_let=True)
