"""Row ownership across scalar CUDA GEMMs with different output widths (#4472)."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _attention(M, N, D, threads, dtype):
    @T.prim_func
    def main(
        Q: T.Tensor((M, D), dtype),
        K: T.Tensor((N, D), dtype),
        V: T.Tensor((N, D), dtype),
        O: T.Tensor((M, D), T.float32),
    ):
        with T.Kernel(1, threads=threads):
            Qs = T.alloc_shared((M, D), dtype)
            Ks = T.alloc_shared((N, D), dtype)
            Vs = T.alloc_shared((N, D), dtype)
            S = T.alloc_fragment((M, N), T.float32)
            P = T.alloc_fragment((M, N), dtype)
            acc = T.alloc_fragment((M, D), T.float32)
            row_max = T.alloc_fragment((M,), T.float32)
            row_sum = T.alloc_fragment((M,), T.float32)
            T.copy(Q, Qs)
            T.copy(K, Ks)
            T.copy(V, Vs)
            T.gemm(Qs, Ks, S, transpose_B=True, clear_accum=True)
            T.reduce_max(S, row_max, dim=1)
            for i, j in T.Parallel(M, N):
                S[i, j] = T.exp(S[i, j] - row_max[i])
            T.reduce_sum(S, row_sum, dim=1)
            T.copy(S, P)
            T.gemm(P, Vs, acc, clear_accum=True)
            for i, j in T.Parallel(M, D):
                O[i, j] = acc[i, j] / row_sum[i]

    return main


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("arch", ["sm_70", "sm_75"])
def test_fma_bf16_attention_layout(arch):
    # Exercise Volta layout inference even with toolchains that no longer emit sm_70 binaries.
    kernel = tilelang.lower(_attention(32, 16, 32, 32, T.bfloat16), target={"kind": "cuda", "arch": arch})
    assert "mma_sync" not in kernel.kernel_source


def _compile_fma(main):
    # Select the Turing scalar path even on newer GPUs, then assemble for the host GPU.
    major, minor = torch.cuda.get_device_capability()
    target = {"kind": "cuda", "arch": "sm_75", "code": [f"sm_{major}{minor}"]}
    kernel = tilelang.compile(main, target=target, execution_backend="tvm_ffi", out_idx=[3])
    assert "mma_sync" not in kernel.get_kernel_source()
    return kernel


@tilelang.testing.requires_cuda_compute_version_ge(7, 5)
@pytest.mark.parametrize("M, N, D, threads", [(32, 16, 32, 32), (16, 64, 32, 128), (16, 13, 32, 128), (48, 16, 24, 32)])
def test_fma_attention_matches_torch(M, N, D, threads):
    kernel = _compile_fma(_attention(M, N, D, threads, T.float32))
    q, k, v = [torch.randn((rows, D), device="cuda") * 0.25 for rows in (M, N, N)]
    ref = torch.softmax(q.double() @ k.double().T, dim=1) @ v.double()
    torch.testing.assert_close(kernel(q, k, v), ref.float(), rtol=1e-4, atol=1e-5)


@tilelang.testing.requires_cuda_compute_version_ge(7, 5)
@pytest.mark.parametrize("stage_a", [False, True])
def test_fma_transposed_fragment_b(stage_a):
    @T.prim_func
    def main(
        A: T.Tensor((1, 8, 16), T.float32),
        B: T.Tensor((1, 24, 8), T.float32),
        C: T.Tensor((1, 16, 24), T.float32),
        O: T.Tensor((1, 16, 24), T.float32),
    ):
        with T.Kernel(1, threads=64):
            X = T.alloc_fragment(A.shape, T.float32) if stage_a else T.alloc_shared(A.shape, T.float32)
            Y = T.alloc_fragment(B.shape, T.float32)
            Z = T.alloc_fragment(C.shape, T.float32)
            T.copy(A, X)
            T.copy(B, Y)
            T.copy(C, Z)
            T.gemm(X, Y, Z, transpose_A=True, transpose_B=True, clear_accum=False)
            T.copy(Z, O)

    kernel = _compile_fma(main)
    a, b, c = [torch.randn(shape, device="cuda") for shape in ((1, 8, 16), (1, 24, 8), (1, 16, 24))]
    ref = a.double().mT @ b.double().mT + c.double()
    torch.testing.assert_close(kernel(a, b, c), ref.float(), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    tilelang.testing.main()
