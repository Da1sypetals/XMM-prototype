import time

import einops as ein
import torch
import triton
import triton.language as tl
from halo import Halo
from icecream import ic
from tqdm import trange


# @triton.autotune(
#     configs=[
#         triton.Config(
#             {"BLOCK_SIZE_M": bM, "BLOCK_SIZE_N": bN, "BLOCK_SIZE_K": bK, "GROUP_SIZE_M": 8},
#             num_stages=nstage,
#             num_warps=nwarp,
#         )
#         # for bM in [32, 64, 128]
#         # for bN in [32, 64, 128]
#         # for bK in [32, 64, 128]
#         # for nstage in [2, 3, 4]
#         # for nwarp in [2, 4, 8]
#         for bM in [16, 32]
#         for bN in [16, 32]
#         for bK in [16, 32, 64]
#         for nstage in [3, 4, 5]
#         for nwarp in [4, 8]
#     ],
#     key=["M", "N", "K"],
# )
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8},
            num_stages=4,
            num_warps=4,
        )
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    # Matrix dimensions
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when moving by 1
    # element in a particular dimension. E.g. `stride_am` is how much to increase `a_ptr`
    # by to get the element one row down (A has M rows).
    stride_am,
    stride_ak,  #
    stride_bk,
    stride_bn,  #
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
):
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    # See above `L2 Cache Optimizations` section for details.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # -----------------------------------------------------------
    # Add some integer bound assumptions.
    # This helps to guide integer analysis in the backend to optimize
    # load/store offset address calculation
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    # See above `Pointer Arithmetic` section for details
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` will be converted back to fp16 after the loop.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load the next block of A and B, generate a mask by checking the K dimension.
        # If it is out of bounds, set it to 0.
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)

        # a (m, k)
        # b (k, n)
        a = tl.expand_dims(a, 2)  # (m, k, 1)
        b = tl.expand_dims(b, 0)  # (1, k, n)
        out = tl.sum(tl.sin(a + b), 1)  # (m, n)
        accumulator += out
        # XMM end

        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(tl.float32)

    # -----------------------------------------------------------
    # Write back the block of the output matrix C with masks.
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def xmm(a, b):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.is_contiguous(), "Matrix A must be contiguous"
    M, K = a.shape
    K, N = b.shape
    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)

    # 1D launch kernel where each block gets its own program.
    def grid(META):
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)

    matmul_kernel[grid](
        a,
        b,
        c,  #
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
    )
    return c


def ref(a, b):
    a = ein.rearrange(a, "m k -> m k 1")
    b = ein.rearrange(b, "k n -> 1 k n")
    out = torch.sin(a + b).sum(dim=1)
    return out


def time_n(name, n_rep, func, *args, **kw):
    spinner = Halo(text=f"Running task [{name}]", spinner="dots")
    spinner.start()

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(n_rep):
        func(*args, **kw)
    torch.cuda.synchronize()
    end = time.time()

    spinner.stop()
    print(f"{name} time: {end - start}")

    return end - start


def test(m: int, n: int, k: int):
    device = torch.device("cuda")
    a = torch.rand((m, k), device=device, dtype=torch.float32) - 0.5
    b = torch.rand((k, n), device=device, dtype=torch.float32) - 0.5

    num_warmup = 2
    num_rep = 8

    for _ in trange(num_warmup):
        torch_output = ref(a, b)
        triton_output = xmm(a, b)
        torch.cuda.synchronize()
    print("warmup OK")

    torch_time = time_n("torch", num_rep, ref, a, b)
    triton_time = time_n("triton", num_rep, xmm, a, b)

    print(f"Speedup = {torch_time / triton_time:.3f}")

    ic(torch_output.shape)
    ic(triton_output.shape)

    ic(torch_output[0, :8])
    ic(triton_output[0, :8])

    diff = (triton_output - torch_output).abs().mean()
    ic(diff)


if __name__ == "__main__":
    test(m=768, k=1280, n=1536)
