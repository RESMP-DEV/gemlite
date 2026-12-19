<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/gemlite

## What matters

- A change under `gemlite/triton_kernels/**` keeps the HQQ packing contract `(W_q - zeros) * scales ~= W`.
- Multiple kernel versions (GEMM, Split-K, GEMV, RevSplit-K) coexist by design to cover different matrix shapes.
- Autotune config caches are per GPU model; one JSON cache file serves one GPU model.
- Kernels support 8-, 4-, 2-, and 1-bit weight precision with FP16, BF16, and INT8/FP8 activations.

## Blocking

- A change that breaks the HQQ packing contract `(W_q - zeros) * scales ~= W`.
- A change that loads a cached autotune config across GPU models without a per-model cache file.
- A change that claims MXFP/NVFP support without Triton's native MXFP/NVFP MMA support on the target.
- A change to a kernel that drops support for 8-, 4-, 2-, or 1-bit weight precision.

## Accepted

- Shape-specific kernel variants are intentional, not duplication; the README documents each algorithm's target.
- CUDA 13 `ptxas` is required for Blackwell; that requirement is documented, not a defect.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- The README names no test command; the PR body records the exact command run and its exit code.
- Any performance claim cites the benchmark configuration and the real target GPU it was measured on.
- A packing change is checked against the HQQ contract `(W_q - zeros) * scales ~= W`.
