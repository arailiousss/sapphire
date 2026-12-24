# Sapphire

**An irreducible, category-theory-native unified general-purpose & bare-metal AI programming language.**

Built from first principles in pure Zig (Stage 0) under Occam's Razor and Lean Engineering, using [Quaternion Householder Network (QHN)](https://github.com/arailiousss/quaternion-householder-network) as its unfakeable mathematical and silicon test oracle.

---

## Mathematical Foundation (The Irreducible Triangle)

Sapphire's core is proved minimal by five impossibility bounds (No-Cloning of silicon, nonlinearity via $F \dashv U$, exact Reverse Derivative scope, Turing completeness via $(\oplus, \operatorname{Tr}_\oplus)$, and higher-order closedness $\otimes \dashv \multimap$):

$$\mathcal{D} \;\hookrightarrow\; \mathcal{C} \;\underset{U}{\overset{F}{\rightleftarrows}}\; \mathcal{L}$$

- **$\mathcal{L}$ (Linear Silicon World):** Symmetric Monoidal Closed + Coproducts + Elgot Trace ($\otimes \dashv \multimap$, $\oplus$, $\operatorname{Tr}_\oplus$) — zero-GC static memory, safe in-place buffer mutation, multi-stream GPU concurrency, leak-free hardware capability wires (`GpuStream`, `VramArena`, `File`, `Allocator`).
- **$\mathcal{C}$ (Pure Copyable World):** Cartesian Closed via Benton's adjunction $F \dashv U$ ($!A \equiv F(U(A))$, $A \Rightarrow B \equiv (!A) \multimap B$) — pure general-purpose data, parsers, compilers, and equational rewrites.
- **$\mathcal{D}$ (Smooth AI Subcategory):** Reverse Derivative Category ($\mathbf{R}: \mathcal{D} \to \mathbf{Lens}(\mathcal{D})$) + bounded `Scan` ($\operatorname{Tr}_\otimes$) — tape-free exact forward/backward, BPTT, RTRL, and direct PTX Tensor Core lowering.

---

## Roadmap

- [x] **Milestone 0:** Irreducible Type Universe (`src/types.zig`), Linear Circuit Graph IR + Static Memory Planner (`src/graph.zig`), Exact CPU Reference Functor (`src/eval.zig`), formal witnesses for Theorems 1–5, and QHN `Q-GLU` + `1D` Cayley `Scan` exact oracles.
- [x] **Milestone 1:** Tape-free Reverse Derivative functor $\mathbf{R}: \mathcal{D} \to \mathbf{Lens}(\mathcal{D})$ & Forward Tangent / RTRL functor $\mathbf{T}: \mathcal{D} \to \mathcal{D}$ (`src/diff.zig`), verified against finite differences, functorial chain rule, higher-order RD.6 Schwarz symmetry (`R∘R`), QHN `Q-GLU` exact adjoint, `1D` Cayley BPTT, and exact cross-tile zero-noise `1D` RTRL.
- [x] **Milestone 2:** Fixed-point Equational Rewriter (`src/rewrite.zig`: β-reduction, constant folding, ring identities, double-negation collapse, commutative CSE, linear-safe DCE) + direct raw `.ptx` GPU backend (`src/ptx.zig`: zero LLVM/Zig NVPTX, `128-bit` `v4` loads/stores, FMA/neg fusion, register-resident `Scan` loops, `0` spills on `sm_120a` & `sm_86`, live RTX 5090 execution via `src/cuda_run.zig`).
- [x] **Milestone 3:** Bijective `.sph` surface equation syntax (`src/parser.zig`: zero function-coloring keywords, single-assignment wires, `(a, b, c)` tuple/array destructuring, `match`/`loop`/`scan`, automatic $\mathcal{D}/\mathcal{C}/\mathcal{L}$ inference & Theorem 1 rejection) + `examples/qhn_core.sph` + `sapphire compile` CLI verified end-to-end `.sph → R → Rewrite → 0-spill PTX → live RTX 5090`.
- [x] **Milestone 4a/4b:** `BF16` boundary PTX lowering (`v2/v4.u32` + `cvt.rn.bf16x2.f32`, `36r/35r` `0` spills, bit-identical `0.00e0` parity & `1.14×` wall-clock vs hand-coded QHN `qglu_bwd_bf16`) + Lean Git Hypothesis A/B discipline (`reject/s1..s3`) + irreducible collective array adjunction (`map`, `reduce_add`, `broadcast`; $\mathbf{R}(\Sigma_N)=\Delta_N, \mathbf{R}(\Delta_N)=\Sigma_N$) lowering to warp `shfl.sync.bfly.b32` + `.shared` reductions (`RMSNorm(2048)` auto-backward from 3 lines of `.sph`: `20` nodes, `38r/36r` `0` spills, `1,862 GB/s` FP32 / `5,440 GB/s` BF16 live on RTX 5090).
- [ ] **Milestone 5:** Bilinear contraction → Tensor Core `mma.sync` lowering (`2D` Householder / QHN layers), higher-order linear closures (`⊸`), native CPU backend & self-hosting.

## Build & Verify

```bash
zig build test
zig build verify

# Inspect D/C/L tiers & static in-place plans for every function in a .sph module
./zig-out/bin/sapphire compile examples/qhn_core.sph

# Differentiate, optimize, and emit raw 0-spill Blackwell PTX directly from .sph source
./zig-out/bin/sapphire compile examples/qhn_core.sph qglu --diff --bf16 --ptx --arch sm_120a
./zig-out/bin/sapphire compile examples/qhn_core.sph rmsnorm --diff --ptx --arch sm_120a
```
