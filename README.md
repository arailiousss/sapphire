# Sapphire

**An irreducible, category-theory-native unified general-purpose & bare-metal AI programming language.**

Built from first principles in pure Zig (Stage 0) under Occam's Razor and Lean Engineering, using [Quaternion Householder Network (QHN)](https://github.com/arailiousss/quaternion-householder-network) as its unfakeable mathematical and silicon test oracle.

---

## Mathematical Foundation (The Irreducible Triangle)

Sapphire's core is proved minimal by five impossibility bounds (No-Cloning of silicon, nonlinearity via $F \dashv U$, exact Reverse Derivative scope, Turing completeness via $(\oplus, \mathrm{Tr}_{\oplus})$, and higher-order closedness $\otimes \dashv \multimap$):

$$\mathcal{D} \quad \hookrightarrow \quad \mathcal{C} \quad \underset{U}{\overset{F}{\rightleftarrows}} \quad \mathcal{L}$$

- **$\mathcal{L}$ (Linear Silicon World):** Symmetric Monoidal Closed + Coproducts + Elgot Trace ($\otimes \dashv \multimap$, $\oplus$, $\mathrm{Tr}_{\oplus}$) — zero-GC static memory, safe in-place buffer mutation, multi-stream GPU concurrency, leak-free hardware capability wires (`GpuStream`, `VramArena`, `File`, `Allocator`).
- **$\mathcal{C}$ (Pure Copyable World):** Cartesian Closed via Benton's adjunction $F \dashv U$ ($!A \equiv F(U(A))$, $A \Rightarrow B \equiv (!A) \multimap B$) — pure general-purpose data, parsers, compilers, and equational rewrites.
- **$\mathcal{D}$ (Smooth AI Subcategory):** Reverse Derivative Category ($\mathbf{R}: \mathcal{D} \to \mathbf{Lens}(\mathcal{D})$) + bounded `Scan` ($\mathrm{Tr}_{\otimes}$) — tape-free exact forward/backward, BPTT, RTRL, and direct PTX Tensor Core lowering.

---

## Roadmap

- [x] **Milestone 0:** Irreducible Type Universe (`src/types.zig`), Linear Circuit Graph IR + Static Memory Planner (`src/graph.zig`), Exact CPU Reference Functor (`src/eval.zig`), formal witnesses for Theorems 1–5, and QHN `Q-GLU` + `1D` Cayley `Scan` exact oracles.
- [x] **Milestone 1:** Tape-free Reverse Derivative functor $\mathbf{R}: \mathcal{D} \to \mathbf{Lens}(\mathcal{D})$ & Forward Tangent / RTRL functor $\mathbf{T}: \mathcal{D} \to \mathcal{D}$ (`src/diff.zig`), verified against finite differences, functorial chain rule, higher-order RD.6 Schwarz symmetry (`R∘R`), QHN `Q-GLU` exact adjoint, `1D` Cayley BPTT, and exact cross-tile zero-noise `1D` RTRL.
- [x] **Milestone 2:** Fixed-point Equational Rewriter (`src/rewrite.zig`: β-reduction, constant folding, ring identities, double-negation collapse, commutative CSE, linear-safe DCE) + direct raw `.ptx` GPU backend (`src/ptx.zig`: zero LLVM/Zig NVPTX, `128-bit` `v4` loads/stores, FMA/neg fusion, register-resident `Scan` loops, `0` spills on `sm_120a` & `sm_86`, live RTX 5090 execution via `src/cuda_run.zig`).
- [x] **Milestone 3:** Bijective `.sph` surface equation syntax (`src/parser.zig`: zero function-coloring keywords, single-assignment wires, `(a, b, c)` tuple/array destructuring, `match`/`loop`/`scan`, automatic $\mathcal{D}/\mathcal{C}/\mathcal{L}$ inference & Theorem 1 rejection) + `examples/qhn_core.sph` + `sapphire compile` CLI verified end-to-end `.sph → R → Rewrite → 0-spill PTX → live RTX 5090`.
- [x] **Milestone 4a/4b:** `BF16` boundary PTX lowering (`v2/v4.u32` + `cvt.rn.bf16x2.f32`, `36r/35r` `0` spills, bit-identical `0.00e0` parity & `1.14×` wall-clock vs hand-coded QHN `qglu_bwd_bf16`) + Lean Git Hypothesis A/B discipline (`reject/s1..s3`) + irreducible collective array ops (`map`, `sum`, `broadcast`; $\mathbf{R}(\Sigma_N)=\Delta_N, \mathbf{R}(\Delta_N)=\Sigma_N$) lowering to warp `shfl.sync.bfly.b32` + `.shared` reductions (`RMSNorm(2048)` auto-backward from 3 lines of `.sph`: `20` nodes, `38r/36r` `0` spills, `1,862 GB/s` FP32 / `5,440 GB/s` BF16 live on RTX 5090).
- [x] **Milestone 5:**
  - **5a (Tensor Core `mma.sync` + `ldmatrix` `S5`):** Bilinear `matmul` + `transpose` (exact closed-form $\mathbf{R}$ across all 4 transpose layouts + $\mathbf{R}\circ\mathbf{R}$ Schwarz + rewriter transpose fusion) lowering directly to raw PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + warp `ldmatrix.sync.aligned.m8n8.x4`/`.x4.trans` (`64r/63r` `0` spills on `sm_120a` & `sm_86`, **`176.5–178.5 TFLOP/s`** = **`93.2%–95.5%` of NVIDIA Blackwell `cuBLAS 13`** on QHN T1 `4096×2048×2048` BF16 with zero cuBLAS/LLVM; `reject/s4,s6,s7` archived).
  - **5b (Closed Monoidal $\otimes \dashv \multimap$ & Benton $F \dashv U$):** First-class linear closures (`curry`/`apply`, `fn(x: A) -o ...`), Benton `!` promotion/dereliction (`box`/`unbox`), higher-order β-reduction straight into smooth $\mathcal{D}$, and Theorem 1/2 rejection of linear closure clone/drop/box smuggling.
  - **5c (Direct Native x86_64 CPU Backend):** Raw Linux x86_64 SSE2/ALU/branch/loop machine-code emitter (`src/x86.zig`, zero LLVM, zero C compiler, zero `libc`) verified on `Q-GLU` auto-bwd, `1D` Cayley `Scan`, `RMSNorm(2048)` auto-bwd, and Turing-complete Elgot $\mathrm{Tr}_{\oplus}$ (`sum_to(1_000_000)`).
- [x] **Milestone 6:**
  - **6a (Full QHN Block & Dual-Stream `GpuStream` CUDA Graph):** End-to-end 5-kernel QHN FFN block (`RMSNorm1024 → [s0: Linear_U || s1: Linear_Z] → Q-GLU → Linear_O`) compiled 100% from `.sph` (zero LLVM, zero cuBLAS) with concurrent dual-stream CUDA Graph capture & replay (`0.058 ms`, **`110.7 TFLOP/s` effective** live on RTX 5090).
  - **6b (`sapphire run`, Standalone Static ELF64 Emitter & Linear Heap `Buf`):** Linear dynamic heap token `Buf` strictly in $\mathcal{L}$ (`alloc_buf`/`load_buf`/`store_buf`/`free_buf` → Linux `SYS_mmap`/`SYS_munmap`, compile-time Theorem 1 leak & use-after-free rejection), `sapphire run` native x86_64 runner, and `sapphire build-elf` direct `~1 KiB` static Linux x86_64 ELF64 binary emitter (`src/elf.zig`, zero LLVM, zero `ld`, zero `libc`).
- [x] **Milestone 7 (Full Tier-1 QHN Training Completeness):**
  - **7a (Bidirectional `Scan` GPU BPTT/RTRL & Zero-Op `SYRK`):** Multi-array bidirectional `Op.scan` collapsing `R(cayley_1d)` to 2 nodes with bank-conflict-free `.shared` trajectory caching (`47r/48r` `0` spills, `0.031 ms` / `1,650 GB/s`), GPU `T(cayley_1d)` 1D RTRL (`48r/56r`, `0.025 ms`), and zero-op upper-triangle Tensor Core `SYRK` (`136/256` CTAs, `106.5` eq. TFLOP/s).
  - **7b (`reduce(.max)`, `index`/`scatter_add`, `CrossEntropy256`, `Embed256` & Hamilton-4 MTP):** Auto-differentiated `CrossEntropy256` (`24r/26r` `0` spills, `0.015 ms`, `err = 1.76e-7`), tied `Embed256` atomic `red.global.add.f32` auto-bwd (`26r/26r` `0` spills, `0.00e0`), and Hamilton-4 orthogonal projection (`5.55e-17`).
  - **7c (QHN `2D` Householder Compact WY & Exact `2D` RTRL):** `tril` + `tri_solve` (4-warp `shfl.sync.idx.b32` `0`-spill solver at `36r/36r`, `0.019 ms`), `M%32==0` Tensor Core `mma.sync` (`0.005 ms` on 64 T1 heads), 15-line `.sph` `wy_2d_chunk` matching sequential `2D` Householder to `2.22e-16` and cross-tile `2D` RTRL to `1.25e-16`.
  - **7d (`.sph`-Driven Multi-Stream GPU DAG Compiler & Epilogue Fusion):** `src/gpu_dag.zig` compiles single `.sph` functions (`qhn_ffn_block`, `muon_polar_step`) directly into fused Tensor Core scaled-residual epilogues, half-FLOP `SYRK`s, and automatic `s0 || s1` concurrent CUDA Graphs.
- [x] **Milestone 8 (Tier-2 Systems & Self-Hosting Readiness):**
  - **8a (Byte `Buf`, Linear `File` OS Syscalls & `argv` ELF64):** Byte-addressable `load_u8`/`store_u8` (`0` new IR ops), linear `File` syscalls (`open_file`/`read_file`/`write_file`/`write_stdout`/`close_file` with Theorem 1 leak & use-after-close rejection), char/string literals & `write_str`, and `(Buf, Bits) -> Bits` `argv[1]` static ELF64 entry stub.
  - **8b (Source `line:col` Diagnostics):** Column-exact `file:line:col` + source caret (`^`) rendering for parse errors and Theorem 1 linearity violations.
  - **8c (Multi-File `import`, Named `struct` & Tagged `enum`):** Zero-IR-op bijective desugaring into $\otimes$ and $\oplus$ (smooth structs auto-differentiate in $\mathcal{D}$; linear structs obey Theorem 1; N-variant enums lower to nested `branch`).
  - **8d (Complete Native x86_64 & Real Multi-File ELF64 Tool):** Hardware x87 `exp2`/`log2` (`0` `libm`), `matmul`/`transpose`/`tril`/`tri_solve`/`reshape` on native x86_64 (`R(CrossEntropy256)` exact to `< 1e-13`), plus multi-file [sph_wc.sph](examples/sph_wc.sph) + [sph_lib.sph](examples/sph_lib.sph) compiling straight into a `~2 KiB` standalone static zero-`libc` Linux ELF64 binary.
- [x] **Milestone 9 (True 3-Stage Self-Hosting Fixed-Point Bootstrap):**
  - **9a (Module-Level `Op.call`, Recursion & 2-Arg `argv` ELF64):** Two-pass `.sph` function signatures + native x86_64 `CALL rel32` linking (`src/x86.zig`), 2-arg & 3-arg `argv` static ELF64 entry stubs (`src/elf.zig`), and `0o755` executable file creation in `open_file`.
  - **9b–9c (Cryptographic 3-Stage Fixed Point):** Pure `.sph` self-hosting compiler enforcing Theorem 1 linearity (`Buf`/`File` leak, clone & asymmetric `match` rejection) and reaching a cryptographic bit-for-bit fixed point **`sha256(S2) == sha256(S3)`** with zero Zig/LLVM/`ld`/`libc`.
- [x] **Milestone 10 (100% Full Self-Hosting of the ENTIRE AI + Systems Compiler $\mathcal{D} \hookrightarrow \mathcal{C} \rightleftarrows \mathcal{L}$ + `S8–S19` Scientific Optimization Campaign):**
  - **Modular 8-File Pure-Sapphire Compiler (`stage1/`, `15,642` LoC, `0` new IR ops):** [sapphire.sph](stage1/sapphire.sph), [core.sph](stage1/core.sph) (32 MiB demand-paged single linear `Buf` arena, zero-op IEEE-754 FP64/FP32 bit conversions, Type Pool with linear `Buf`/`File`/`GpuCtx`/`Vram`/`GpuMod`, Lexer, deduplicating multi-file `import`), [x86_elf.sph](stage1/x86_elf.sph) (`.rodata` string pool + `rep movsb`, 5-GPR callee-saved register allocator `{rbx, rbp, r14, r15, r12}` with chordal scoped recycling, size-bounded `<112`-tok Elgot $\mathrm{Tr}_{\oplus}$ inlining + coproduct continuation fusion `[exit, cont] ∘ f`, demand-driven reachability DCE, Theorem 1 linearity, static zero-`libc` ELF64 & on-demand minimal `DT_NEEDED "libcuda.so.1"` dynamic ELF64), [graph.sph](stage1/graph.sph) (doubly-linked Categorical Circuit Graph IR & full $\mathcal{D}$-world parser), [diff.sph](stage1/diff.sph) (tape-free Reverse Derivative $\mathbf{R}$ with shared-primal `R(map)`, Forward Tangent / RTRL $\mathbf{T}$, categorical functor fusion `map(f, map(g, xs)) ⇒ map(f ∘ g, xs)`, and fixed-point Algebraic Rewriter), [ptx_core.sph](stage1/ptx_core.sph) (vectorized `v4.f32`/`BF16`/`FP8 e4m3`/Blackwell OCP `MXFP8`, FMA/neg fusion, warp `shfl.sync.bfly.b32` collectives, `.shared`-cached bidirectional `Scan` BPTT/RTRL), [ptx_tc.sph](stage1/ptx_tc.sph) (Tensor Core `ldmatrix.x4` + `mma.sync.aligned.m16n8k16` BF16, Blackwell `m16n8k32` FP8 `e4m3`, & Blackwell hardware OCP `MXFP8` `kind::mxf8f6f4.block_scale` GEMM/SYRK with fused scaled-residual epilogue `C = A·B + s·D`, 4-warp `shfl.sync.idx.b32` `tri_solve32`, atomic `Embed256`), and [gpu_dag.sph](stage1/gpu_dag.sph) (self-hosted multi-kernel GPU DAG compiler with automatic `s0 || s1` dual-stream scheduling & self-contained `// SAPPHIRE_DAG` manifest).
  - **Cryptographic 3-Stage Fixed Point & Self-Compiled CPU Speed (`S8–S12, S16–S17`; `reject/s11` archived):** Stage 0 (Zig) → `S1` (`3,020,825 B`); `S1` → `S2` == `S3` (**`863,190 B`**, `-71.4%` smaller than Stage 0, `sha256(S2) == sha256(S3)`); standalone static zero-`libc` `sum_to` shrank **`959 B → 397 B`** (`-58.6%`, zero loads/stores in hot loop) and sped up **`6.17×`** (`222 ms → 36 ms` on `100M` iterations).
  - **Native Blackwell FP8 `e4m3` (`m16n8k32`) Tensor Cores (`S15`, `M10.3`):** `64×64×64` tile in `10 KiB` `.shared` (`<= 64r`, `0` spills, `0.00e0` bit-exact parity vs FP64 → `e4m3`), hitting **`365.9 TFLOP/s` NT (`1.91×`)**, **`317.4 TFLOP/s` NN (`1.69×`)**, and **`514.9 eq. TFLOP/s` SYRK (`1.85×`)** on QHN T1 `4096×2048×2048` / `2048³` live on RTX 5090 (`sm_86` Ampere cleanly rejected).
  - **100% Pure-Sapphire `S3` Multi-Kernel GPU DAG Compiler (`S18`, `M10.4`):** 27/27 emitted stages across 6 modules (`sm_120a` & `sm_86`) assemble with **`0` spills** and `<= 64r`; live RTX 5090 dual-stream CUDA Graphs: **QHN Residual FFN (5k, 1 fused res, `s0 || s1`)** BF16 `0.059 ms` (`109.7 TF/s`) → **FP8 `0.035 ms` (`186.7 TF/s`, `1.70×`, `err=0.0e0`)**; **Resolvent Muon Polar-5 (4k, 2× SYRK, 1 fused res)** BF16 `0.068 ms` (`95.2 TF/s`) → **FP8 `0.041 ms` (`157.2 TF/s`, `1.65×`, `<= 1` e4m3 ULP)**.
  - **Linear CUDA Capability Tokens in $\mathcal{L}$ & Direct Pure-Sapphire GPU Binary (`S19`, `M10.5`):** Linear `GpuCtx`, `Vram`, and `GpuMod` tokens (6/6 Theorem 1 leak/clone/UAF violations rejected at compile time) + on-demand minimal `DT_NEEDED "libcuda.so.1"` ELF64 emitter (`0` `libc`, `0` PLT, eager `R_X86_64_GLOB_DAT`, CPU-only binaries remain 100% static 1-PHDR zero-`libc`): `S3` compiles [s3_gpu_fp8.sph](examples/s3_gpu_fp8.sph) into a standalone **`8,488`-byte** binary that directly executes `S3`'s `1024³` Blackwell FP8 `m16n8k32` cubin live on RTX 5090 with exact bit-perfect output sum **`121626624`** across all `1,048,576` elements!
  - **Native Blackwell Hardware OCP MXFP8 (`S20`, `M10.6` — Pure Sapphire `stage1/` only, `0` Stage 0 PTX duplication):** Contiguous single-buffer Coalesced-SF layout (`[R×C e4m3 | (C/64)×R u16 ue8m0]`, `1.03125 B/elem` = `-48.4%` vs BF16, `0` extra `.shared` on `NT`/`SYRK`) lowering directly to `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0` + `cvt.rp.satfinite.ue8m0x2.f32` with zero-smem 2-shfl residual-fused epilogue, 3-shfl `SYRK` mirror, and online `NN` K-requantization (`12/12` `S3`-emitted entries `<= 64r`, `0` spills; `sm_86` cleanly rejected with `990082`). Live RTX 5090 results: **`0.0e0` exact across 27 orders of magnitude (`2^-46..2^+46`)** on both `NT` & `NN`, `SYRK` bit-identical to full `NT`, `1024³` **`214.6 TF/s` NT (`1.26×` faster than Plain FP8 / `2.35×` vs BF16)**, **`243.8 eq. TF/s` SYRK (`1.22×` vs Plain FP8 / `2.27×` vs BF16)**, **QHN Residual FFN DAG `0.031 ms` (`209.0 TF/s`, `1.90×` vs BF16, `1.13×` vs Plain FP8)**, and **Muon Polar-5 DAG `0.045 ms` (`142.9 TF/s`, `1.51×` vs BF16, `err=0.00e0` exact stage-by-stage)**.

## Build & Verify

```bash
zig build test
zig build verify

# Inspect D/C/L tiers & static in-place plans for every function in a .sph module
./zig-out/bin/sapphire compile examples/qhn_core.sph

# Differentiate, optimize, and emit raw 0-spill Blackwell PTX directly from .sph source
./zig-out/bin/sapphire compile examples/qhn_core.sph qglu --diff --bf16 --ptx --arch sm_120a
./zig-out/bin/sapphire compile examples/qhn_core.sph rmsnorm --diff --ptx --arch sm_120a

# Run any .sph function natively on x86_64 (zero LLVM, zero libc)
./zig-out/bin/sapphire run examples/qhn_core.sph sum_to 1000000
./zig-out/bin/sapphire run examples/qhn_core.sph buf_sum 42

# Compile a .sph function directly to a standalone ~1-2 KiB static Linux x86_64 ELF64 executable
./zig-out/bin/sapphire build-elf examples/qhn_core.sph sum_to -o /tmp/sum_to && /tmp/sum_to 1000000
./zig-out/bin/sapphire build-elf examples/sph_wc.sph count_lines -o /tmp/sph_wc && /tmp/sph_wc examples/qhn_core.sph

# Execute the full 3-stage self-hosting fixed-point bootstrap (0 Zig, 0 LLVM, 0 ld, 0 libc!)
./zig-out/bin/sapphire build-elf stage1/sapphire.sph main -o /tmp/sapphire_s1
/tmp/sapphire_s1 stage1/sapphire.sph /tmp/sapphire_s2
/tmp/sapphire_s2 stage1/sapphire.sph /tmp/sapphire_s3
sha256sum /tmp/sapphire_s2 /tmp/sapphire_s3

# Emit raw 0-spill Blackwell PTX (BF16, FP8 e4m3, Hardware OCP MXFP8, & multi-kernel GPU DAGs) directly from pure-Sapphire S3 (0 Zig!)
/tmp/sapphire_s3 examples/qhn_core.sph /tmp/qglu_bwd.ptx db1:qglu
/tmp/sapphire_s3 examples/qhn_core.sph /tmp/linear_fp8.ptx f81:linear_nt
/tmp/sapphire_s3 examples/qhn_core.sph /tmp/linear_mxfp8.ptx fm1:linear_nt
/tmp/sapphire_s3 examples/qhn_core.sph /tmp/ffn_mxfp8_dag.ptx gm1:qhn_ffn_block
/tmp/sapphire_s3 examples/qhn_core.sph /tmp/muon_mxfp8_dag.ptx gm1:muon_polar_step

# Compile & run a 100% pure-Sapphire linear-CUDA GPU binary directly on RTX 5090 (0 Zig, 0 libc, 0 ld, 0 LLVM!)
/tmp/sapphire_s3 examples/s3_gpu_fp8.sph /tmp/s3_gpu_fp8 && chmod +x /tmp/s3_gpu_fp8
ptxas -arch=sm_120a -O3 /tmp/linear_fp8.ptx -o /tmp/linear_fp8.cubin
/tmp/s3_gpu_fp8 /tmp/linear_fp8.cubin
```
