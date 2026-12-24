# Sapphire — Provably Irreducible Mathematical Constitution & Lean Engineering Invariants

Apply these **non-negotiable** constraints whenever analyzing, modifying, benchmarking, or committing to `sapphire`. Any violation MUST block promotion to `main`.

## 1. Proven 7-Axiom Lower Bound (`Sapphire_min`)

Sapphire is strictly bounded by the fibered categorical kernel $p : (\mathcal{D} \hookrightarrow \mathcal{C} \rightleftarrows \mathcal{L}) \to \mathcal{B}$ composed of **only** these 7 proven-independent axioms:

1. **Ax1 — Linear Resource Core ($\mathcal{L}$):** Symmetric Monoidal Closed Category with Finite Coproducts $(\mathcal{L}, \otimes, I, \sigma, \multimap, \oplus, 0)$ enforcing Theorem 1 (No-Cloning & Leak-Freedom) with zero GC.
2. **Ax2 — Scoped Read-Sharing (`share`):** Rank-2 region read-bracket $\mathrm{share}_R : R \otimes (\forall \rho.\; !(\mathrm{Ref}_\rho R) \multimap A) \multimap R \otimes A$ ($\rho \notin \mathrm{FV}(A)$) enabling zero-copy concurrent reads (`s0 || s1`) and sound recovery of unique linear ownership.
3. **Ax3 — Pure Core & Benton Adjunction ($\mathcal{C},\; F \dashv U$):** Cartesian Closed $\mathcal{C}$ with $F \dashv U : \mathcal{C} \rightleftarrows \mathcal{L}$ ($! = F \circ U$; open linear handles cannot be promoted into $!$).
4. **Ax4 — Unbounded Iteration ($\mathrm{Tr}_{\oplus}$):** Uniform Coproduct Trace (Elgot Iteration) preserving linear state in $O(1)$ stack space.
5. **Ax5 — Smooth Subcategory ($\mathcal{D} \hookrightarrow \mathcal{C}$):** Additively enriched Reverse Derivative Category $(\mathcal{D}, \times, 1, +, 0, \mathbf{R})$ (strictly excluding $\oplus, \mathrm{Tr}_{\oplus}, \mathcal{L}$) with:
   - 6 scalar smooth generators $\{\mathrm{const}_c, +, *, \mathrm{rcp}, \mathrm{exp}_2, \mathrm{log}_2\}$ (+ isolated Clarke-subdifferential `max` strictly for IEEE-754 stability/`ReLU`),
   - 3 Kan-extension tensor combinators $(\mathrm{map},\; \Sigma_\sigma \dashv \sigma^*)$,
   - 1 finite causal unfolding $\mathrm{Scan}_T$ ($T \in \mathbb{N}$).
6. **Ax6 — Phase-Separated Static Fibration ($\mathcal{B}$):** Compile-time base $\mathcal{B} = (\mathrm{Type}, \mathrm{Tier}, \mathrm{Nat}, \mathrm{Prec})$ eliminated completely via monomorphization $\theta^*$ (`0` runtime boxing) + quantization optic $\mathrm{cast}_{p \to q}$ (`F64`/`F32`/`BF16`/`E4M3`/`MXFP8`).
7. **Ax7 — Heterogeneous Staging & Open World (`stage_d`, `extern`):** Device-indexed linear memory $\mathrm{Mem}_d\langle T\rangle$, functorial staging $\mathrm{stage}_d : \mathcal{D}(A, B) \to \mathcal{L}(\mathrm{Ctx}_d \otimes \mathrm{Mem}_d\langle A\rangle, \mathrm{Ctx}_d \otimes \mathrm{Mem}_d\langle B\rangle)$, and free linear `extern` generators.

## 2. Exact Collapse Guardrails (Zero Redundant Primitives)

Never add a core IR op, type constructor, or runtime mechanism that collapses to Axioms 1–7:
- **Derived (`0` new axioms):** `&mut T` (syntactic lens $(T \otimes A) \multimap (T \otimes B)$), `struct`/`enum`/`Result`, forward AD $\mathbf{T}$ (Euclidean dagger of $\mathbf{R}$), `checkpoint(f)` (Lens combinator), `matmul`/`SYRK`/`conv`/`transpose`/`broadcast`/`reshape`/`index`/`scatter_add`/`reduce(.add)` (all $\Sigma_\sigma \dashv \sigma^*$), `tri_solve` (`Scan_C`), `neg`/`sub`/`div`/`rsqrt`/`sqrt`/`pow`/`exp`/`log` (6 scalar generators), kernel fusion (equational laws), multi-stream/multi-thread parallelism (monoidal interchange + `share`), OS/GPU tokens (`extern` stdlib).
- **Strictly Forbidden:** Garbage collection, reference counting, OOP/classes/inheritance/vtables, exceptions, preprocessor macros, runtime dependent types, runtime typeclass/monad boxing, runtime ablation flags (`if (mode == ...)`).

## 3. Frozen Stage 0 & Hard Complexity Ratchet

- **Frozen Stage 0 Compiler (`src/` excluding `root.zig` & `cuda_run.zig`):** Zero new compiler features or PTX/DAG duplication in Zig. Frozen Stage 0 compiler files (`types.zig`, `graph.zig`, `eval.zig`, `diff.zig`, `rewrite.zig`, `parser.zig`, `ptx.zig`, `gpu_dag.zig`, `x86.zig`, `elf.zig`, `main.zig`) may ONLY remain unchanged or **shrink** (`net LoC <= 0`) toward eventual retirement. All new language & compiler capability goes strictly into pure Sapphire (`stage1/`).
- **Hard Ceilings (`.githooks/ceilings.env` & `comptime` asserts):** Never exceed the tracked IR/Type cardinality ceilings (`src/types.zig`, `src/graph.zig`) or LoC budgets (`stage1/*.sph`, Stage 0 compiler). Ratchet ceilings strictly **downward** on every Collapse/Unification/Retirement commit.
- **Zero Bloat & Portability:** Never commit `.py` files, `IMPROVEMENT_LOG.md`, `HYPOTHESES.md`, `*.tsv`/`*.csv` logs, or hardcoded machine-local user/mount paths in tracked files.

## 4. Mandatory Git Blocking & Lean Hypothesis Protocol

- **Hooks Always Active:** `.githooks/` (`pre-commit`, `commit-msg`, `pre-push`) MUST remain active via `git config core.hooksPath .githooks`. Never bypass hooks (`--no-verify` is strictly forbidden).
- **Ephemeral Worktree A/B Discipline:** Never experiment directly on `main`. Run every hypothesis `S<N>` in an isolated `/tmp/sapphire-s<N>` worktree on branch `exp/s<N>-<slug>`.
  - **Falsified / regressed ideas** (failed proof, register spill, slower silicon, broken `S2 == S3`, exceeded complexity floor): archive via annotated `reject/s<N>-<slug>` Git tag and delete worktree/branch (`0` lines added to `main`).
  - **Survivors:** promote via a single atomic `--ff-only` commit with required `Axiom:`, `Hypothesis:`, `Baseline:`, `Treatment:`, and `Delta-LoC:` trailers.
- **Silicon & Fixed-Point Verification Before Push:** Run `./.githooks/verify-stamp` on `HEAD` before pushing `main` — proving `zig fmt --check`, `zig build test -Dcuda=false` (zero `libc`, zero leaks), `zig build test` (CUDA Debug leak-checked), `ReleaseFast zig build verify` (live RTX 5090 `0` spills, `sha256(S2) == sha256(S3)` fixed point). Never push to `origin/main` without explicit user approval.
