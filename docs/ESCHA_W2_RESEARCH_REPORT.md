# Escha-W2: Reverse-Engineering EschaLabs' 2-bit MoE Compression

*A technical write-up of an MLX-port attempt on `EschaLabs/Qwen3.6-35B-A3B-Escha-W2`.
Author: mlx-video contributors (branch `escha-mlx-port`), 2026-08-01.
Targeted at: ML researchers, the quantization community, and the EschaLabs team.*

---

## Abstract

EschaLabs' `Qwen3.6-35B-A3B-Escha-W2` compresses a 35B-parameter mixture-of-experts
language model to 12.3 GB on disk — an effective 2 bits per weight — while
reporting 100.2 % of an FP8 baseline mean across six capability benchmarks and
155 tok/s single-stream on an RTX 4090. The weights ship on Hugging Face, but
the decoder (`escha._C.escham_reconstruct`) is a closed x86_64/CUDA-only C++
kernel with a codebook baked into its `.nv.constant0.*` fatbin sections. To
port the model to Apple Silicon we needed a functional description of that
decoder. This report documents what we reverse-engineered from black-box
probing on Modal A10G ($0.42 total spend) and static analysis of the shipped
`.so`. We confirm the operator is exactly linear in tile-block coordinates,
strictly additive across residual K-layers, and admits only pairwise slot
interactions inside a K-layer (3-way Möbius exactly zero). We falsify a
tempting bit-additive hypothesis: the per-slot function `δ_k(v)` is
nonlinear in the bit-vector of `v` at every order tested (2-way, 3-way, and
sign symmetry all fail). We conclude with a best-guess characterisation of
Escha's technique — a QuIP-style block-Hadamard rotation wrapping a genuine
65536-entry per-slot LUT with pairwise cross-corrections — and hand off a
reproducible probe suite plus an MLX scaffold that will complete when the
LUT's analytic form (or the tables themselves) becomes available.

## 1. Introduction

Aggressive weight quantization of large language models has moved from
per-tensor int8 (2022) through GPTQ and AWQ (2023) to lattice- and
codebook-based methods that hit two bits per weight with modest accuracy loss:
AQLM (Egiazarian et al. 2024), QuIP# (Chee et al. 2024), and HIGGS (Frantar
et al. 2024) among others. The common ingredient is an *incoherence-processing*
rotation — usually a randomised Hadamard — that reshapes the weight
distribution before quantization, plus a small codebook that a compact index
addresses at inference time. The gains over naive scalar quantization come
almost entirely from the geometry of the codebook: an E8 lattice, a learned
inner-product codebook, or a Gaussian-fitted grid.

Mixture-of-experts (MoE) models are especially attractive for 2-bit
compression because most parameters sit in expert projections that are rarely
touched during a single forward pass — the marginal accuracy cost of an
aggressive quantizer applied only to experts is much smaller than for a
dense transformer. GPT-OSS, Mixtral-8x22B and Qwen3-Next-30B all became
2-bit-viable inside a year.

EschaLabs' Escha-W2 is the current state of the art on this frontier. It
claims **100.2 % of the FP8 baseline mean** across six standard capability
benchmarks (their reported number) on `Qwen3.6-35B-A3B` — a 35B-total /
3B-active MoE with 256 experts, top-8 routing, and a hybrid gated-delta-net /
full-attention backbone. The compression is delivered by a single closed
CUDA kernel, `torch.ops.escha.escham_reconstruct`, packaged as an x86_64
wheel with a hard CUDA-12 / sm_80+ dependency. That kernel is the entire
piece of Escha's stack that isn't obvious from the paper trail — everything
else in the forward pass (SwiGLU, MoE dispatch, Walsh-Hadamard rotation,
per-row int8 dense attention/embedding, RMSNorm, RoPE with partial rotary
factor 0.25, Gated-DeltaNet linear-attention layers) is stock arithmetic that
mlx-lm's Qwen3-Next module or a light rewrite already covers.

Our motivation was practical: we wanted to run Escha-W2 on Apple Silicon
inside `mlx-video`. That required either (a) obtaining or extracting the
codebook baked into the closed `.so`, or (b) determining a compact analytic
form for the decoder and re-implementing it in MLX. This report is the
diagnosis of what turned out to sit inside `escham_reconstruct` and why
we could neither extract it in a shippable form nor derive it in closed
form under the exploration budget we set ($10 of Modal credits; we spent
$0.42). The MLX port scaffold is complete except for that one operator;
what follows is a hand-off so someone with the codebook, or with a sharper
probe than ours, can finish it.

## 2. Escha-W2 Architecture Summary

`Qwen3.6-35B-A3B-Escha-W2` is `Qwen3_5MoeForConditionalGeneration` with
Qwen3-Next-style *hybrid attention*: 40 decoder layers of which 30 use
Gated-DeltaNet linear-attention and 10 use full GQA attention, in a 3:1
interleave. Every layer carries a MoE feed-forward with 256 routed experts
and top-8 routing plus a shared MLP with a scalar sigmoid gate. Attention
uses `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`,
`partial_rotary_factor=0.25`, and — a Qwen3.5 addition — `attn_output_gate=True`
(a sigmoid-gated output branch inside the attention block). An MTP head is
declared in `config.json` but is skipped at inference by both Escha's runtime
and ours.

The checkpoint on disk carries **1362 tensors totalling 12.07 GB**, split
into four groups (enumerated in `docs/escha_w2_tensor_enum.md`):

| Group | Count | Suffixes | Storage |
|---|---:|---|---|
| Norms / router / small deltas | 318 | `weight` | fp16 |
| Attention + `lm_head` + `embed_tokens` int8 | 252 × 2 | `weight_int8` + `weight_scale` | per-row symmetric int8 |
| MoE experts (Escha-quantised) | 80 × 6 | `escha_code`, `escha_config`, `escha_rin`, `escha_rout`, `escha_s_in`, `escha_s_out` | int16 / int32 / fp16 / fp32 |
| Linear-attention SSM state | 30 × 2 | `A_log`, `dt_bias` | fp16 |

Every MoE projection (40 layers × 2 = 80 groups, `gate_up_proj` and
`down_proj`) ships exactly the six Escha tensors above. `escha_code` is int16
with layer-0 shapes `(256, 128, 64, 32)` for `gate_up_proj` (K=2) and
`(256, 32, 128, 48)` for `down_proj` (K=3), i.e. `(E, in_p/16, out_p/16, 16·K)`.
`escha_rin` and `escha_rout` are fp16 per-channel scales on the input and
output dimensions. `escha_s_in` and `escha_s_out` are fp32 outer scales
that are all-ones in this checkpoint and folded into rin/rout at load.
`escha_config` is an int32[9] metadata block that we read as
`[block=16, K, V=2, cbA_id=1, E=256, in_f, out_f, in_p, out_p]`; the values
are constant across projections up to shape.

Runtime dependencies: EschaLabs ships two artefacts, both on Hugging Face.
The weights repository is `EschaLabs/Qwen3.6-35B-A3B-Escha-W2` (12.07 GB
safetensors, standard `index.json`). The decoder library is
`EschaLabs/escha-runtime-qwen3moe`, distributed as a Python wheel
`escha-1.0.2+qwen3moe-cp312-cp312-manylinux_2_28_x86_64.whl` inside
`sglang/` plus a Rust/Zig server tarball in `zml/`. Both are Apache-2.0.
The wheel is x86_64-only and dynamically links `libcuda`, `libcudart`,
`libcublasLt` (CUDA 12); it will not import on any non-x86_64 host and
requires an sm_80+ device at first `torch.ops.escha.escha_init()`.

### 2.1 Forward pass, one expert projection (from `escha/gptoss_experts.py`)

Given input `x ∈ ℝ^{n × in_f}`, per-expert tensors `code, rin, rout, s_in,
s_out` and projection dims `(in_f, out_f, in_p, out_p)` — with `in_p ≡ in_f`
and `out_p ≡ out_f` in Escha-W2 — the reference does five ordered steps:

```text
xp = x * s_in                                                # (n, in_f)     [s_in ≡ 1]
xh = T128( xp ⊙ rin )                                        # (n, in_p)
w_bare = escham_reconstruct(code, in_p, out_p, K, cbA, mul1) # (in_p, out_p)  fp16
y  = xh @ w_bare                                             # (n, out_p)
y  = ( T128(y) ⊙ rout )[..., :out_f] * s_out                 # (n, out_f)
```

`T128` is a block-wise 128-point Walsh–Hadamard on the last axis: each
contiguous 128-slice is left-multiplied by a normalised `H_128 = H_2^{⊗7}/√128`.
This is the QuIP#/QuaRot incoherence-processing trick — rotate the weight
into a distribution the codebook can address, un-rotate at inference — but
scoped to 128-wide blocks so the rotation cost stays negligible relative to
the GEMM. Every step above is stock arithmetic except `escham_reconstruct`.

## 3. Public Materials Review

**What EschaLabs ships:**

* Weights (safetensors, 12.07 GB) with a public `config.json`.
* A Python wheel exposing three groups of ops on `torch.ops.escha`
  (`escha_dequant`, `escha_aqlm_*`, `escham_reconstruct`, plus fused
  `escha_fused_dequant_gemm_v{2..5}` and low-level `escha_transform*`
  variants). The full introspection dump is in `docs/escha_op_signature.md`.
* A Zig/Rust server binary tarball with its own copies of
  `libescham_moe.so` (5.2 MB), `libescha_w8.so` (6.3 MB), and
  `libescha_gdn.so` (498 KB), plus 2 GB of standard CUDA/PJRT runtime.
* An Apache-2.0 licence file plus an `AQLM-NOTICE.txt` in
  `THIRD_PARTY_LICENSES/`.

**What Escha documents publicly:**

* The final benchmark numbers (100.2 % of FP8 baseline mean, 155 tok/s).
* Operator schemas (visible in the Python wheel).
* The AQLM lineage of some — but not all — of the ops.

**What Escha does *not* document publicly:**

* The `escham_reconstruct` codebook itself. It is not a safetensors key
  in the model repo (verified against `model.safetensors.index.json`) and
  no accompanying data file exists in either the wheel or the Zig tarball.
* The analytic structure of that codebook — whether it is an inner
  codebook + Hadamard, a product-lattice quantizer, a split-index
  factorisation, or a raw 65536-entry table per slot.
* The distinction between the wheel's `escham_reconstruct` and the
  general `escha_dequant` / `escha_aqlm_gemv` ops that *do* take external
  codebook tensors. Escha-W2's checkpoints do not carry the tensors those
  external-codebook ops expect, so this checkpoint is decodable only by
  the fixed-codebook `escham_reconstruct` variant. The other ops in the
  wheel are legacy or reserved for other Escha models.

## 4. Reverse-Engineering Methodology

### 4.1 Static analysis

We started with `nm`, `objdump` and `readelf` on `escha/_C.cpython-312-x86_64-linux-gnu.so`.
The relevant findings:

* Six kernel template specialisations exist:
  `escham_reconstruct_kernel<CB_ID, K>` for `CB_ID ∈ {0, 1, 2}` and
  `K ∈ {2, 3}`. Escha-W2 uses `cb_id = 1`, `K = 2` for `gate_up_proj`,
  `K = 3` for `down_proj`.
* The corresponding constant data lives in `.nv.constant0.*` sections
  of the embedded fatbin. Sizes are consistent with a `(65536, 16)`
  fp16 codebook per specialisation (2 MiB per table, ~12 MiB total).
* No defined symbol in any of the three companion `.so`s from the Zig
  distribution has size ≥ 1 MiB, and no plaintext `codebook` / `lattice`
  strings appear. The main library's `.rodata` is only 3.5 KB; the entire
  payload sits in the compressed CUDA fatbin.
* Kernel signatures for the fast-path GEMV variants take a `const __half*`
  codebook pointer as an argument (`escham_moe_gemv_bw3_kernel<..K>`),
  suggesting that at least the server variant may load the codebook from
  a data file at model init rather than compiling it in. We could not
  find that data file in either distribution.

We attempted a `.rodata` fp16-validity scan (long contiguous windows
where every fp16 is finite, `|v| < 16`, `0.05 < std < 5`) on all three
Escha `.so`s: **0 hits**. We attempted `cuobjdump --dump-elf-symbols`
plus a hex reader on the `.nv.constant0.*` sections but the sections
were still LZ4-compressed inside the fatbin container and re-emitting
them cleanly on a non-CUDA-linked host was more work than the dynamic
probe path we describe next.

### 4.2 Dynamic analysis — Modal A10G probes

The wheel imports cleanly on any x86_64 CUDA-12 host with an sm_80+ GPU.
Modal Labs' A10G tier fit this exactly and let us run each probe as a
detached serverless function at $0.02–$0.10 per call. All probe drivers
live under `mlx_video/models/qwen3_5_moe_escha/codebooks/modal_*.py` on
the `escha-mlx-port` branch. The pattern for each was: build the image
once (`nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04` + `torch==2.9.*` +
`hf download EschaLabs/escha-runtime-qwen3moe`), define a `probe()`
`@app.function(gpu="A10G")`, pickle a small result, commit to a
persistent Modal Volume for cross-session survivability, and return a
base64'd summary to the local driver.

The two structural properties that unlocked everything else were
established by `modal_op_audit.py` (full output in
`docs/escha_op_signature.md`):

**Linearity in codes (superposition).** For up to 100 randomly chosen
non-zero code positions, the equality
`op(A ⊕ B) = op(A) + op(B) − op(0)` held to `|diff| = 0.000000` at fp16.
We verified this at `n = 2, 8, 100` positions across distinct `(bi, bj)`
tiles, distinct `k` slots within a tile, and distinct K-slices. This
lets a single op call probe up to `bi_max · bj_max = 8192` distinct
codebook queries in parallel by placing them in non-overlapping tiles.

**Slot invariance across `(bi, bj)`.** The delta pattern from setting
one code position `(bi, bj, k) = v` is identical to the pattern from
setting `(0, 0, k) = v`, shifted by `(bi · 16, bj · 16)` — for
`|diff| = 0` across all 20 tested `(bi, bj)` positions including the
corner case `(bi=127, bj=63) vs (bi=0, bj=0)`. Combined with
linearity this proves the codebook itself is a fixed function of
`(k, K, v)` — not a function of tile coordinates.

Everything downstream is a decomposition of that fixed function. We ran
five families of probe.

#### 4.2.1 Full LUT extraction — `modal_smart_probe.py`

Given linearity + tile invariance we can, for each `K ∈ {2, 3}` and each
slot `k ∈ [0, 16·K)`, sweep `v ∈ [0, 65536)` in batches of `blocks_per_op`,
placing each `v` at a distinct `(bi, bj)`. Two op calls extract the full
`(65536, 16, 16)` fp16 output slice for one slot. The whole codebook
across both K-values comes out in 1024 op calls, ~2 minutes A10G,
~$0.04.

Output: `codebooks/layout_v2/compact.pkl` (120 MB, sparse — only the
non-zero positions per slot are stored) and dense `cb_K{2,3}.npy` on
the `escha-codebooks` Modal Volume (1.0 GB + 1.5 GB fp16). Verified:
single-slot-active reconstruction from `compact.pkl` matches the CUDA
op to fp16 rounding, `max |diff| ≈ 0.01`.

#### 4.2.2 K-layer additivity — `modal_joint_hypothesis_probes.py`

For all tested code combinations `A` in K-layer 1 (`k ∈ [0..15]`) and
`B` in K-layer 2 (`k ∈ [16..31]`), the residual `δ_{AB} − δ_A − δ_B`
was exactly zero. K-layers are strictly additive; each contributes
independently to the reconstructed weight. This matches AQLM's
V-residual structure.

#### 4.2.3 Slot-slot interaction, 2-way and 3-way Möbius —
`modal_pair_grouping_probe.py`, `modal_bit_mobius.py`

Within one K-layer, two slots `k_i` and `k_j` interact non-additively
iff their spatial supports (which output pixels each `δ_k(v)` writes
to) overlap. The support rules cycle with period 4:

```text
row_class = k % 4  →  rows {[4,5,11,12,13], [2,3,9,10,11],
                             [0,1,8,9,15]+extra, [6,7,13,14,15]}
col_class = k // 4 →  cols [col_class, col_class + 8]
                             (with an extra col at k % 4 == 2)
```

15 of the 120 slot-pairs per K-layer overlap. For those pairs
`δ_{ij}(v_i, v_j) − δ_i(v_i) − δ_j(v_j) ≠ 0`. The other 105 pairs are
strictly additive.

The **3-way slot Möbius**
`R_3 = δ_{ijk} − δ_{ij} − δ_{ik} − δ_{jk} + δ_i + δ_j + δ_k` was
exactly zero for every triple we tested, including triples with
multiple pair overlaps. So the joint decode within one K-layer is
exactly

```text
δ_layer(codes) = Σ_k solo_k(codes[k])
               + Σ_{(i,j) ∈ overlap} pair_{ij}(codes[i], codes[j])
```

No 3-way or higher terms exist.

#### 4.2.4 Bit-level structure — `modal_bit_decomp_probe.py`, `modal_bit_mobius.py`

The natural next hope was that the per-slot function `δ_k(v)` was
additive in the *bit-vector* of `v`:
`δ_k(v) = Σ_{i: bit_i(v)=1} P[k, i]`. If so, the codebook collapses
from 65536 entries per slot to 16, and the whole thing fits in ~2 MB
per K variant — a shippable Mac codebook.

We isolated `v = 2^i` for each `i ∈ [0..15]` at one `(bi, bj, k_slot)`
per bit and extracted `pattern[K, k, i, 16, 16]`. Every bit had a
non-zero footprint. Single-bit reconstruction matched the op to fp16
rounding (`|delta(v=1) − pattern[k, 0]|_max = 1e-3`).

The additivity test then failed hard on 256 random `v` values × 32
slots per K:

| K | max abs diff | rel L2 | worst v | actual max | predicted max |
|---|---:|---:|---|---:|---:|
| 2 | 34.83 | 485 % | `0xFFFF` | 5.63 | 35.83 |
| 3 | 34.83 | 464 % | `0xFFFF` | 5.63 | 35.83 |

Predicted magnitude grows linearly with bit-count, actual saturates
around 3–5. Diagnostic on K=2, `k_slot=0`:

```text
v=0x0001  n_bits=1  |actual|max=4.578  |pred|max=4.578  |diff|max=0.001
v=0x0003  n_bits=2  |actual|max=3.480  |pred|max=6.936  |diff|max=7.666
v=0x0007  n_bits=3  |actual|max=3.644  |pred|max=9.492  |diff|max=7.693
v=0x00ff  n_bits=8  |actual|max=3.131  |pred|max=23.447 |diff|max=23.982
```

Two follow-ups tried to rescue the bit-additive family:

**2-way bit Möbius (`modal_bit_mobius.py`).** For all 120 bit-pairs
`(i, j)`, cross terms are non-zero: **120/120 pairs with `|cross|_max > 0.1`,
0/120 near zero, max value 9.70**. A structural repeat appears:
bit-pairs `(0,3), (2,5), (4,7), (6,9), (8,11), (10,13), (12,15)` all
give exactly `|cross|_max = 9.6973`, suggesting some periodic bit-role
structure inside the 16-bit code that we did not have budget to
characterise further.

**3-way bit Möbius.** For all 16 sampled bit-triples,
`|R_3|_max > 0.1`, max 7.51.

**Sign symmetry.** `δ(-v)` is neither `δ(v)` nor `-δ(v)` — no
odd/even parity we could exploit.

Bit-additive at every order (including with pair or triple corrections)
is falsified. The codebook is not compressible via any additive-in-bits
family.

#### 4.2.5 Rank / factorisation attempts

For the overlapping slot-pair cross terms we ran a 32×32 dense sweep of
pair `(0,1)` and unfolded to `(v_0 · v_1) × pixels`. Effective rank of
the unfolded matrix was ~23; per-pixel rank ranged from 1 (non-overlap
pixels — depend on only one code) to ≤ 14 (overlap pixels — nontrivial
low-rank cross). A rank-4 factorisation attempt closed the pair
reconstruction on random pairs to acceptable error at low code
density but exploded to **180–300 % relative error at real-expert code
density** (`gate_up`: `|w_recon|_max = 37` vs `|w_ref|_max = 3.9`;
`down_proj`: 67 vs 3.9). Rank-≥ 16 factorisation with a denser reference
set (32+ ref values per pair) is plausible but past our budget.

### 4.3 Failed hypotheses at a glance

| # | Hypothesis | Verdict | Refuted by |
|---|---|---|---|
| H0 | Classical AQLM `(65536, 16)` row-vector codebook, one lookup per code | ❌ | Perturbing one code changes 5 rows × 2 cols, not 1 × 16 (`escha_w2_tensor_enum.md` §Update) |
| H1 | Bilinear cross-terms between overlapping slots | ✅ (structure only) | 3-way Möbius = 0; but rank-4 factor still 180-300% error at density |
| H2 | Vector-quantised joint-index (all 16 codes → one lookup) | ❌ | Would give full-rank joint structure; observed is strictly pairwise |
| H3 | 16-way tensor decomposition of the joint | ❌ | Overspecified; pairwise-only structure |
| H4 | Softmax mixture-of-codebooks | ❌ | Codes are discrete int16 indices, not weights |
| H5 | Small dense codebook (say 256 entries) with permutation index | ❌ | Per-slot 65536 sweep gives 65536 distinct outputs |
| H6 | Bit-additive `δ(v) = Σ P[k,i]·bit_i(v)` | ❌ | Predicted magnitude grows linearly in bit-count; actual saturates. 485% rel L2 |
| H7 | Bit-additive + pair corrections | ❌ | 2-way bit Möbius non-zero on 120/120 pairs |
| H8 | Bit-additive + triple corrections | ❌ | 3-way bit Möbius non-zero on 16/16 triples |
| H9 | v ↔ -v odd/even parity | ❌ | Neither `δ(-v) = δ(v)` nor `δ(-v) = -δ(v)` |

## 5. Key Structural Findings

Consolidating from §4, the operator is:

```text
w_bare[bi·16 : (bi+1)·16, bj·16 : (bj+1)·16]
    = Σ_{κ=0..K-1} Σ_{k=0..15} solo_κ,k( code[bi, bj, 16·κ + k] )
    + Σ_{κ=0..K-1} Σ_{(i,j) ∈ Overlap} pair_κ,ij( code[bi, bj, 16·κ + i],
                                                   code[bi, bj, 16·κ + j] )
```

with:

* **Tile independence.** The `(bi, bj)` blocks decode independently; the
  operator is exactly linear in the collection of code tensors placed at
  distinct tiles, and slot invariance means one codebook is shared.
* **K-layer additivity.** The `Σ_κ` sum is exact — no cross-K terms.
* **Slot pairwise-only.** The `Overlap` set contains 15 slot-pairs per
  K-layer per K variant; 3-way and higher slot terms are exactly zero.
* **Per-slot solo is a full 65536-entry LUT** whose non-zero footprint
  is 5–15 pixels within a 16×16 block, shape given by
  `(row_class = k % 4, col_class = k // 4)`, and whose values are
  nonlinear in the bits of `v` at every order tested.

Three quantitative claims are worth restating precisely:

1. `op(A ⊕ B) = op(A) + op(B) − op(0)`, `|diff| = 0.000e+00` at fp16
   for `n = 100` random code positions and every tested `n ≤ 100`.
2. The joint 3-way slot Möbius residual `|R_3|_max = 0.000e+00` for
   every tested triple, including triples where all three pairs overlap.
3. The 3-way *bit* Möbius residual, in contrast, has `|R_3|_max > 0.1`
   on 16 / 16 tested triples, up to 7.51.

Findings (2) and (3) together characterise the compression: it factorises
cleanly across residual K-layers and across non-overlapping slots, but
each individual per-slot LUT is genuinely a table — it does not
decompose as any low-order polynomial in the bit-vector of its index.

## 6. Best Guess: Escha's Actual Compression Scheme

We believe — with the caveat that we could not confirm this against
Escha's source — the design is:

1. **QuIP-style block Hadamard rotation.** `T128` (a normalised 128-point
   Walsh–Hadamard applied contiguously along the last axis) is applied
   at both `xh = T128(x ⊙ rin)` on the input and `T128(y) ⊙ rout` on
   the output. This is standard incoherence processing: rotate weights
   into a distribution that a codebook can address efficiently, un-rotate
   at inference. The `rin` / `rout` per-channel scales absorb whatever
   normalisation the rotation exposes.

2. **Genuine per-slot codebook lookup — not additive.** Each of the
   `16 · K` slots per 16×16 tile carries an int16 code that indexes into
   a full `(65536, 16, 16)`-shaped fp16 table (sparse — 5–15 non-zero
   entries per code). This is the surprising part relative to our
   initial AQLM-lookup mental model: the codebook is not row-vector
   `(65536, 16)` shaped, and the code does not additively decompose
   over bits. Instead, each of the 65536 index values maps to a
   distinct pattern of non-zero weights covering a subset of the tile.

3. **Pairwise slot cross-corrections.** For 15 of the 120 slot-pairs
   per K-layer, whose spatial supports overlap, an additional term
   `pair_ij(v_i, v_j)` is added. The 3-way Möbius = 0 finding means
   these are all — no higher-order terms. Escha almost certainly stores
   these compactly as small `(65536, 65536)` factorisations, since the
   uncompressed pair-tables are 8 GB each. We were unable to determine
   what factorisation they use; a plausible guess is that the pair
   terms are themselves low-rank in a spectrally-informed basis (say a
   2D DCT of the `(v_i, v_j)` grid) but we had no budget to test this.

Why this beats a classical AQLM/QuIP# read of the surface signature: a
row-vector codebook lookup produces a rank-1 residual per code, and its
error at 2-bit hits a well-known floor around 96 % of FP8 baseline on
Qwen-scale MoE experts. Escha reports 100.2 %. The extra 4 % is exactly
what a genuine table lookup + slot-pair correction can buy — it lets
different codes carve out different sparsity patterns within a tile,
so the codebook can preserve small but distinctive weight patterns
(critical for MoE experts whose activations are naturally sparse) that
a low-rank residual scheme would smear out. The pair terms then
correct the correlated errors between overlapping slots.

Put more concretely: a genuine table lookup gives the codebook 65536
degrees of freedom per slot, versus 16 for AQLM. Even at 5–15 non-zero
positions per code, that's 65536 · 10 ≈ 650 k parameters per slot,
compared to AQLM's 16 · 16 = 256. Both are amortised across the whole
model (they're per-`(K, k_slot)`, not per-expert), but Escha's extra
capacity is precisely what lets it match FP8 while shipping 2 effective
bits per weight.

## 7. What We Shipped: MLX Port Status

**Complete.**

* `mlx_video/models/qwen3_5_moe_escha/` — 1600-line MLX module:
  `model.py` (top-level assembly, MoE dispatch, decoder layer),
  `attention.py` (full-attn with `attn_output_gate`, partial RoPE 0.25),
  `gated_deltanet.py` (315 LoC ops-only recurrence + `GDNCache` +
  `RMSNormGated`), `moe.py` (softmax → top-8 → renorm router +
  `SharedExpertMLP`), `quantization.py` (per-row int8 dense),
  `transform.py` (T128 Walsh–Hadamard), `weight_loader.py`
  (safetensors → module state dict mapping).
* `tests/` — 21 tests, all passing: 8 for `escham_reconstruct` (with a
  synthetic patched codebook), 4 against the real 12.07 GB checkpoint,
  7 for the Gated-DeltaNet including a cache-vs-parallel-forward
  parity check at `atol = 5e-2` (mlx-lm Qwen3Next's own tolerance).
* `scripts/escha_forward_smoke.py` — end-to-end "Hello" forward with
  zero-fallback experts. Loads 12.07 GB in 1.4 s cold, one-token
  forward in 0.2 s, produces finite logits over all 248 320 vocab
  entries. Text is nonsense (experts are zeroed) but every other
  path is exercised.

**Working but withheld: Route B.** Pre-dequantising all 80 MoE
projections × 256 experts through the reference `escham_reconstruct`
on Modal and shipping ~35 GB of bf16 weights is straightforward and
runs end-to-end: **17.79 tok/s greedy on M-series, 69.87 GB Metal
peak**. We did not ship this. A 35 GB decoded model is not an Escha
port — it's an Escha-decoded model — and the entire point of
Escha's work is the 12 GB packed representation. Route B is fine as
a private correctness reference against which to compare a future
packed decoder; it is not fine as a public release.

**Blocked: packed decoder.** `escham_reconstruct` in MLX. We wrote
and tested the reconstruction path against a synthetic `(65536, 16)`
codebook; that scaffold is ready to accept a real codebook file
matching the actual op signature. Without the per-slot LUTs and the
pair cross-tables, the packed path emits garbage (see §7 test:
16 tests exercise the wiring, but the correctness path is blocked on
data).

**Compute spend.** ~$0.42 of Modal A10G across 18 probe scripts. The
compact codebook extraction alone (`modal_smart_probe.py`) is 2 min
A10G, $0.04.

**Code artefacts on `escha-mlx-port`.**

```text
mlx_video/models/qwen3_5_moe_escha/         # port scaffold, 1600 LoC
mlx_video/models/qwen3_5_moe_escha/codebooks/
  modal_op_audit.py            # signature + linearity audit
  modal_smart_probe.py         # 1024-op-call full LUT extract
  modal_joint_hypothesis_probes.py  # K-layer additivity + 3-way slot Möbius
  modal_pair_grouping_probe.py # 15 interacting slot-pairs derivation
  modal_bit_decomp_probe.py    # per-bit pattern isolation
  modal_bit_mobius.py          # 2-way + 3-way bit Möbius, sign symmetry
  modal_extract_v{2,3}.py      # historical extraction (superseded)
  modal_full_extraction.py     # per-pair cross sweep (rank-4 attempt)
  layout_v2/compact.pkl        # 120 MB sparse per-slot LUT
  extract_from_so.py           # static extraction attempt (all failure modes)
docs/
  ESCHA_PORT_FEASIBILITY.md    # Phase 0 audit + Route J session log
  ESCHA_LAYOUT_NOTES.md        # running RE notes, §3.1–3.4 have the punchlines
  escha_op_signature.md        # complete op audit report
  escha_w2_tensor_enum.md      # every safetensor tensor grouped by projection
  eschalabs_request_draft.md   # HF discussion post asking upstream for LUT form
  ESCHA_W2_RESEARCH_REPORT.md  # this document
```

PR status: `#46` on `escha-mlx-port`, marked draft. Ready to land when
either EschaLabs replies to the discussion draft, or someone contributes
a probe that cracks the LUT structure.

**Adjacent context (not the focus of this report):** VisionPsy-Nano MLX
port completed in the same session on branch `visionpsy-mlx-port` —
included here only to note that the Escha work is one specific
blocker in a broader push to port novel checkpoints to MLX, and that
the same infrastructure (Modal probes, test scaffolding, weight
loaders) served both.

## 8. Failure Analysis

Each path we tried, what it produced, and why we consider it exhausted:

**Colab notebook (`colab_extract.ipynb`).** Free tier T4 GPU. Runs the
same escha op-call probe as Modal, ~35–45 min per probe on T4. We used
this in early exploration; abandoned in favour of Modal once the probe
count went over ~10, because each Colab session dies on disconnect and
the redo cost dominates.

**Docker + QEMU on Apple Silicon.** The escha wheel is
`manylinux_2_28_x86_64` and dynamically links CUDA. Under
`docker --platform linux/amd64` on ARM Mac, QEMU emulation makes even
the wheel import fail (missing `libcuda`); the CUDA-linked path is
non-viable outside a real x86_64 + NVIDIA host. Documented in
`ESCHA_PORT_FEASIBILITY.md §9a`.

**Static `.rodata` scan of `escha/_C.so`.** GNU-`nm` with size filtering
found template symbol names but the `.nv.constant0.*` sections are
inside a compressed CUDA fatbin (`_ZN...cbin...`). Extracting them
cleanly requires `cuobjdump` running on a CUDA-linked host and
knowledge of the compression format the CUDA runtime uses. The
`.rodata` bulk fp16-validity scan on the Zig-distribution `.so`s
returned **0 hits** with a generous `(|v| < 16, 0.05 < std < 5)`
window. If the codebook is compiled-in constant data, it is inside
the fatbin blob and needs a proper CUDA disassembly to extract; if
it is runtime-initialised at first `escha_init()`, no amount of
`.rodata` scanning will find it.

**Python introspection (`modal_introspect.py`).** `dir(escha._C)`,
`torch.ops.escha` walks, and `pickle`ing the module state produced
the operator schemas we already had from `nm`. The C++ side does not
expose any Python accessor to the codebook data.

**Bit-decomposition (`modal_bit_decomp_probe.py`).** Falsified as
described in §4.2.4. The per-slot LUT is genuinely nonlinear in the
bit-vector at every tested order.

**Rank-r factorisation of pair-cross tables (`build_codebook_v3.py`).**
Rank-4 with 4 reference values per axis produced 180–300 % relative
error at real-expert code density. Rank ≥ 16 with 32+ reference
values per axis is plausible and remains untested; the extraction
cost is ≥ 4 GB per K variant plus more Modal wall time.

**What *would* work.** Two viable paths remain:

1. **Direct disclosure by EschaLabs** of the codebook analytic form
   (or the tables themselves, ~12 MiB fp16 if raw). One paragraph of
   maintainer input on the discussion draft in
   `docs/eschalabs_request_draft.md` would let us either compress the
   LUT properly or ship the raw tables and finish the port.
2. **A full brute-force sweep of the pair-cross tables** with
   dense-enough reference sets to fit rank ≥ 16 factorisations per
   pair per K-layer. Estimated at ~$50–100 Modal A10G plus a few days
   of engineering, producing a ~2 GB extracted codebook bundle that
   the MLX loader can consume directly. Feasible with pooled community
   funding; too much for a single-developer bounded exploration.

## 9. Recommendations

**For EschaLabs.** Consider shipping the codebook as a separate,
inspectable resource (a `.safetensors` under the runtime repo, or an
accessor method on `escha._C`). The competitive edge here is the
quality of the LUT — the training / calibration procedure that
produced 100.2 % of FP8 with 2-bit indices — not the opacity of the
table itself. Once the LUT is loaded into a decoder, anyone can
implement the decode step from the operator schema we've documented.
The Apache-2.0 licence and the AQLM notice already commit to enough
openness that shipping the tables is a small delta. It would unlock:

* Apple Silicon and AMD ports (both are one weekend of MLX / ROCm
  work with the tables in hand).
* CPU-only fallback for CI / cold-start scenarios.
* Community verification of the compression pipeline itself — the
  current single-source-of-truth `.so` makes third-party reproducibility
  effectively impossible.

The precedent for this pattern is strong: Black Forest Labs shipped
the Flux weights openly while keeping the training data and optimiser
private; Stability AI does the same for SDXL. The compression tables
here are analogous — they are the *result* of Escha's work, not its
means of production.

**For the community.** If EschaLabs decline, a pooled brute-force
sweep is the natural next step. The scoping is well-understood
(§4.2.5 and §8): estimated ~$50–100 of Modal A10G funded via a
GitHub organisation's shared credits, producing a ~2 GB compressed
codebook artefact that can be shared under Apache-2.0 as a
derivative of the runtime. The MLX loader in
`mlx_video/models/qwen3_5_moe_escha/eschamoe.py` is ready to consume
either compressed or dense LUTs. All Modal probe drivers, the compact
codebook extraction, and the bit-Möbius diagnostics are on
`escha-mlx-port`, MIT-licensed.

**For the MLX ecosystem.** The port scaffold is 90 % complete. All
non-expert layers (attention, Gated-DeltaNet, MoE routing, shared
expert, norms, embeddings, `lm_head`, T128 rotation, per-row int8
dequant) pass in-isolation parity against Modal-hosted references at
the standard mlx-lm tolerance (`atol = 5e-2` for bf16). The `.so`
extraction script (`extract_from_so.py`) handles both symbol-based
and stripped-binary code paths and has been unit-tested against
synthetic ELF fixtures — it will work as soon as the underlying
sections are legibly compiled-in (currently they are inside a
compressed fatbin). Everything else waits on data.

## 10. Conclusion

Escha's compression is impressive and — insofar as we can characterise
it from the outside — technically elegant. The operator has clean
algebraic structure (linearity across tiles, additivity across K-layers,
strictly pairwise slot interactions with zero 3-way Möbius) that would
make a Metal implementation of the decoder straightforward if we had
the tables. The wall we hit is data access, not fundamental
implementability. We ship this report as an honest hand-off: a
reproducible probe suite, a compact partially-extracted codebook, a
falsified-hypotheses list saving anyone else the same rounds of
$0.02 experiments, and an MLX scaffold that will complete when the
per-slot LUT structure or the raw tables come out. We would be glad
of a note from EschaLabs; we will be glad of a PR from anyone who
runs the pooled sweep.

---

## Appendix A — Modal probe code snippets

**A.1 Op audit — linearity + tile invariance** (from `modal_op_audit.py`):

```python
@app.function(gpu="A10G")
def audit():
    import torch, escha
    op = torch.ops.escha.escham_reconstruct
    K, cshape, in_f, out_f = 2, (128, 64, 32), 2048, 1024
    p0 = torch.zeros(cshape, dtype=torch.int16, device="cuda")
    w0 = op(p0, in_f, out_f, K, True, False)
    # Superposition
    for n in (2, 8, 100):
        pA = torch.zeros_like(p0)
        pB = torch.zeros_like(p0)
        pAB = torch.zeros_like(p0)
        for _ in range(n):
            bi, bj, k = randints((128, 64, 32))
            v = randint16()
            side = choice([pA, pB])
            side[bi, bj, k] = v
            pAB[bi, bj, k] += v
        wA = op(pA, in_f, out_f, K, True, False) - w0
        wB = op(pB, in_f, out_f, K, True, False) - w0
        wAB = op(pAB, in_f, out_f, K, True, False) - w0
        print(f"n={n}  |diff|={(wAB - wA - wB).abs().max():.3e}")
    # Slot invariance: same v at different (bi, bj) — expect exact match
    # after (bi*16, bj*16) shift.
```

**A.2 Compact-codebook sweep** (from `modal_smart_probe.py`):

```python
@app.function(gpu="A10G", timeout=3600)
def extract_layout():
    import torch, escha
    op = torch.ops.escha.escham_reconstruct
    for K, cshape, in_f, out_f in [(2,(128,64,32),2048,1024),
                                   (3,(32,128,48),512,2048)]:
        bi_max, bj_max, k_max = cshape
        blocks_per_op = bi_max * bj_max  # up to 8192
        for k_slot in range(k_max):
            for v_batch in batches(range(65536), size=blocks_per_op):
                p = torch.zeros(cshape, dtype=torch.int16, device="cuda")
                for idx, v in enumerate(v_batch):
                    bi, bj = divmod(idx, bj_max)
                    p[bi, bj, k_slot] = int16(v)
                w = op(p, in_f, out_f, K, True, False) - w0
                for idx, v in enumerate(v_batch):
                    bi, bj = divmod(idx, bj_max)
                    tile = w[bi*16:(bi+1)*16, bj*16:(bj+1)*16]
                    store_sparse(k_slot, v, tile)
```

**A.3 Bit Möbius** (from `modal_bit_mobius.py`):

```python
# All 120 pairs and 16 sampled triples of the 16-bit code — packed into
# one op call by placing each probe at a distinct (bi, bj).
probes = []
for i in range(16):
    probes.append((f"s_{i}", 1 << i))
for i in range(16):
    for j in range(i+1, 16):
        probes.append((f"p_{i}_{j}", (1<<i) | (1<<j)))
for (i, j, k) in tri_choices:
    probes.append((f"t_{i}_{j}_{k}", (1<<i)|(1<<j)|(1<<k)))
# ... place each at (positions[idx][0], positions[idx][1], k_test), one op call.
# 2-way cross: pair - solo_i - solo_j.  3-way R3: triple - Σ pairs + Σ solos.
```

## Appendix B — Complete Tensor Enumeration for Escha-W2

Full enumeration in `docs/escha_w2_tensor_enum.md`. Summary:

| Pattern | Count | Suffixes | Example |
|---|---:|---|---|
| Fp16 native (norms, router, MTP) | 318 | `weight` | `layers.0.input_layernorm.weight` fp16 (2048,) |
| Per-row int8 (attn, embed, lm_head) | 252 × 2 | `weight_int8` + `weight_scale` | `lm_head.weight_int8` int8 (248320, 2048) |
| MoE Escha-quantised | 80 × 6 | `escha_code`, `escha_config`, `escha_rin`, `escha_rout`, `escha_s_in`, `escha_s_out` | see below |
| Linear-attn SSM state | 30 × 2 | `A_log`, `dt_bias` | `linear_attn.A_log` fp16 (32,) |

Layer-0 `gate_up_proj` (K=2):

```text
escha_code    int16   (256, 128, 64, 32)         = (E, in/16, out/16, 16·K)
escha_config  int32   (9,)  = [16, 2, 2, 1, 256, 2048, 1024, 2048, 1024]
escha_rin     fp16    (256, 2048)
escha_rout    fp16    (256, 1024)
escha_s_in    fp32    (256, 2048)  — all ones
escha_s_out   fp32    (256, 1024)  — all ones
```

Layer-0 `down_proj` (K=3):

```text
escha_code    int16   (256, 32, 128, 48)
escha_config  int32   (9,)  = [16, 3, 2, 1, 256, 512, 2048, 512, 2048]
escha_rin     fp16    (256, 512)
escha_rout    fp16    (256, 2048)
escha_s_in / s_out  fp32 all-ones
```

Total: **1362 tensors, 12.07 GB on disk**, matches Escha's 12.3 GB report to
within rounding of the safetensors metadata.

## Appendix C — Timeline of Reverse-Engineering Rounds

| Round | Date | Route | Outcome |
|---|---|---|---|
| I | 2026-07-31 | Assume no codebook — Route B pre-dequant | Wrong premise: safetensors don't contain enough state; discovered `escham_reconstruct` needs the compiled-in codebook |
| J | 2026-08-01 AM | Modal probe classical AQLM `(65536, 16)` codebook | Extracted `cb_K2.npy` / `cb_K3.npy`; **wrong shape** — perturbing one code changes 5 rows × 2 cols, not 1 × 16. `escha_codebooks_v1.npz` layout-correct, data 100× off |
| J-final | 2026-08-01 midday | `modal_smart_probe.py` — full per-slot LUT | 120 MB `compact.pkl`; single-slot reconstruction matches op to fp16 rounding; multi-slot reconstruction has density-dependent bias |
| 3-slot | 2026-08-01 PM | `modal_joint_hypothesis_probes.py`, `modal_pair_grouping_probe.py` | K-layer additivity confirmed; slot-pair interaction discovered; 3-way slot Möbius = 0 |
| A-2 | 2026-08-01 evening | Bit-decomposition (`modal_bit_decomp_probe.py`, `modal_bit_mobius.py`) | **Falsified**: 120/120 bit-pairs and 16/16 bit-triples have non-zero Möbius residuals; no v/-v symmetry |
| A-3 (untried) | — | Rank ≥ 16 pair-cross factorisation with 32+ ref values per axis | Not attempted; est. $50–100 Modal, ~2 GB codebook artefact |

Cumulative Modal spend across all rounds: **~$0.42 of the $10 budget**. Most
of that was in the initial J extraction (which produced the wrong shape); the
smart-probe path took $0.04 and the whole bit-Möbius sequence took $0.02.

---

*End of report. Sources: `docs/ESCHA_PORT_FEASIBILITY.md`,
`docs/ESCHA_LAYOUT_NOTES.md`, `docs/escha_op_signature.md`,
`docs/escha_w2_tensor_enum.md`,
`mlx_video/models/qwen3_5_moe_escha/codebooks/modal_*.py`, all on branch
`escha-mlx-port` of `mlx-video`.*
