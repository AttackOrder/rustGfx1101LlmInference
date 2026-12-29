---
title: MTP Speculative Decoding & HIP Graphs
date: 2026-12-29
tags:
  - architecture
  - mtp
  - speculative-decoding
  - hip-graphs
  - performance
---

# MTP Speculative Decoding, GPU Top-32 & HIP Graphs

Ternary-Bonsai-2.5-27B ships with a native Multi-Token Prediction (MTP) head stored as `blk.64` (`Q4_0`, ~230 MB, **no Hadamard rotation**). `bonsai-gfx1101` enables **`--mtp 3` by default** (with `--mtp 0..4`, `--no-mtp`, and zero-weight `--lookup 1..4` as opt-in overrides), supporting both **100% bit-exact greedy** verification and **lossless Leviathan stochastic rejection sampling** (`--temp > 0`), pushing decode throughput from **66.8 tok/s** up to **115–192.7 tok/s**.

Back to [[Home]] | See also: [[Hybrid Attention & Gated DeltaNet]], [[Benchmarks & Profiling History]]

---

## 1. How `blk.64` Works

`blk.64` is a single dense full-attention Qwen3.5 block with its own **head-major SoA Q8_0 KV cache** (`mtp_k_cache`, `mtp_k_scale`, `mtp_v_cache`, `mtp_v_scale`) and `Q4_0` weights (`eh_proj`, split `q_proj` [`12288`] + `kv_proj` [`2048`], `attn_output`, `ffn_gate_up`, `ffn_down`).

At MTP step position `p + 1`, it fuses the **previous trunk post-`output_norm` hidden state** $h_p$ with the **next token embedding** $e_{p+1}$:

1. $e_{\text{norm}} = \text{RMSNorm}(e_{p+1}, \text{nextn.enorm})$
2. $h_{\text{norm}} = \text{RMSNorm}(h_p, \text{nextn.hnorm})$
3. $x_{\text{mtp}} = \text{eh\_proj} \cdot [e_{\text{norm}} \,\|\, h_{\text{norm}}]$ (`10240 -> 5120`, `Q4_0`)
4. Split KV projection (`kv_proj`, `2048`) + `full_attn_kvwrite_only` for all `m` lead tokens; then **on the final anchor row only**, `q_proj` (`12288`) + `full_attn_qnorm_imrope_only` + Split-K Q8_0 attention + SwiGLU FFN
5. $h_{\text{mtp}} = \text{RMSNorm}(x_{\text{mtp}}, \text{nextn.shared\_head\_norm})$
6. Draft logits via the **shared trunk LM head**: $\text{output.weight} \cdot H_{1024}(D_{5120} \cdot h_{\text{mtp}})$, followed by **in-graph `argmax_vocab_f32`** (greedy) or **in-graph `topk32_vocab_f32`** (`temp > 0`, `1 <= top_k <= 32`).

> [!important] Crucial RoPE Alignment (`p + 1`, Not `p`)
> Following PrismML's `common/speculative.cpp` (`common_speculative_impl_draft_mtp`), the input pair $(h_p, x_{p+1})$ is assigned **MTP RoPE position $p + 1$** (matching the position of token $x_{p+1}$, unlike EAGLE3 which uses $p$).

---

## 2. Speculative Modes & State Synchronization

```mermaid
sequenceDiagram
    participant MTP as blk.64 Drafter (Q4_0, HIP Graph)
    participant Trunk as 64-Layer Trunk (PQ2_0, Ping-Pong Graph)
    participant State as Q8_0 KV + Ping-Pong FP32 GDN

    Note over MTP,State: Prefill populates Trunk KV/GDN + MTP KV-only catch-up (kv_proj only, skips q_proj!)
    MTP->>MTP: Graphed Lead (m=1..5): deferred trunk h_nextn + anchor -> d0 (+ top-32 q-probs if temp > 0)
    MTP->>MTP: Graphed Chained (m=1): mtp_h_out -> d1..d_{K-1} (adaptive 4th draft if cum_p >= 0.65)
    MTP->>Trunk: Verify [anchor, d0, ..., d_{K-1}] in 1 batched HIP Graph (Argmax or TopK32 tail)
    Trunk->>State: Read S_before -> write S_after (0 intermediate SSM snapshots); save gdn_verify_qkv/ab + conv snaps
    Trunk-->>MTP: Return argmax[0..K] OR 256 B/row sorted top-32 (vals, ids)
    Note over State: Greedy exact match OR Leviathan min(1, p/q) rejection sampling -> n_commit + bonus
    alt n_commit == K (full accept)
        State->>State: O(1) ping-pong flip (gdn_parity ^= 1) — ZERO bytes copied, ZERO kernels!
    else n_commit < K (partial accept / early stop)
        State->>State: Rewind kv_pos + launch graphed graph_gdn_replay[parity][n_commit] on untouched S_before
    end
    Note over MTP: Rewind mtp_kv_pos to after lead; copy committed h_nextn[0..n_commit] -> mtp_h_saved
```

### Key Features Implemented
- **Lossless Leviathan Rejection Sampling (`temp > 0`)**: `src/sampler.rs` implements exact target-distribution preservation: accepts draft $d_j$ with probability $\min(1, p(d_j) / q(d_j))$ and samples the residual distribution $\text{norm}(\max(0, p - q))$ on rejection, plus bonus token from $p(\cdot \mid d_{0..n_{\text{acc}}-1})$.
- **In-Graph GPU `topk32_vocab_f32`**: Scans 248,320 FP32 logits on GPU (`grid = (M, 1, 1)`, `block = (1024, 1, 1)`) using a fast threshold pass + LDS fallback + exact multi-pass fallback (`--self-test` verifies exact bit match across all 3 paths) and transfers only `256 B/row` via pinned DMA (cutting PCIe transfer by `~3,880×` vs 4 MB full logits!). Falls back cleanly to full CPU logits when `top_k == 0 || top_k > 32`.
- **Greedy Hybrid 4-Gram Prompt-Lookup + Standalone `--lookup`**:
  - In greedy `--mtp` mode, `draft_prompt_lookup_strong` checks for an exact 4-gram match in token history before invoking `blk.64` (accelerating code edits to **`188.6 tok/s`** while keeping `blk.64` KV synchronized via KV-only catch-up). Disabled at `temp > 0` so stochastic mode preserves full Leviathan `blk.64` $p/q$ acceptance.
  - Standalone `--no-mtp --lookup 4` drafts 2–4-gram continuations with zero extra weights (**`192.7 tok/s`** on code edits, `142–150 tok/s` over HTTP).
- **Confidence-Gated Adaptive Depth (`temp > 0`, `--mtp 3`)**: Always runs `k = 3` (`M = 4`), extending to a 4th draft (`M = 5`) only when cumulative draft probability $\prod q(d_i) \ge 0.65$.
- **Zero-Snapshot Double-Buffered Ping-Pong GDN**: Uses 1× alternate bank (`gdn_ssm_alt`, `151 MB` FP32) instead of 5× per-token SSM snapshots (`755 MB`), saving **`~590 MB` VRAM** and cutting `~0.7–0.8 ms/verify`. Synchronizes Conv1D snapshots (`gdn_snap_conv`) + `gdn_verify_qkv`/`gdn_verify_ab` (`9.9 MB`) with graphed `graph_gdn_replay[parity][n_commit]` on partial accept or mid-batch `max_tokens`/stop cutoffs.

---

## 3. HIP Graph Architecture & Startup Pre-Warmer (88 Graphs, 0 Extra VRAM)

A single 64-layer trunk pass issues hundreds of kernel dispatches (WDDM launch overhead ~3–4 ms eager). `bonsai-gfx1101` captures the entire pipeline into reusable `HipGraphExec` pools indexed by `(gdn_parity ∈ 0..2, Split-K tier ∈ 0..4, M, LogitTail)`:

| Graph Pool | Dimensions | Tail Variants | Purpose |
|---|---|---|---|
| `graph_verify_batch` / `_topk32` / `_logits` | `[2][4][4]` | `Argmax`, `TopK32`, `None` | Full 64-layer speculative verify (`M = 2..5`) |
| `graph_gdn_replay` | `[2][4]` | — | Synchronized 48-layer Conv1D restore + `1 + n_commit` GDN replay on rejection |
| `graph_mtp_draft_m1` / `_topk32` | `[4]` | `Argmax`, `TopK32` | Chained `m = 1` `blk.64` draft from `mtp_h_out` |
| `graph_mtp_lead` / `_topk32` | `[5][4]` | `Argmax`, `TopK32` | Deferred `m = 1..=5` `blk.64` lead catch-up + anchor draft from `mtp_h_saved` |
| `graph_decode_m1_greedy` / `_topk32` / `_logits` | `[2][4]` | `Argmax`, `TopK32`, `None` | Single-token `--no-mtp` / fallback decode |

- **Device-Pointer Positioning**: Kernels read `kv_pos_dev`, `mtp_kv_pos_dev`, and `mtp_last_kv_pos_dev` from 4-byte GPU buffers staged via pinned `host_small_in`, so graphs never re-capture as context advances within a Split-K tier (`<256`, `256..4095`, `4096..16383`, `>=16384`).
- **Startup Pre-Warmer (`BonsaiState::prewarm_graphs`)**: In `--serve` mode, pre-captures all **88 hot graphs** (`48` greedy + `40` `topk32` for `--mtp 3`, or `8` `decode_m1` graphs for `--no-mtp`) in **`44–55 ms`** with **`0.00 GB` extra GPU VRAM**, eliminating cold-capture stalls on Turn 1 and across Split-K tier transitions.
