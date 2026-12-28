---
title: MTP Speculative Decoding & HIP Graphs
date: 2026-12-28
tags:
  - architecture
  - mtp
  - speculative-decoding
  - hip-graphs
  - performance
---

# MTP Speculative Decoding & HIP Graphs

Ternary-Bonsai-2.5-27B ships with a native Multi-Token Prediction (MTP) head stored as `blk.64` (`Q4_0`, ~180 MB, **no Hadamard rotation**). Combining `blk.64` drafting with fast tile-major batched verification (`M = 2..5`) and HIP Graph replay pushes decode throughput from **60 tok/s** to **100–118 tok/s** with identical greedy outputs.

Back to [[Home]] | See also: [[Hybrid Attention & Gated DeltaNet]], [[Benchmarks & Profiling History]]

---

## 1. How `blk.64` Works

`blk.64` is a single dense full-attention Qwen3.5 block with its own FP16 KV cache (`mtp_k_cache`, `mtp_v_cache`) and `Q4_0` weights (`eh_proj`, `qkv`, `attn_output`, `ffn_gate_up`, `ffn_down`).

At MTP step position `p + 1`, it fuses the **previous trunk post-`output_norm` hidden state** $h_p$ with the **next token embedding** $e_{p+1}$:

1. $e_{\text{norm}} = \text{RMSNorm}(e_{p+1}, \text{nextn.enorm})$
2. $h_{\text{norm}} = \text{RMSNorm}(h_p, \text{nextn.hnorm})$
3. $x_{\text{mtp}} = \text{eh\_proj} \cdot [e_{\text{norm}} \,\|\, h_{\text{norm}}]$ (`10240 -> 5120`, `Q4_0`)
4. Standard gated full-attention block (`24` Q heads, `4` KV heads, IMROPE, SwiGLU FFN — all `Q4_0`, no Hadamard)
5. $h_{\text{mtp}} = \text{RMSNorm}(x_{\text{mtp}}, \text{nextn.shared\_head\_norm})$
6. Draft logits via the **shared trunk LM head**: $\text{output.weight} \cdot H_{1024}(D_{5120} \cdot h_{\text{mtp}})$, then GPU argmax.

> [!important] Crucial RoPE Alignment (`p + 1`, Not `p`)
> Following PrismML's `common/speculative.cpp` (`common_speculative_impl_draft_mtp`), the input pair $(h_p, x_{p+1})$ is assigned **MTP RoPE position $p + 1$** (matching the position of token $x_{p+1}$, unlike EAGLE3 which uses $p$).

---

## 2. Speculative Loop & State Synchronization

```mermaid
sequenceDiagram
    participant MTP as blk.64 Drafter (Q4_0)
    participant Trunk as 64-Layer Trunk (PQ2_0, HIP Graph)
    participant State as KV + 48x GDN State

    Note over MTP,State: Prefill populates Trunk KV/GDN + MTP KV-only catch-up on prompt[1..L-1]
    MTP->>MTP: Lead batch: deferred true trunk h_nextn[0..n_acc] + anchor -> draft d0
    MTP->>MTP: Chain steps 1..K-1 using mtp_h_out -> d1..d_{K-1}
    MTP->>Trunk: Verify [anchor, d0, ..., d_{K-1}] in 1 batched HIP Graph pass (M = 1 + K)
    Trunk->>State: Record per-token GDN conv & SSM snapshots (slots 0..K)
    Trunk-->>MTP: Return target argmax[0..K]
    Note over State: Accept longest prefix n_acc + bonus target[n_acc]
    alt n_acc < K
        State->>State: Rollback trunk kv_pos & copy GDN snapshot slot n_acc -> live state
    end
    Note over MTP: Rewind mtp_kv_pos to after lead batch; stage true trunk h_nextn[0..n_acc] for next lead batch
```

### Key Correctness & Speed Tricks
- **Prompt KV-Only Catch-Up**: During prefill, `forward_mtp_step(..., compute_draft_token=false)` populates `blk.64`'s KV cache for `(t_{i+1}, h_i)` across the entire prompt, stopping immediately after `full_attn_qknorm_imrope_kvwrite` (skipping attention, FFN, and LM head).
- **Deferred True-`h_nextn` Catch-Up**: Draft chain steps `1..K-1` feed `blk.64`'s own `mtp_h_out` rather than trunk `h_nextn`. After verification accepts `n_acc` tokens, `mtp_kv_pos` is rewound to before the chained steps and the **true trunk** `h_nextn[0..=n_acc]` rows are folded into the next iteration's lead call (only computing attention + FFN + LM head on the final anchor row!).
- **GDN Rollback Snapshots**: Because Gated DeltaNet mutates its `[48, 128, 128]` state and `[10240, 3]` conv window in-place, `gdn_conv1d_silu_l2norm` and `gated_delta_net_step` optionally write post-token snapshots into `gdn_snap_conv` / `gdn_snap_ssm` during verify passes. On rejection (`n_acc < K`), `rollback_gdn_to_slot(n_acc)` restores exact state via async D2D copies.

---

## 3. HIP Graph Capture & Replay

A single trunk pass issues **~692 kernel launches** (48 GDN × 11 + 16 Full Attn × 10 + embed/norm/head/argmax). On Windows WDDM, eager submission adds ~3–4 ms of CPU/driver launch latency per pass.

`bonsai-gfx1101` eliminates this overhead via HIP Graphs (`hipStreamBeginCapture` $\rightarrow$ `hipGraphInstantiate` $\rightarrow$ `hipGraphLaunch`):
1. **Device-Pointer `kv_pos_dev`**: Both `full_attn_qknorm_imrope_kvwrite` and `full_attn_flash` read `kv_start_pos` from a 4-byte GPU buffer (`kv_pos_dev`) instead of a kernel-argument scalar.
2. **One-Time Capture**: On the first decode step (or first verify batch of size `M`), the entire 64-layer graph (embed $\rightarrow$ 64 layers $\rightarrow$ `output_norm` $\rightarrow$ LM head $\rightarrow$ GPU `argmax_vocab_f32`) is captured into a reusable `HipGraphExec`.
3. **Per-Step Replay**: Each subsequent step copies only 20 bytes (`token_id`, `pos_3d[3]`, `kv_pos`) via pinned host memory (`host_small_in`), calls `hipGraphLaunch` (1 WDDM submission), and reads back 4 bytes (`argmax_dev`).

> [!note] MTP Limitations
> Currently MTP runs only when `--temp 0.0` (greedy). Stochastic rejection sampling for `--temp > 0` is not yet implemented; see [[Bugs & Known Limitations#MTP Silently Disabled When Temperature > 0]].
