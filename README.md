<div align="center">
  <a href="docs/assets/poster.pdf">
    <img src="docs/assets/poster.png" alt="Capstone research poster: Cross-Model KV Cache Reuse and Compression" width="720" />
  </a>
  <br />
  <a href="docs/assets/poster.pdf">Full-resolution poster (PDF)</a>

  <h1>Cross-Model KV Cache Reuse and Compression<br />for Device-Edge LLM Serving with LoRA</h1>
  <p><strong>2026 Capstone Design · Kyung Hee University</strong></p>
  <p>Seong Ho Jeon · Che Won Song · Jeong Woo Nam<br />Advisor: Prof. Min Seok Choi</p>
  <p>Department of Electronic Engineering</p>
  <p><strong>Python · PyTorch · Qwen3 · LoRA · Triton · CUDA · TCP/Linux</strong></p>
</div>

---

## Overview

Repeated prefill of long contexts wastes computation when multiple LoRA-adapted language models serve related requests. Reusing cached key/value states can reduce this cost, but cache lookup, network transfer, compression, and cross-model reconstruction introduce additional overhead and potential quality loss.

This capstone project investigates a device–edge LLM serving architecture that combines semantic cache lookup, low-bit communication and storage, and cross-model KV mapping with selective recomputation. Rather than considering mapper latency alone, we evaluate serving latency, communication payload, cache hits under a fixed memory budget, and downstream answer quality.

## Research Highlights

| Experiment | Reported result | Comparison |
| :--- | :--- | :--- |
| Semantic cache reuse | **18.6–20.4% lower TTFT** | FULL, Qwen3-1.7B / 4B |
| Semantic cache reuse | **14.3–17.7% lower service latency** | FULL, same experiment |
| Communication | **20.3–20.7% lower bidirectional payload** | FULL, same experiment |
| Compressed cache | **30/192 → 192/192 hits** | BF16 vs. compressed KV, 4 GiB budget |
| Cross-model reuse | **496 → 387 ms TTFT** | Linear Mapping vs. Proposed |
| Cross-model reuse | **37.4% → 46.5% QA F1** | Linear Mapping vs. Proposed |
| Integrated serving | **3.35 → 2.95 s TTFT** | Full Prefill vs. Proposed |

These results come from separate experiments reported in the submitted poster; they are not a single combined benchmark or a guarantee across workloads. In particular, semantic reuse reduces Gold BLEU by 0.56–1.79 points, and the integrated serving experiment loses 8.81 QA F1 points relative to Full Prefill.

## System Architecture

<p align="center">
  <img src="docs/assets/system_architecture.png" alt="Device-edge architecture with compressed KV upload, lookup, direct reuse, cross-model mapping and full-prefill fallback" width="850" />
</p>

The edge server routes requests according to cache availability and model/adapter compatibility:

- **Direct reuse:** restore a compatible cached prefix and continue serving.
- **Cross-model reuse:** map source KV to the target representation and selectively recompute token positions using rank disagreement.
- **Cache miss:** execute full prefill and admit the resulting cache according to the configured policy.

The system also investigates compressed uploads from the user device and split LoRA projection exchange between the user device and edge server.

## Core Modules

| Module | Design |
| :--- | :--- |
| Semantic Cache Lookup | TinyBERT-based candidate selection, token matching, and reuse eligibility checks; inspired by SemCache. |
| Low-Bit Compression | Per-token quantization, 5-bit packing, and fused Triton encoding/decoding for LoRA projection deltas; packed resident KV storage is evaluated separately. |
| Cross-Model KV Transfer | Layer-selected affine mapping from source to target KV space, with model/adapter-specific mapping routes. |
| Selective Recomputation | RaReCache-inspired ranking based on full-rank versus reduced-rank prediction disagreement. |
| Device–Edge Communication | TCP transport, KV upload and reuse, LoRA delta exchange, and network/latency instrumentation. |

## Repository Structure

```text
KV-cache/
├── baseline/                  # Reference methods and characterization
│   ├── GP_semcache/
│   ├── crosskv/
│   ├── lora_exp/
│   └── sparkv/
├── proposed/
│   ├── src/
│   │   ├── cache/             # Prefix cache, policy, KV bitpacking
│   │   ├── kv_transfer/       # Affine mapping and adapter-pair transfer
│   │   ├── models/            # Qwen3 and LoRA execution
│   │   ├── serving/           # Request routing and serving engine
│   │   └── exp/               # Mapper and selective-recomputation studies
│   ├── communication/         # Device–edge transport and measurements
│   │   ├── tx/
│   │   ├── rx/
│   │   └── metrics/
│   ├── validation/            # Controlled workloads and E2E experiments
│   └── tests/
├── run/                       # Seraph/Slurm and lab-server launchers
├── docs/                      # Technical documentation and poster assets
└── README.md
```

## Running the Research Code

This is a research repository rather than a turnkey production service. Model snapshots, fitted mapper artifacts, LoRA checkpoints, datasets, and a compatible CUDA environment must be provisioned before running the corresponding experiments.

See the [Qwen3 serving documentation](docs/QWEN3_SEMCACHE_SERVING.md) for the environment and controlled serving configuration, and the [launcher documentation](run/README.md) for baseline execution details. Some documentation describes earlier milestones and should be read in conjunction with the current experiment configuration.

The following are existing Seraph entry points on the main branch. Inspect the corresponding configuration and Slurm resource availability before submission.

```bash
# From the repository root, in the configured environment.
mkdir -p logs results/comm
bash -n run/seraph/qwen3_serving_e2e.sh
bash -n run/seraph/qwen3_ud_es_tc.sh

# Integrated serving evaluation
sbatch run/seraph/qwen3_serving_e2e.sh

# Communication evaluation (requires Linux network namespace support)
sbatch run/seraph/qwen3_ud_es_tc.sh
```

These launchers are entry points, not a promise of exact poster reproduction from a clean checkout. Poster-specific configurations and external artifacts must match the reported experimental setup.

## Research Foundations

The implementation integrates and evaluates ideas from the following works; the referenced methods are credited to their original authors.

- Hu et al., **LoRA: Low-Rank Adaptation of Large Language Models**, ICLR 2022.
- Ren et al., **SemCache: Semantic-Aware Cache Sharing for Efficient Multi-User LoRA-Adapted LLM Inference at the Edge**, INFOCOM 2026.
- Heo et al., **Cross-Model KV Cache Transfer in LLM Families**, 2026.
- Liu et al., **CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving**, SIGCOMM 2024.
- Qu et al., **CacheBridge: Efficient Cross-Model KV Transfer**, 2026.
- Panferov et al., **QuEST: Stable Training of LLMs with 1-Bit Weights and Activations**, ICML 2025.
- Tillet et al., **Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations**, 2019.
- Sarkar et al., **RaReCache: Bridging the Gap in Cross-Model KV Cache Reuse via Rank disagreement-based Selective Recomputation**, 2026.
- Jiao et al., **TinyBERT: Distilling BERT for Natural Language Understanding**, EMNLP 2020.

Full references and experiment descriptions are available in the [capstone poster](docs/assets/poster.pdf).

## Project Status

Capstone poster submitted, December 2026. The project reports experimental trade-offs in device–edge LLM serving; it does not claim universal accuracy preservation, production readiness, or publication acceptance.
