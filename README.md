# QuantumEvo

LLM-driven evolutionary framework for BDD variable ordering optimization in quantum circuit synthesis.

**TMLR 2026 Accepted** · [Paper (OpenReview)](https://openreview.net/forum?id=iL7YeQp7je)

## Repository Structure

```
QuantumEvo/
├── cirkit/       # C++ logic synthesis library (RevKit/CUDD)
└── quantumevo/   # QuantumEvo framework
```

## Overview

QuantumEvo uses a large language model to automatically evolve C heuristic functions for the BDD variable ordering problem. Each evolved heuristic is compiled into CUDD and evaluated on real reversible circuit benchmarks.

**Evaluation metric**: Quantum cost gap % = `(evolved − best_known) / best_known × 100` (lower is better)

## Setup

### 1. Build CirKit (RevKit)

Run from the repository root (`QuantumEvo/`):

```bash
cmake -S cirkit -B cirkit/build \
    -Denable_cirkit-addon-reversible=ON \
    -Denable_cirkit-addon-formal=OFF
cmake --build cirkit/build --target revkit -j$(nproc)
```

Requires: `build-essential g++ cmake libboost-all-dev libgmp3-dev libxml2-dev zlib1g-dev liblapack-dev libopenblas-dev libreadline-dev`

### 2. Set Up Python Environment

```bash
uv venv --python 3.12 quantumevo/.venv
source quantumevo/.venv/bin/activate
uv sync --project quantumevo --all-extras
```

### 3. Configure an LLM Client

```bash
# OpenAI
export OPENAI_API_KEY="your-key"

# GPT-OSS
export GPT_OSS_API_KEY="your-key"
# Then set base_url in quantumevo/cfg/llm_client/gpt_oss.yaml.
```

## Quick Start

```bash
(
    cd quantumevo
    python main.py llm_client=openai
)
```

## Using the Best Evolved Heuristic

The best evolved heuristic found by QuantumEvo is available at
`quantumevo/bdd_ordering/test/gpt_cuddFunc_hga.c`. To evaluate it:

```bash
(
    cd quantumevo/bdd_ordering/test
    python compare_results.py \
        --c-file gpt_cuddFunc_hga.c \
        --dataset paper148 \
        --best-of 3
)
```

## References
- **BDD2Seq**: [Enabling Scalable Reversible-Circuit Synthesis via Graph-to-Sequence Learning](https://arxiv.org/pdf/2511.08315) (AAAI 2026)
- **ReEvo**: [Large Language Models as Hyper-Heuristics with Reflective Evolution](https://arxiv.org/abs/2402.01145) (NeurIPS 2024)
- **CirKit**: [RevKit: An open source toolkit for the design of reversible circuits](https://link.springer.com/chapter/10.1007/978-3-642-29517-1_6) (International Workshop on Reversible Computation 2011)
## License

Original QuantumEvo contributions are licensed under the [MIT License](LICENSE),
Copyright (c) 2026 Yoonju Sim and contributors.

Portions of this repository are derived from third-party open-source projects,
including ReEvo and CirKit, and remain subject to their original licenses and
copyright notices. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for details.
