# QuantumEvo Framework

## Structure

```
quantumevo/
├── main.py                          # Entry point
├── framework.py                     # QuantumEvo algorithm (evolution loop)
├── cfg/
│   ├── config.yaml                  # GA parameters, timeout, wandb
│   ├── problem/bdd_ordering.yaml    # Problem definition
│   └── llm_client/                  # LLM provider configs (openai, qwen, gpt_oss, ...)
├── bdd_ordering/
│   ├── eval.py                      # Evaluation pipeline (build + hdbs)
│   ├── build_evolved.sh             # Compiles evolved C code into CUDD
│   ├── data_utils.py                  # Instance loading and BLIF parsing
│   ├── gpt_cuddFunc.c               # Function
│   ├── dataset/
│   │   ├── use4train/               # Search instances + CUDD baselines
│   │   └── use4eval/                # Held-out evaluation 
│   └── test/                    # Comparison scripts vs CUDD baselines
│       ├── compare_results.py
│       ├── baseline.py
│       └── gpt_cuddFunc_hga.c       # Best evolved function for comparison
├── prompts/bdd_ordering/            # LLM prompt templates and seed functions
└── utils/llm_client/                # LLM client implementations
```

## Installation

```bash
# From QuantumEvo/quantumevo/
uv venv --python 3.12 && source .venv/bin/activate
uv sync --all-extras
```

Requires CirKit/RevKit to be built first (`../cirkit/build/programs/revkit`).

## Usage

```bash
# Run evolution
python main.py problem=bdd_ordering llm_client=gpt_oss
```

Key config options (`cfg/config.yaml` / `cfg/problem/bdd_ordering.yaml`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_fe` | 200 | Maximum function evaluations |
| `pop_size` | 10 | Population size per generation |
| `init_pop_size` | 30 | Initial population size |
| `timeout` | 40 | Evaluation timeout (seconds) |
| `num_seeds` | 3 | Seeds per evaluation (best-of-N) |
| `bdd_metric` | `quantum_cost` | Optimization target (`quantum_cost` or `bdd_nodes`) |
| `bdd_dataset` | `use4train` | Training dataset |

## Evaluation

The evolved C function (`cuddFunc`) is compiled into CUDD and called by RevKit as a custom BDD reordering algorithm (ID 22). Each candidate is scored as:

```
gap % = (quantum_cost_evolved − quantum_cost_best_known) / quantum_cost_best_known × 100
```

Lower is better. Score of 0 means matching the best known CUDD algorithm.

## Comparing Results

```bash
# Or manually:
cd bdd_ordering/test
python baseline.py 
python compare_results.py \
    --c-file gpt_cuddFunc_hga.c \
    --dataset paper148 \
    --best-of 3
```

## Dataset

```
dataset/
├── use4eval/                   # Hold-out: revlib_pla_blif (96), lgsync91_iscas85_blif (52)
└── use4train/                  # Training: 150 augmented instances
    ├── all_dataset/            # .blif files + _BDD_all/ baseline results
    ├── train_pla_100.txt       # Training split
    ├── val_pla_50.txt          # Validation split
    ├── gen_revlib_pla_aug.py   # Augments use4eval/revlib_pla_blif/ → ~480 instances
    └── build_qc_dataset.py     # Runs CUDD algorithms to build baselines
```

Dataset creation pipeline:
```
use4eval/revlib_pla_blif/ (96 circuits)
    ↓ gen_revlib_pla_aug.py  [input negation, output complement, don't-care expansion]
revlib_pla_aug_blif/  (intermediate, ~480 circuits)
    ↓ build_qc_dataset.py  [SIFT, SYMM_SIFT, GROUP_SIFT, ANNEALING, GENETIC]
use4train/all_dataset/  (150 circuits with pre-computed QC baselines)
``