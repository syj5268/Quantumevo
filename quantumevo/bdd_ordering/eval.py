import fcntl
import os
import re
import subprocess
import sys
import time
import numpy as np
from multiprocessing import Pool, cpu_count
from functools import partial
from pathlib import Path
from typing import List, Optional, Tuple

# ── Paths ─────────────────────────────────────────────────────────────────────
PROBLEM_DIR  = Path(__file__).resolve().parent
PROJECT_ROOT = PROBLEM_DIR.parent.parent          # QuantumEvo/quantumevo/
CIRKIT_BUILD = PROJECT_ROOT / "cirkit" / "build"
REVKIT_DIR   = CIRKIT_BUILD / "programs"
REVKIT_PATH  = REVKIT_DIR / "revkit"

CUDD_FUNC_SRC  = PROJECT_ROOT / "cirkit" / "lib" / "cudd" / "cudd" / "cuddFunc.c"
GPT_CUDD_FUNC  = PROBLEM_DIR / "gpt_cuddFunc.c"
BUILD_SCRIPT   = PROBLEM_DIR / "build_evolved.sh"
BUILD_LOCK     = PROBLEM_DIR / ".eval_build.lock"   # serialises concurrent builds

DEFAULT_SEED = 42

DEBUG_SEEDS = os.environ.get("BDD_DEBUG_SEEDS", "false").lower() == "true"

# ── Build step ────────────────────────────────────────────────────────────────

FUNC_HOOK_FALLBACKS = {
    "Cudd_SetFuncOutputs": """
void Cudd_SetFuncOutputs(DdManager *dd, DdNode **nodes, int n)
{
    (void)dd;
    (void)nodes;
    (void)n;
}
""",
    "Cudd_ClearFuncOutputs": """
void Cudd_ClearFuncOutputs(DdManager *dd)
{
    (void)dd;
}
""",
}


def _strip_c_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    source = re.sub(r"//.*?$", "", source, flags=re.M)
    return source


def _has_c_function_definition(source: str, name: str) -> bool:
    no_comments = _strip_c_comments(source)
    return re.search(rf"\b{name}\s*\([^;]*?\)\s*\{{", no_comments, flags=re.S) is not None


def _ensure_func_hooks(source: str) -> Tuple[str, List[str]]:
    missing = [
        name for name in FUNC_HOOK_FALLBACKS
        if not _has_c_function_definition(source, name)
    ]
    if not missing:
        return source, []

    fallback = "\n/* QuantumEvo fallback: required RevKit/CUDD func ABI hooks. */\n"
    fallback += "\n".join(FUNC_HOOK_FALLBACKS[name] for name in missing)
    return source.rstrip() + "\n\n" + fallback + "\n", missing

def build_evolved(src_path: Optional[Path] = None) -> bool:
    """
    Copy gpt_cuddFunc.c (or *src_path*) → cuddFunc.c and run the fast partial
    rebuild.  A file lock on BUILD_LOCK serialises concurrent callers so that
    parallel population evaluation in QuantumEvo cannot corrupt the shared libcudd.a.
    Returns True on success.
    """
    gpt_src = Path(src_path) if src_path else GPT_CUDD_FUNC
    if not gpt_src.exists():
        print(f"[ERROR] {gpt_src} not found")
        return False

    with open(BUILD_LOCK, 'w') as _lf:
        fcntl.flock(_lf, fcntl.LOCK_EX)
        try:
            source = gpt_src.read_text()
            source, added_hooks = _ensure_func_hooks(source)
            CUDD_FUNC_SRC.write_text(source)
            if added_hooks:
                print(f"[*] Added missing func hooks: {', '.join(added_hooks)}")
            print(f"[*] Wrote {gpt_src.name} → {CUDD_FUNC_SRC}")

            t0 = time.time()
            result = subprocess.run(
                ["bash", str(BUILD_SCRIPT), "--stage2-only"],
                capture_output=True, text=True,
            )
            elapsed = time.time() - t0

            if result.returncode != 0:
                print(f"[ERROR] build_evolved.sh failed ({elapsed:.1f}s):")
                print(result.stderr[-2000:])
                return False

            print(f"[*] Build succeeded ({elapsed:.2f}s): {result.stdout.strip()}")
            return True
        finally:
            fcntl.flock(_lf, fcntl.LOCK_UN)


# ── Single-circuit evaluation ─────────────────────────────────────────────────

def _revkit_env() -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(REVKIT_DIR)
    return env


def _parse_shared_nodes(stdout: str) -> Optional[int]:
    for line in stdout.splitlines():
        if line.startswith("Shared nodes:"):
            try:
                return int(line.split()[2])
            except (IndexError, ValueError):
                pass
    return None


def _parse_quantum_cost(stdout: str) -> Optional[int]:
    for line in stdout.splitlines():
        if line.startswith("QC (SK2013):"):
            try:
                return int(line.split()[2])
            except (IndexError, ValueError):
                pass
    return None


def _parse_variable_order(stdout: str) -> Optional[list]:
    for line in stdout.splitlines():
        if line.startswith("Variable order:"):
            raw = line.split(":", 1)[1].strip()
            try:
                return [int(t) for t in raw.split(",") if t.strip()]
            except ValueError:
                return None
    return None


def run_one_seed(
    blif_path: str,
    seed: int,
    metric: str,
    timeout_sec: int = 120,
) -> Optional[float]:
    """Run hdbs for a single seed; return raw metric value or None on failure."""
    if metric == "quantum_cost":
        # Two-phase evaluation is intentional.  Direct synthesis can include
        # CUDD manager state that is not safely replayable from original input
        # labels for every circuit.  We therefore extract only the final
        # variable order and rebuild/synthesize from the original BLIF.
        reorder_cmd = (
            f"hdbs --pla {blif_path} "
            f"--reordering 22 --reorder-seed {seed} "
            f"--no-synthesis --structure"
        )
        try:
            proc1 = subprocess.run(
                [str(REVKIT_PATH), "-c", reorder_cmd],
                capture_output=True, text=True,
                env=_revkit_env(),
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return None

        if proc1.returncode != 0:
            return None

        ordering = _parse_variable_order(proc1.stdout)
        if not ordering:
            return None

        ordering_str = ",".join(str(i) for i in ordering)
        cmd = f"hdbs --pla {blif_path} --ordering {ordering_str}; ps -c"
    else:
        cmd = (
            f"hdbs --pla {blif_path} "
            f"--reordering 22 --reorder-seed {seed} "
            f"--no-synthesis"
        )

    try:
        proc = subprocess.run(
            [str(REVKIT_PATH), "-c", cmd],
            capture_output=True, text=True,
            env=_revkit_env(),
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return None

    if proc.returncode != 0:
        return None

    if metric == "quantum_cost":
        val = _parse_quantum_cost(proc.stdout)
    else:
        val = _parse_shared_nodes(proc.stdout)

    return float(val) if val is not None else None


def get_best_bdd_size(blif_path: str) -> int:
    """Return precomputed best BDD size for this circuit, or -1 if unavailable."""
    from data_utils import get_best_bdd_size as _get_best
    return _get_best(blif_path)


def get_best_metric_value(blif_path: str, metric: str) -> int:
    """Return precomputed best metric value for this circuit, or -1 if unavailable."""
    from data_utils import get_best_metric as _get_best_metric
    return _get_best_metric(blif_path, metric)


def eval_one(
    blif_path: str,
    metric: str = "bdd_nodes",
    seed: int = DEFAULT_SEED,
    num_seeds: int = 1,
    timeout_sec: int = 180,
) -> float:
    """
    Evaluate one BLIF instance.
    If num_seeds > 1, run best-of-N and return the lowest gap.
    Returns gap% = (size - best) / best * 100  (lower is better).
    """
    # Get best metric value (quantum_cost or bdd_nodes depending on metric)
    best_size = get_best_metric_value(blif_path, metric)
    if best_size <= 0:
        return float("inf")

    best_val: Optional[float] = None

    seeds = [seed + i for i in range(num_seeds)]
    for s in seeds:
        val = run_one_seed(blif_path, s, metric, timeout_sec)
        if DEBUG_SEEDS:
            print(f"[*] Seed result: {Path(blif_path).name} seed={s} value={val}", flush=True)
        if val is not None:
            if best_val is None or val < best_val:
                best_val = val

    if best_val is None:
        # return float("inf")
        return 100000000.0  # large penalty for failed evaluation

    if best_size > 0:
        return (best_val - best_size) / best_size * 100.0
    return float("inf")


def _eval_one_worker(args):
    """Wrapper for multiprocessing.Pool."""
    blif_path, metric, seed, num_seeds, timeout_sec = args
    return eval_one(blif_path, metric, seed, num_seeds, timeout_sec)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("[*] Running BDD Ordering C-heuristic Evaluation ...")

    # QuantumEvo passes: problem_size root_dir mode
    problem_size = int(sys.argv[1])
    _root_dir    = sys.argv[2]
    mode         = sys.argv[3]
    assert mode in ("train", "val")

    # Load config (try cpp-specific config first, then fallback to standard)
    import yaml
    config_dir = PROBLEM_DIR.parent / "cfg" / "problem"
    config_path_cpp = config_dir / "bdd_ordering_cpp.yaml"
    config_path = config_dir / "bdd_ordering.yaml"

    yaml_config: dict = {}
    if config_path_cpp.exists():
        with open(config_path_cpp) as f:
            yaml_config = yaml.safe_load(f) or {}
        print(f"[*] Loaded config from: {config_path_cpp.name}")
    elif config_path.exists():
        with open(config_path) as f:
            yaml_config = yaml.safe_load(f) or {}

    metric    = os.environ.get("BDD_METRIC") or yaml_config.get("bdd_metric") or "bdd_nodes"

    # Set BDD_DATASET environment variable for data_utils.py to use
    dataset_subdir = os.environ.get("BDD_DATASET") or yaml_config.get("bdd_dataset") or "use4train"
    os.environ["BDD_DATASET"] = dataset_subdir
    print(f"[*] Using dataset: {dataset_subdir}, metric: {metric}")

    num_seeds = int(os.environ.get("BDD_NUM_SEEDS") or yaml_config.get("num_seeds", 3))

    print(f"[*] num_seeds={num_seeds}, reordering 22")

    # Workers
    num_workers_env = os.environ.get("BDD_NUM_WORKERS", "-1")
    try:
        num_workers = int(num_workers_env)
    except ValueError:
        num_workers = -1
    if num_workers == -1:
        num_workers = cpu_count()

    # ── 1. Build evolved cuddFunc ─────────────────────────────────────────────
    # BDD_GPT_FUNC_PATH is set by framework.py to a per-individual temp file so
    # concurrent eval.py instances don't overwrite each other's source.
    gpt_func_path = os.environ.get("BDD_GPT_FUNC_PATH")
    if not build_evolved(src_path=gpt_func_path):
        print("[FATAL] Build failed – returning penalty score")
        print(float("inf"))
        sys.exit(1)

    # ── 2. Load instances ─────────────────────────────────────────────────────
    sys.path.insert(0, str(PROBLEM_DIR))
    from data_utils import sample_instances
    instances = sample_instances(
        problem_size=problem_size,
        mode=mode,
        dataset_dir=str(PROBLEM_DIR / "dataset"),
        max_gates=1500,
    )
    print(f"[*] Evaluating {len(instances)} instances in {mode} mode "
          f"(metric={metric}, seeds={num_seeds})")

    # ── 3. Evaluate ───────────────────────────────────────────────────────────
    num_workers = min(num_workers, len(instances))
    num_workers = max(1, num_workers)

    timeout_per_instance = None #if mode == "val" else 120
    args_list = [
        (blif_path, metric, DEFAULT_SEED, num_seeds, timeout_per_instance)
        for blif_path in instances
    ]

    if num_workers > 1 and len(instances) > 1:
        print(f"[*] Using {num_workers} parallel workers")
        with Pool(num_workers) as pool:
            objs = pool.map(_eval_one_worker, args_list)
    else:
        print("[*] Sequential evaluation (1 worker)")
        objs = [_eval_one_worker(a) for a in args_list]

    # ── 4. Report ─────────────────────────────────────────────────────────────
    negative_count = 0
    for i, obj in enumerate(objs):
        if obj <= 0:
            negative_count += 1
        print(f"[*] Instance {i}: {objs[i]}")

    avg = float(np.mean(objs))
    neg_ratio = negative_count / len(instances) if instances else 0.0

    print(f"[*] Negative ratio: {neg_ratio:.4f} ({negative_count}/{len(instances)})")
    print(f"[*] Average:")
    print(avg)
