"""
CUDD Dynamic Reordering Baselines

Evaluate circuits using CUDD's built-in dynamic reordering methods:
- sift: CUDD_REORDER_SIFT (basic sifting)
- symm_sift: CUDD_REORDER_SYMM_SIFT (symmetric sifting)
- group_sift: CUDD_REORDER_GROUP_SIFT (group sifting)
- annealing: CUDD_REORDER_ANNEALING (simulated annealing)
- genetic: CUDD_REORDER_GENETIC (genetic algorithm)
- none: CUDD_REORDER_NONE (natural order, no reordering)

Usage examples
--------------
python baseline.py --timeout 7200
"""

import os
import json
import time
import subprocess
import signal
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm


# =========================
# Timeout handling
# =========================

class TimeoutException(BaseException):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException()


# =========================
# Path setup
# =========================

SCRIPT_DIR = Path(__file__).resolve().parent
PROBLEM_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = PROBLEM_DIR.parent.parent  # QuantumEvo/quantumevo/
REVKIT_DIR = PROJECT_ROOT / "cirkit" / "build" / "programs"
REVKIT_PATH = REVKIT_DIR / "revkit"


# =========================
# CUDD Reordering Methods
# =========================

CUDD_REORDER_METHODS = {
    "none": 1,          # CUDD_REORDER_NONE
    "sift": 4,          # CUDD_REORDER_SIFT
    "symm_sift": 6,     # CUDD_REORDER_SYMM_SIFT
    "group_sift": 14,   # CUDD_REORDER_GROUP_SIFT
    "annealing": 16,    # CUDD_REORDER_ANNEALING
    "genetic": 17,      # CUDD_REORDER_GENETIC
    "func": 22,        # CUDD_REORDER_FUNC
}


def run_synthesis_with_reorder(
    blif_path: str,
    reorder_method: str = "sift",
    ordering_indices: Optional[List[int]] = None,
) -> Dict:
    """Run RevKit synthesis with CUDD dynamic reordering.

    Args:
        blif_path: Path to BLIF file
        reorder_method: One of the CUDD reordering methods
        ordering_indices: Optional initial ordering (if None, uses natural order)

    Returns:
        Dict with synthesis results
    """
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(REVKIT_DIR)

    reorder_id = CUDD_REORDER_METHODS.get(reorder_method, 4)

    # Build command
    if ordering_indices is not None:
        ordering_str = ",".join(str(idx) for idx in ordering_indices)
        cmd = f"hdbs --pla {blif_path} --ordering {ordering_str} --reordering {reorder_id}; ps -c"
    else:
        cmd = f"hdbs --pla {blif_path} --reordering {reorder_id}; ps -c"

    result = {
        "success": False,
        "quantum_cost": None,
        "gates": None,
        "t_count": 0,
        "lines": 0,
        "bdd_nodes": 0,
        "logic_qubits": 0,
    }

    try:
        proc = subprocess.run(
            [str(REVKIT_PATH), "-c", cmd],
            capture_output=True,
            text=True,
            env=env,
        )

        if proc.returncode == 0:
            result["success"] = True
            for line in proc.stdout.split("\n"):
                if line.startswith("Shared nodes:"):
                    result["bdd_nodes"] = int(line.split()[2])
                elif line.startswith("Lines:"):
                    result["lines"] = int(line.split()[1])
                elif line.startswith("Gates:"):
                    result["gates"] = int(line.split()[1])
                elif line.startswith("T-count:"):
                    result["t_count"] = int(line.split()[1])
                elif line.startswith("Logic qubits:"):
                    result["logic_qubits"] = int(line.split()[2])
                elif line.startswith("QC (SK2013):"):
                    result["quantum_cost"] = int(line.split()[2])

    except TimeoutException:
        raise
    except Exception as e:
        result["error"] = str(e)

    return result


def evaluate_baseline_single(
    blif_path: Path,
    reorder_method: str,
    timeout_sec: int = 180,
) -> Dict:
    """Evaluate a single circuit with a CUDD reordering method."""
    circuit_name = blif_path.name
    start_time = time.time()

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout_sec)

    try:
        synth = run_synthesis_with_reorder(str(blif_path), reorder_method)

        result = {
            "circuit_name": circuit_name,
            "method": reorder_method,
            "success": synth["success"],
            "quantum_cost": synth["quantum_cost"],
            "gates": synth["gates"],
            "t_count": synth["t_count"],
            "lines": synth["lines"],
            "bdd_nodes": synth["bdd_nodes"],
            "logic_qubits": synth["logic_qubits"],
            "total_time": time.time() - start_time,
        }

    except TimeoutException:
        result = {
            "circuit_name": circuit_name,
            "method": reorder_method,
            "success": False,
            "quantum_cost": float("inf"),
            "gates": float("inf"),
            "bdd_nodes": float("inf"),
            "t_count": 0,
            "lines": 0,
            "logic_qubits": 0,
            "error": f"Timeout ({timeout_sec}s)",
            "total_time": timeout_sec,
        }

    except Exception as e:
        result = {
            "circuit_name": circuit_name,
            "method": reorder_method,
            "success": False,
            "error": str(e),
            "total_time": time.time() - start_time,
        }

    finally:
        signal.alarm(0)

    return result


def evaluate_baseline(
    blif_dir: Path,
    reorder_method: str = "sift",
    timeout_sec: int = 180,
) -> List[Dict]:
    """Evaluate all circuits with a CUDD reordering method.

    Args:
        blif_dir: Directory containing BLIF files
        reorder_method: CUDD reordering method name
        timeout_sec: Timeout per circuit

    Returns:
        List of result dicts
    """
    blif_files = sorted(blif_dir.glob("*.blif"))

    print(f"Evaluating {len(blif_files)} circuits with {reorder_method} (timeout={timeout_sec}s)")

    results = []
    for blif_path in tqdm(blif_files, desc=f"Baseline ({reorder_method})"):
        result = evaluate_baseline_single(blif_path, reorder_method, timeout_sec)
        results.append(result)

    return results


def evaluate_all_baselines(
    blif_dir: Path,
    methods: List[str] = None,
    timeout_sec: int = 180,
) -> Dict[str, List[Dict]]:
    """Evaluate all circuits with multiple CUDD reordering methods.

    Args:
        blif_dir: Directory containing BLIF files
        methods: List of method names (default: sift, symm_sift, group_sift, genetic)
        timeout_sec: Timeout per circuit

    Returns:
        Dict mapping method name to list of results
    """
    if methods is None:
        methods = ["none", "sift", "symm_sift", "group_sift", "genetic"]

    all_results = {}
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Running baseline: {method}")
        print(f"{'='*60}")
        results = evaluate_baseline(blif_dir, method, timeout_sec)
        all_results[method] = results

        success_count = sum(1 for r in results if r.get("success", False))
        print(f"Completed: {success_count}/{len(results)} successful")

    return all_results


# =========================
# Dataset configurations
# =========================

DATASETS = {
    "revlib": "revlib_pla_blif",
    "lgsync91": "lgsync91_iscas85_blif",
}


# =========================
# Main
# =========================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CUDD Baseline Evaluation")
    parser.add_argument("--method", type=str, default=None,
                        help="Single method to run (default: run all)")
    parser.add_argument("--timeout", type=int, default=90,
                        help="Timeout per circuit (seconds)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file path")
    parser.add_argument("--dataset", type=str, default="revlib",
                        choices=list(DATASETS.keys()),
                        help="Dataset to evaluate (default: revlib)")
    args = parser.parse_args()

    BLIF_DIR = PROBLEM_DIR / "dataset" / "use4eval" / DATASETS[args.dataset]
    OUTPUT_DIR = SCRIPT_DIR / "results"
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"Dataset: {args.dataset} ({DATASETS[args.dataset]})")
    print(f"RevKit exists: {REVKIT_PATH.exists()}")
    print(f"BLIF files: {len(list(BLIF_DIR.glob('*.blif')))}")

    if args.method:
        # Single method
        results = evaluate_baseline(BLIF_DIR, args.method, args.timeout)
        output_path = args.output or (OUTPUT_DIR / f"baseline_{args.method}_{args.dataset}.json")
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved to: {output_path}")
    else:
        # All methods
        all_results = evaluate_all_baselines(BLIF_DIR, timeout_sec=args.timeout)
        output_path = args.output or (OUTPUT_DIR / f"baseline_all_{args.dataset}.json")
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved all results to: {output_path}")
