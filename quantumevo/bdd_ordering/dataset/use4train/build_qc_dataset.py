#!/usr/bin/env python3
"""
Build quantum cost dataset for QuantumEvo training.

Runs multiple CUDD reordering algorithms on instances and saves results
in the same format as existing best_algorithm.txt files, but with quantum cost.

Directory structure:
    dataset/use4train/all_dataset/
        {circuit_name}.blif           <- symlink to original
        {circuit_name}_BDD_all/
            best_algorithm.txt        <- best algorithm by quantum cost
            CUDD_REORDER_SIFT_output.txt
            CUDD_REORDER_GENETIC_output.txt
            ...

Usage:
    python build_qc_dataset.py --train-size 100 --val-size 50
    python build_qc_dataset.py --instances-file train_pla_100.txt
"""

import argparse
import ast
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── Paths ────────────────────────────────────────────────────────────────────
# Resides in dataset/use4train/ → parents: use4train(0) dataset(1) bdd_ordering(2) quantumevo(3)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[3]

REVKIT_DIR = PROJECT_ROOT / "cirkit" / "build" / "programs"
REVKIT_PATH = REVKIT_DIR / "revkit"

DATASET_DIR = SCRIPT_DIR.parent           # dataset/
SOURCE_TRAIN_DIR = SCRIPT_DIR / "all_dataset"
OUTPUT_DIR = SCRIPT_DIR / "all_dataset"

# ── CUDD Reordering Algorithms to Run ────────────────────────────────────────
CUDD_ALGORITHMS = {
    "CUDD_REORDER_SIFT": 4,
    "CUDD_REORDER_SYMM_SIFT": 6,
    "CUDD_REORDER_GROUP_SIFT": 14,
    "CUDD_REORDER_ANNEALING": 16,
    "CUDD_REORDER_GENETIC": 17,
}

# Default algorithms to run
DEFAULT_ALGORITHMS = [
    "CUDD_REORDER_SIFT",
    "CUDD_REORDER_SYMM_SIFT",
    "CUDD_REORDER_GROUP_SIFT",
    "CUDD_REORDER_ANNEALING",
    "CUDD_REORDER_GENETIC",
]

# Direct one-pass QC can be invalid for reorderings that change the CUDD
# manager state beyond a plain variable permutation.  Always synthesize from
# the original BLIF using the final reported variable order so the dataset
# reflects only safe, replayable ordering effects.
DIRECT_QC_ALGORITHMS = set()


def _revkit_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(REVKIT_DIR)
    return env


def _run(cmd: str, timeout_sec: Optional[int] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(REVKIT_PATH), "-c", cmd],
        capture_output=True,
        text=True,
        env=_revkit_env(),
        timeout=timeout_sec,
    )


def _normalize_timeout(timeout_sec: Optional[int]) -> Optional[int]:
    """Treat non-positive timeouts as disabled."""
    if timeout_sec is None or timeout_sec <= 0:
        return None
    return timeout_sec


def _parse_hdbs(stdout: str) -> Dict:
    """Extract structured fields from hdbs stdout."""
    out: Dict = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("Variable order:"):
            raw = line.split(":", 1)[1].strip()
            out["variable_order"] = [int(t) for t in raw.split(",") if t.strip()]
        elif line.startswith("Shared nodes:"):
            out["shared_nodes"] = int(line.split()[2])
        elif line.startswith("BDD nodes:"):
            out["bdd_nodes"] = int(line.split()[2])
        elif line.startswith("Lines:"):
            out["lines"] = int(line.split()[1])
        elif line.startswith("Gates:"):
            out["gates"] = int(line.split()[1])
        elif line.startswith("T-count:"):
            out["t_count"] = int(line.split()[1])
        elif line.startswith("Logic qubits:"):
            out["logic_qubits"] = int(line.split()[2])
        elif line.startswith("QC (SK2013):"):
            out["quantum_cost"] = int(line.split()[2])
    return out


def _parse_best_algorithm_file(best_algo_file: Path) -> Optional[Dict]:
    """
    Parse an existing best_algorithm.txt file.

    Returns a dictionary with:
      - best_algorithm
      - best_quantum_cost
      - best_bdd_nodes
      - best_variable_order
      - all_results: mapping algorithm -> result dict
    """
    if not best_algo_file.exists():
        return None

    best_algorithm = None
    best_quantum_cost = None
    best_bdd_nodes = None
    best_variable_order = None
    all_results: Dict[str, Dict] = {}
    in_results = False

    success_re = re.compile(r"^(\S+):\s+QC=(\d+),\s+BDD=(\d+)$")
    failed_re = re.compile(r"^(\S+):\s+FAILED\s+\((.*)\)$")

    try:
        with open(best_algo_file, "r") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("Best algorithm:"):
                    best_algorithm = line.split(":", 1)[1].strip()
                elif line.startswith("Smallest quantum cost:"):
                    try:
                        best_quantum_cost = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("Smallest BDD size:"):
                    try:
                        best_bdd_nodes = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("Variable ordering:"):
                    raw_order = line.split(":", 1)[1].strip()
                    try:
                        best_variable_order = list(ast.literal_eval(raw_order))
                    except Exception:
                        best_variable_order = None
                elif line.startswith("All algorithm results:"):
                    in_results = True
                elif in_results:
                    m_success = success_re.match(line)
                    if m_success:
                        algo_name, qc, bdd = m_success.groups()
                        all_results[algo_name] = {
                            "circuit_name": best_algo_file.parent.name.replace("_BDD_all", ""),
                            "algorithm": algo_name,
                            "success": True,
                            "quantum_cost": int(qc),
                            "bdd_nodes": int(bdd),
                            "variable_order": None,
                        }
                        continue
                    m_failed = failed_re.match(line)
                    if m_failed:
                        algo_name, error = m_failed.groups()
                        all_results[algo_name] = {
                            "circuit_name": best_algo_file.parent.name.replace("_BDD_all", ""),
                            "algorithm": algo_name,
                            "success": False,
                            "error": error,
                            "quantum_cost": None,
                            "bdd_nodes": None,
                            "variable_order": None,
                        }
    except Exception:
        return None

    if best_algorithm is None and not all_results:
        return None

    return {
        "best_algorithm": best_algorithm,
        "best_quantum_cost": best_quantum_cost,
        "best_bdd_nodes": best_bdd_nodes,
        "best_variable_order": best_variable_order,
        "all_results": all_results,
    }


def _ordered_algorithm_names(results: Dict[str, Dict]) -> List[str]:
    ordered = [name for name in DEFAULT_ALGORITHMS if name in results]
    remaining = [name for name in results.keys() if name not in ordered]
    return ordered + sorted(remaining)


def _write_best_algorithm_file(
    circuit_bdd_dir: Path,
    results: Dict[str, Dict],
    best_result: Optional[Dict],
    best_variable_order: Optional[List[int]] = None,
) -> None:
    best_algo_file = circuit_bdd_dir / "best_algorithm.txt"

    with open(best_algo_file, "w") as f:
        if best_result is None:
            f.write("No valid algorithms found\n")
            f.write("\nAll algorithm results:\n")
            for algo_name in _ordered_algorithm_names(results):
                r = results[algo_name]
                if r.get("success"):
                    f.write(
                        f"  {algo_name}: QC={r['quantum_cost']}, BDD={r['bdd_nodes']}\n"
                    )
                else:
                    f.write(
                        f"  {algo_name}: FAILED ({r.get('error', 'unknown')})\n"
                    )
            return

        order = best_result.get("variable_order") or best_variable_order or []
        f.write(f"Best algorithm: {best_result['algorithm']}\n")
        f.write(f"Smallest quantum cost: {best_result['quantum_cost']}\n")
        f.write(f"Smallest BDD size: {best_result['bdd_nodes']}\n")
        f.write(f"Variable ordering: {order}\n")
        f.write("\nAll algorithm results:\n")
        for algo_name in _ordered_algorithm_names(results):
            r = results[algo_name]
            if r.get("success"):
                f.write(
                    f"  {algo_name}: QC={r['quantum_cost']}, BDD={r['bdd_nodes']}\n"
                )
            else:
                f.write(f"  {algo_name}: FAILED ({r.get('error', 'unknown')})\n")


def _run_cudd_algorithm_direct(
    blif_path: Path,
    algorithm_name: str,
    algorithm_id: int,
    timeout_sec: Optional[int] = None,
) -> Tuple[Dict, str]:
    """
    Run a CUDD reordering algorithm directly and compute QC in one pass.

    This path is intentionally disabled by default because direct synthesis can
    include non-ordering manager state that is not replayable from the original
    circuit labels.
    """
    circuit_name = blif_path.stem
    start_time = time.time()

    result = {
        "circuit_name": circuit_name,
        "algorithm": algorithm_name,
        "algorithm_id": algorithm_id,
        "success": False,
        "bdd_nodes": None,
        "quantum_cost": None,
        "variable_order": None,
        "time_total": 0.0,
    }

    full_output_lines = []
    effective_timeout = _normalize_timeout(timeout_sec)

    try:
        direct_cmd = (
            f"hdbs --pla {blif_path} "
            f"--reordering {algorithm_id} "
            f"--structure; ps -c"
        )
        proc = _run(direct_cmd, timeout_sec=effective_timeout)

        if proc.returncode != 0:
            result["error"] = f"direct run failed (rc={proc.returncode})"
            full_output_lines.append(f"ERROR: {result['error']}")
            full_output_lines.append(proc.stderr[:500])
            result["time_total"] = time.time() - start_time
            return result, "\n".join(full_output_lines)

        full_output_lines.append(proc.stdout)
        data = _parse_hdbs(proc.stdout)
        result["bdd_nodes"] = data.get("shared_nodes")
        result["variable_order"] = data.get("variable_order")
        result["quantum_cost"] = data.get("quantum_cost")
        result["gates"] = data.get("gates")
        result["t_count"] = data.get("t_count")
        result["lines"] = data.get("lines")
        result["logic_qubits"] = data.get("logic_qubits")
        result["success"] = (
            result["bdd_nodes"] is not None and result["quantum_cost"] is not None
        )

    except subprocess.TimeoutExpired:
        timeout_label = "disabled" if effective_timeout is None else f"{effective_timeout}s"
        result["error"] = f"Timeout ({timeout_label})"
        full_output_lines.append(f"ERROR: {result['error']}")
    except Exception as exc:
        result["error"] = str(exc)
        full_output_lines.append(f"ERROR: {result['error']}")

    result["time_total"] = time.time() - start_time
    return result, "\n".join(full_output_lines)


def run_cudd_algorithm(
    blif_path: Path,
    algorithm_name: str,
    algorithm_id: int,
    timeout_sec: Optional[int] = None,
) -> Tuple[Dict, str]:
    """
    Run a CUDD reordering algorithm and return results + full output.

    Returns:
        Tuple of (result_dict, full_stdout_for_output_file)
    """
    if algorithm_name in DIRECT_QC_ALGORITHMS:
        return _run_cudd_algorithm_direct(blif_path, algorithm_name, algorithm_id, timeout_sec)

    circuit_name = blif_path.stem
    start_time = time.time()

    result = {
        "circuit_name": circuit_name,
        "algorithm": algorithm_name,
        "algorithm_id": algorithm_id,
        "success": False,
        "bdd_nodes": None,
        "quantum_cost": None,
        "variable_order": None,
        "time_total": 0.0,
    }

    full_output_lines = []
    effective_timeout = _normalize_timeout(timeout_sec)

    try:
        # Stage 1: Build BDD with CUDD reordering
        reorder_cmd = (
            f"hdbs --pla {blif_path} "
            f"--reordering {algorithm_id} "
            f"--no-synthesis --structure"
        )
        proc1 = _run(reorder_cmd, timeout_sec=effective_timeout)

        if proc1.returncode != 0:
            result["error"] = f"reorder failed (rc={proc1.returncode})"
            full_output_lines.append(f"ERROR: {result['error']}")
            full_output_lines.append(proc1.stderr[:500])
            result["time_total"] = time.time() - start_time
            return result, "\n".join(full_output_lines)

        full_output_lines.append(proc1.stdout)

        data1 = _parse_hdbs(proc1.stdout)
        result["bdd_nodes"] = data1.get("shared_nodes")
        result["variable_order"] = data1.get("variable_order")

        # Stage 2: Compute quantum cost
        if result["variable_order"]:
            if effective_timeout is None:
                remaining = None
            else:
                remaining = max(1, effective_timeout - int(time.time() - start_time))
            ordering_str = ",".join(str(i) for i in result["variable_order"])
            synth_cmd = f"hdbs --pla {blif_path} --ordering {ordering_str}; ps -c"
            proc2 = _run(synth_cmd, timeout_sec=remaining)

            if proc2.returncode != 0:
                result["error"] = f"synthesis failed (rc={proc2.returncode})"
                full_output_lines.append(f"\nSynthesis ERROR: {result['error']}")
            else:
                full_output_lines.append("\n--- Synthesis Output ---\n")
                full_output_lines.append(proc2.stdout)

                data2 = _parse_hdbs(proc2.stdout)
                result["quantum_cost"] = data2.get("quantum_cost")
                result["gates"] = data2.get("gates")
                result["t_count"] = data2.get("t_count")
                result["lines"] = data2.get("lines")
                result["logic_qubits"] = data2.get("logic_qubits")
                result["success"] = True

    except subprocess.TimeoutExpired:
        timeout_label = "disabled" if effective_timeout is None else f"{effective_timeout}s"
        result["error"] = f"Timeout ({timeout_label})"
        full_output_lines.append(f"ERROR: {result['error']}")
    except Exception as exc:
        result["error"] = str(exc)
        full_output_lines.append(f"ERROR: {result['error']}")

    result["time_total"] = time.time() - start_time
    return result, "\n".join(full_output_lines)


def _choose_best_result(results: Dict[str, Dict]) -> Optional[Dict]:
    successful = [
        results[name]
        for name in _ordered_algorithm_names(results)
        if results[name].get("success") and results[name].get("quantum_cost") is not None
    ]
    if not successful:
        return None
    return min(successful, key=lambda r: r["quantum_cost"])


def _process_circuit_from_scratch(
    blif_path: Path,
    algorithms: List[str],
    output_dir: Path,
    timeout_sec: Optional[int] = None,
) -> Dict:
    circuit_name = blif_path.stem
    circuit_bdd_dir = output_dir / f"{circuit_name}_BDD_all"
    circuit_bdd_dir.mkdir(parents=True, exist_ok=True)

    output_blif = output_dir / f"{circuit_name}.blif"
    if not output_blif.exists():
        try:
            output_blif.symlink_to(blif_path)
        except FileExistsError:
            pass

    all_results: Dict[str, Dict] = {}
    for algo_name in algorithms:
        algo_id = CUDD_ALGORITHMS[algo_name]
        result, full_output = run_cudd_algorithm(
            blif_path, algo_name, algo_id, timeout_sec
        )
        all_results[algo_name] = result
        output_file = circuit_bdd_dir / f"{algo_name}_output.txt"
        with open(output_file, "w") as f:
            f.write(full_output)

    best = _choose_best_result(all_results)
    _write_best_algorithm_file(circuit_bdd_dir, all_results, best)

    if best is not None:
        return {
            "circuit_name": circuit_name,
            "success": True,
            "best_algorithm": best["algorithm"],
            "best_quantum_cost": best["quantum_cost"],
            "best_bdd_nodes": best["bdd_nodes"],
            "all_results": list(all_results.values()),
        }

    return {
        "circuit_name": circuit_name,
        "success": False,
        "error": "No valid algorithms found",
        "all_results": list(all_results.values()),
    }


def _process_circuit_refresh(
    blif_path: Path,
    algorithms: List[str],
    output_dir: Path,
    timeout_sec: Optional[int] = None,
) -> Dict:
    circuit_name = blif_path.stem
    circuit_bdd_dir = output_dir / f"{circuit_name}_BDD_all"
    circuit_bdd_dir.mkdir(parents=True, exist_ok=True)

    output_blif = output_dir / f"{circuit_name}.blif"
    if not output_blif.exists():
        try:
            output_blif.symlink_to(blif_path)
        except FileExistsError:
            pass

    best_algo_file = circuit_bdd_dir / "best_algorithm.txt"
    existing = _parse_best_algorithm_file(best_algo_file)
    all_results: Dict[str, Dict] = {}
    best_variable_order = None

    if existing is not None:
        all_results.update(existing["all_results"])
        best_variable_order = existing.get("best_variable_order")

    for algo_name in algorithms:
        algo_id = CUDD_ALGORITHMS[algo_name]
        result, full_output = run_cudd_algorithm(
            blif_path, algo_name, algo_id, timeout_sec
        )
        all_results[algo_name] = result
        output_file = circuit_bdd_dir / f"{algo_name}_output.txt"
        with open(output_file, "w") as f:
            f.write(full_output)

    best = _choose_best_result(all_results)
    preserved_best_order = None
    if (
        best is not None
        and existing is not None
        and best.get("algorithm") == existing.get("best_algorithm")
    ):
        preserved_best_order = best_variable_order

    _write_best_algorithm_file(
        circuit_bdd_dir,
        all_results,
        best,
        best_variable_order=preserved_best_order,
    )

    if best is not None:
        return {
            "circuit_name": circuit_name,
            "success": True,
            "best_algorithm": best["algorithm"],
            "best_quantum_cost": best["quantum_cost"],
            "best_bdd_nodes": best["bdd_nodes"],
            "all_results": list(all_results.values()),
        }

    return {
        "circuit_name": circuit_name,
        "success": False,
        "error": "No valid algorithms found",
        "all_results": list(all_results.values()),
    }


def process_circuit(
    blif_path: Path,
    algorithms: List[str],
    output_dir: Path,
    timeout_sec: Optional[int] = None,
    refresh_existing: bool = False,
) -> Dict:
    """Process a single circuit: run all algorithms and save results."""
    if refresh_existing:
        return _process_circuit_refresh(blif_path, algorithms, output_dir, timeout_sec)
    return _process_circuit_from_scratch(blif_path, algorithms, output_dir, timeout_sec)


def load_instances_from_file(instances_file: Path) -> List[Path]:
    """Load instance list from a cache file."""
    instances = []
    with open(instances_file, 'r') as f:
        for line in f:
            name = line.strip()
            if name:
                blif_path = SOURCE_TRAIN_DIR / name
                if blif_path.exists():
                    instances.append(blif_path)
                else:
                    print(f"[WARNING] Instance not found: {blif_path}")
    return instances


def sample_instances(train_size: int, val_size: int, max_gates: int = 1500) -> Tuple[List[Path], List[Path]]:
    """Sample train and val instances using data_utils.py logic."""
    import sys
    sys.path.insert(0, str(SCRIPT_DIR.parents[1]))  # bdd_ordering/
    from data_utils import sample_train_val_instances

    train_instances, val_instances = sample_train_val_instances(
        train_size=train_size,
        val_size=val_size,
        dataset_dir=str(DATASET_DIR),
        max_gates=max_gates
    )

    # data_utils saves cache files to dataset/ — remove them since build_qc_dataset
    # saves the authoritative cache to use4train/ in main()
    for stale in [
        DATASET_DIR / f"train_{train_size}.txt",
        DATASET_DIR / f"val_{val_size}.txt",
    ]:
        if stale.exists():
            stale.unlink()

    return [Path(p) for p in train_instances], [Path(p) for p in val_instances]


def main():
    parser = argparse.ArgumentParser(
        description="Build quantum cost dataset for QuantumEvo training."
    )
    parser.add_argument(
        "--train-size", type=int, default=None,
        help="Number of training instances to sample"
    )
    parser.add_argument(
        "--val-size", type=int, default=None,
        help="Number of validation instances to sample"
    )
    parser.add_argument(
        "--max-gates", type=int, default=1500,
        help="Maximum number of gates for filtering (default: 1500)"
    )
    parser.add_argument(
        "--instances-file", type=Path, default=None,
        help="Load instances from a cache file (e.g., dataset/train_75.txt)"
    )
    parser.add_argument(
        "--algorithms", nargs="+", default=DEFAULT_ALGORITHMS,
        choices=list(CUDD_ALGORITHMS.keys()),
        help=f"CUDD algorithms to run (default: {DEFAULT_ALGORITHMS})"
    )
    parser.add_argument(
        "--timeout", type=int, default=-1,
        help="Timeout per algorithm per circuit in seconds (default: -1, no timeout)"
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel workers (default: 1)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit number of circuits to process"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip circuits that already have best_algorithm.txt"
    )
    parser.add_argument(
        "--refresh-existing", action="store_true",
        help="Re-evaluate selected algorithms and merge them into existing results"
    )
    args = parser.parse_args()

    # Determine instances to process
    if args.instances_file:
        print(f"[*] Loading instances from: {args.instances_file}")
        instances = load_instances_from_file(args.instances_file)
        mode = "custom"
    elif args.train_size is not None:
        val_size = args.val_size or 0
        print(f"[*] Sampling {args.train_size} train + {val_size} val instances (max_gates={args.max_gates})")
        train_instances, val_instances = sample_instances(args.train_size, val_size, args.max_gates)
        instances = train_instances + val_instances
        mode = f"train{args.train_size}_val{val_size}"
    else:
        parser.error("Either --train-size or --instances-file must be specified")

    if args.limit:
        instances = instances[:args.limit]

    # Filter already processed if resuming full builds.
    # Refresh mode intentionally revisits existing circuits.
    if args.resume and not args.refresh_existing:
        original_count = len(instances)
        instances = [
            p for p in instances
            if not (args.output_dir / f"{p.stem}_BDD_all" / "best_algorithm.txt").exists()
        ]
        print(f"[*] Resume mode: {original_count - len(instances)} already processed, {len(instances)} remaining")

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[*] Configuration:")
    print(f"    Instances  : {len(instances)}")
    print(f"    Algorithms : {args.algorithms}")
    print(f"    Timeout    : {args.timeout}s per algorithm")
    print(f"    Workers    : {args.workers}")
    print(f"    Output     : {args.output_dir}")
    print()

    results = []
    success_count = 0
    fail_count = 0

    if args.workers > 1:
        # Parallel execution
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_circuit,
                    blif_path,
                    args.algorithms,
                    args.output_dir,
                    args.timeout,
                    args.refresh_existing,
                ): blif_path
                for blif_path in instances
            }

            for idx, future in enumerate(as_completed(futures), 1):
                blif_path = futures[future]
                try:
                    result = future.result()
                    results.append(result)

                    if result.get("success"):
                        success_count += 1
                        print(f"[{idx:3d}/{len(instances)}] {result['circuit_name']}: "
                              f"Best={result['best_algorithm']} QC={result['best_quantum_cost']} "
                              f"BDD={result['best_bdd_nodes']}")
                    else:
                        fail_count += 1
                        print(f"[{idx:3d}/{len(instances)}] {result['circuit_name']}: FAILED")

                except Exception as exc:
                    fail_count += 1
                    print(f"[{idx:3d}/{len(instances)}] {blif_path.stem}: ERROR {exc}")
    else:
        # Sequential execution
        for idx, blif_path in enumerate(instances, 1):
            print(f"[{idx:3d}/{len(instances)}] {blif_path.stem} ... ", end="", flush=True)

            result = process_circuit(
                blif_path,
                args.algorithms,
                args.output_dir,
                args.timeout,
                args.refresh_existing,
            )
            results.append(result)

            if result.get("success"):
                success_count += 1
                print(f"Best={result['best_algorithm']} QC={result['best_quantum_cost']} "
                      f"BDD={result['best_bdd_nodes']}")
            else:
                fail_count += 1
                print("FAILED")

    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"Total circuits: {len(instances)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {fail_count}")

    # Algorithm win statistics
    if results:
        algo_wins = {}
        for r in results:
            if r.get("success"):
                algo = r["best_algorithm"]
                algo_wins[algo] = algo_wins.get(algo, 0) + 1

        print(f"\nBest algorithm distribution (by quantum cost):")
        for algo, wins in sorted(algo_wins.items(), key=lambda x: -x[1]):
            print(f"  {algo}: {wins} wins ({wins/success_count*100:.1f}%)")

    # Save cache file for QuantumEvo
    if args.train_size:
        train_cache = args.output_dir.parent / f"train_{args.train_size}.txt"
        val_cache = args.output_dir.parent / f"val_{args.val_size or 0}.txt"

        # Only save if we processed all instances (not resumed partially)
        if not args.resume or len(instances) == args.train_size + (args.val_size or 0):
            with open(train_cache, "w") as f:
                for inst in instances[:args.train_size]:
                    f.write(f"{inst.stem}.blif\n")

            if args.val_size:
                with open(val_cache, "w") as f:
                    for inst in instances[args.train_size:]:
                        f.write(f"{inst.stem}.blif\n")

            print(f"\n[*] Cache files saved:")
            print(f"    {train_cache}")
            if args.val_size:
                print(f"    {val_cache}")

    # Save summary JSON
    summary_file = args.output_dir.parent / "build_summary.json"
    with open(summary_file, "w") as f:
        json.dump({
            "total": len(instances),
            "success": success_count,
            "failed": fail_count,
            "algorithms": args.algorithms,
            "results": results,
        }, f, indent=2)

    print(f"\n[*] Summary saved to: {summary_file}")
    print(f"[*] Dataset ready at: {args.output_dir}")


if __name__ == "__main__":
    main()
