"""compare_results.py

Evaluate a LLM-generated cuddFunc.c on the revlib_pla / lgsync91 datasets,
then compare the resulting Quantum Costs against CUDD baseline results.

Usage examples
--------------
# Evaluate the default candidate and compare:
python compare_results.py \
  --c-file gpt_cuddFunc_hga.c \
  --dataset paper148 \
  --best-of 3
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROBLEM_DIR  = SCRIPT_DIR.parent
PROJECT_ROOT = PROBLEM_DIR.parent.parent   # QuantumEvo/quantumevo/

RESULTS_DIR  = SCRIPT_DIR / "results"
REVKIT_DIR   = PROJECT_ROOT / "cirkit" / "build" / "programs"
REVKIT_PATH  = REVKIT_DIR / "revkit"
BUILD_SCRIPT = PROBLEM_DIR / "build_evolved.sh"
CUDD_FUNC_C  = PROJECT_ROOT / "cirkit" / "lib" / "cudd" / "cudd" / "cuddFunc.c"
DATASET_BASE = PROBLEM_DIR / "dataset" / "use4eval"

CUDD_REORDER_ID = 22   # the evolved reordering algorithm slot

DATASETS: Dict[str, List[str]] = {
    "revlib_pla": ["revlib_pla_blif"],
    "lgsync91": ["lgsync91_iscas85_blif"],
    "paper148": ["revlib_pla_blif", "lgsync91_iscas85_blif"],
}

# Columns in table6_new/table7_new: even indices are QC, odd are time
NEW_QC_INDICES   = [0, 2, 4, 6, 8]
NEW_TIME_INDICES = [1, 3, 5, 7, 9]
NEW_QC_LABELS    = ["BDD2Seq(B*)", "BDD2Seq(E*)", "SIFT", "SYMM_SIFT", "GROUP_SIFT"]

# Columns in table6b_new/table7b_new:
# GA 3-seed min/max/avg, GA 5-seed min/max/avg, SA 3-seed min/max/avg,
# SA 5-seed min/max/avg.  Use 5-seed Min as the best value.
GA_BEST_QC_INDEX = 3
SA_BEST_QC_INDEX = 9
QC_LABELS        = NEW_QC_LABELS + ["GA", "SA"]

# ANNEAL column is index 14 in table6a/table7a (appended after LINEAR)
ANNEAL_QC_INDEX   = 14
ANNEAL_TIME_INDEX = 15
ANNEAL_LABEL      = "ANNEAL"


# ── C-code extraction ─────────────────────────────────────────────────────────

def extract_c_code(response_path: Path) -> str:
    """Strip markdown fences and return raw C code."""
    text = response_path.read_text()
    # Try ```c ... ``` block first
    m = re.search(r"```(?:c|cpp|C)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    # Fall back: return everything (might already be raw C)
    return text


# ── Build ─────────────────────────────────────────────────────────────────────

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


def build_evolved(c_code: str) -> bool:
    """Write c_code to cuddFunc.c and rebuild the CUDD shared library."""
    backup = CUDD_FUNC_C.with_suffix(".c.bak")
    shutil.copy2(CUDD_FUNC_C, backup)
    try:
        c_code, added_hooks = _ensure_func_hooks(c_code)
        if added_hooks:
            print(f"Added missing func hooks: {', '.join(added_hooks)}")
        CUDD_FUNC_C.write_text(c_code)
        result = subprocess.run(
            ["bash", str(BUILD_SCRIPT), "--stage2-only"],
            capture_output=True, text=True,
            cwd=str(PROBLEM_DIR),
        )
        if result.returncode != 0:
            print("[ERROR] Build failed:")
            print(result.stdout[-2000:])
            print(result.stderr[-1000:])
            return False
        return True
    except Exception as exc:
        print(f"[ERROR] Build exception: {exc}")
        return False


def restore_cudd_func(backup_path: Optional[Path] = None) -> None:
    backup = backup_path or CUDD_FUNC_C.with_suffix(".c.bak")
    if backup.exists():
        shutil.copy2(backup, CUDD_FUNC_C)
        subprocess.run(
            ["bash", str(BUILD_SCRIPT), "--stage2-only"],
            capture_output=True, cwd=str(PROBLEM_DIR),
        )


# ── RevKit helpers ────────────────────────────────────────────────────────────

def _revkit_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(REVKIT_DIR)
    return env


def _run(cmd: str, timeout_sec: Optional[int] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(REVKIT_PATH), "-c", cmd],
        capture_output=True, text=True,
        env=_revkit_env(),
        timeout=timeout_sec,
    )


def _parse_hdbs(stdout: str) -> Dict:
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


# ── Per-circuit evaluation ────────────────────────────────────────────────────

def run_circuit(
    blif_path: Path,
    seed: int,
    timeout_sec: int,
) -> Dict:
    """Run the evolved cuddFunc pipeline for one circuit."""
    circuit_name = blif_path.stem
    start_total  = time.time()

    result = {
        "circuit_name": circuit_name,
        "seed": seed,
        "success": False,
        "quantum_cost": None,
        "gates": None,
        "t_count": 0,
        "lines": 0,
        "bdd_nodes": 0,
        "logic_qubits": 0,
        "total_time": 0.0,
        "time_reorder": 0.0,
        "time_synthesis": 0.0,
    }

    try:
        ordering_prefix = ""

        # CUDD reorder with evolved cuddFunc (ID=22)
        t0 = time.time()
        remaining = timeout_sec
        stage2_cmd = (
            f"hdbs --pla {blif_path} "
            f"{ordering_prefix}"
            f"--reordering {CUDD_REORDER_ID} "
            f"--reorder-seed {seed} "
            f"--no-synthesis --structure"
        )
        proc2 = _run(stage2_cmd, timeout_sec=remaining)
        result["time_reorder"] = time.time() - t0

        if proc2.returncode != 0:
            result["error"] = f"stage2 failed (rc={proc2.returncode}): {proc2.stderr[:200]}"
            result["total_time"] = time.time() - start_total
            return result

        data2       = _parse_hdbs(proc2.stdout)
        final_order = data2.get("variable_order", [])
        if not final_order:
            result["error"] = "stage2 returned no variable order"
            result["total_time"] = time.time() - start_total
            return result

        final_ordering_str = ",".join(str(i) for i in final_order)

        # Synthesis
        t0        = time.time()
        elapsed   = result["time_reorder"]
        remaining = max(1, timeout_sec - int(elapsed))
        synth_cmd = f"hdbs --pla {blif_path} --ordering {final_ordering_str}; ps -c"
        proc3     = _run(synth_cmd, timeout_sec=remaining)
        result["time_synthesis"] = time.time() - t0

        if proc3.returncode != 0:
            result["error"] = f"synthesis failed (rc={proc3.returncode}): {proc3.stderr[:200]}"
            result["total_time"] = time.time() - start_total
            return result

        data3 = _parse_hdbs(proc3.stdout)
        result.update({
            "success":       True,
            "quantum_cost":  data3.get("quantum_cost"),
            "gates":         data3.get("gates"),
            "t_count":       data3.get("t_count", 0),
            "lines":         data3.get("lines", 0),
            "bdd_nodes":     data3.get("shared_nodes", 0),
            "logic_qubits":  data3.get("logic_qubits", 0),
        })

    except subprocess.TimeoutExpired:
        result["error"]        = f"Timeout ({timeout_sec}s)"
        result["quantum_cost"] = float("inf")

    except Exception as exc:
        result["error"] = str(exc)

    result["total_time"] = time.time() - start_total
    return result


def _aggregate_seeds(circuit_name: str, seed_results: List[Dict]) -> Dict:
    successful = [r for r in seed_results if r.get("success")]
    if successful:
        best = min(successful, key=lambda r: (r.get("quantum_cost") or float("inf"),
                                               r.get("bdd_nodes") or float("inf")))
        return {
            **best,
            "best_seed":    best["seed"],
            "total_time":   sum(r.get("total_time", 0) for r in seed_results),
            "all_seeds":    seed_results,
            "success_rate": len(successful) / len(seed_results),
        }
    return {
        "circuit_name": circuit_name,
        "success":      False,
        "error":        "All seeds failed",
        "total_time":   sum(r.get("total_time", 0) for r in seed_results),
        "all_seeds":    seed_results,
        "success_rate": 0.0,
    }


def run_circuit_best_of_n(
    blif_path: Path,
    seeds: List[int],
    budget_sec: int,
    independent_seed_timeout: bool = False,
) -> Dict:
    circuit_name  = blif_path.stem
    circuit_start = time.time()
    seed_results: List[Dict] = []

    for seed in seeds:
        if independent_seed_timeout:
            remaining = budget_sec
        else:
            elapsed   = time.time() - circuit_start
            remaining = budget_sec - elapsed
            if remaining <= 1:
                seed_results.append({
                    "circuit_name": circuit_name, "seed": seed, "success": False,
                    "error": f"Budget exhausted ({budget_sec}s)", "total_time": 0.0,
                    "time_reorder": 0.0, "time_synthesis": 0.0,
                })
                continue
        r = run_circuit(
            blif_path,
            seed=seed,
            timeout_sec=int(remaining),
        )
        seed_results.append(r)

    return _aggregate_seeds(circuit_name, seed_results)


# ── Dataset evaluation ────────────────────────────────────────────────────────

def evaluate_dataset(
    dataset: str,
    seeds: List[int],
    budget_sec: int,
    limit: Optional[int],
    exclude_stems: List[str],
    independent_seed_timeout: bool = False,
) -> List[Dict]:
    excluded   = set(exclude_stems)
    blif_files = []
    seen = set()
    for dataset_dir in DATASETS[dataset]:
        blif_dir = DATASET_BASE / dataset_dir
        for path in sorted(blif_dir.glob("*.blif")):
            if path.stem in excluded or path.stem in seen:
                continue
            blif_files.append(path)
            seen.add(path.stem)
    if limit is not None:
        blif_files = blif_files[:limit]

    results = []
    for idx, blif_path in enumerate(blif_files, 1):
        label = f"[{idx:3d}/{len(blif_files)}] {blif_path.stem}"
        print(f"{label} ... ", end="", flush=True)

        if len(seeds) > 1:
            r = run_circuit_best_of_n(
                blif_path,
                seeds=seeds,
                budget_sec=budget_sec,
                independent_seed_timeout=independent_seed_timeout,
            )
        else:
            r = run_circuit(
                blif_path,
                seed=seeds[0],
                timeout_sec=budget_sec,
            )

        results.append(r)
        if r.get("success"):
            print(f"QC={r['quantum_cost']}  t={r.get('total_time', 0):.2f}s")
        else:
            print(f"FAIL  {r.get('error', '')[:70]}")

    return results


# ── Table parsing ─────────────────────────────────────────────────────────────

def _parse_circuit_key(raw: str) -> str:
    return raw.replace(r"\_", "_").replace(".pla", "").replace(".blif", "")


def parse_tex_tables(table_dir: Path) -> Dict[str, Dict]:
    """Return {circuit_key: {label: qc, ...}} from table6_new/7_new + table6b_new/7b_new."""
    data: Dict[str, Dict] = {}

    # ── BDD2Seq + SIFT/SYMM/GROUP from table6_new.tex / table7_new.tex ──────
    for fname in ["table6_new.tex", "table7_new.tex"]:
        fpath = table_dir / fname
        if not fpath.exists():
            print(f"[WARN] {fpath} not found – skipping")
            continue
        with open(fpath) as f:
            for line in f:
                m = re.match(r"\s*\\texttt\{(.+?)\}\s*&(.+?)\\\\", line)
                if not m:
                    continue
                circuit_key = _parse_circuit_key(m.group(1))
                fields = [x.strip().strip("{}") for x in m.group(2).split("&")]
                if len(fields) < 9:
                    continue
                row: Dict = {}
                for qi, ti, label in zip(NEW_QC_INDICES, NEW_TIME_INDICES, NEW_QC_LABELS):
                    try:
                        row[label] = int(fields[qi])
                    except (ValueError, IndexError):
                        row[label] = None
                    try:
                        row[f"{label}_time"] = float(fields[ti])
                    except (ValueError, IndexError):
                        row[f"{label}_time"] = None
                data[circuit_key] = row
    print(f"Parsed {len(data)} circuits from table6_new/7_new.tex")

    # ── GA/SA best values from table6b_new.tex / table7b_new.tex ────────────
    ga_found = 0
    sa_found = 0
    for fname in ["table6b_new.tex", "table7b_new.tex"]:
        fpath = table_dir / fname
        if not fpath.exists():
            print(f"[WARN] {fpath} not found – GA/SA skipped for this part")
            continue
        with open(fpath) as f:
            for line in f:
                m = re.match(r"\s*\\texttt\{(.+?)\}\s*&(.+?)\\\\", line)
                if not m:
                    continue
                circuit_key = _parse_circuit_key(m.group(1))
                fields = [x.strip().strip("{}") for x in m.group(2).split("&")]
                try:
                    ga_qc = int(fields[GA_BEST_QC_INDEX])
                except (ValueError, IndexError):
                    ga_qc = None
                try:
                    sa_qc = int(fields[SA_BEST_QC_INDEX])
                except (ValueError, IndexError):
                    sa_qc = None
                if circuit_key in data:
                    data[circuit_key]["GA"] = ga_qc
                    data[circuit_key]["GA_time"] = None
                    data[circuit_key]["SA"] = sa_qc
                    data[circuit_key]["SA_time"] = None
                    if ga_qc is not None:
                        ga_found += 1
                    if sa_qc is not None:
                        sa_found += 1
    print(f"Loaded GA best results for {ga_found} circuits from table6b_new/7b_new.tex")
    print(f"Loaded SA best results for {sa_found} circuits from table6b_new/7b_new.tex")

    return data


# ── Comparison & report ───────────────────────────────────────────────────────

def save_csv(
    matched: List[Tuple],
    results_by_key: Dict[str, Dict],
    all_methods: List[str],
    csv_path: Path,
) -> None:
    """Write per-circuit comparison table to CSV including timing."""
    fieldnames = ["circuit", "ours_qc", "ours_time"]
    for m in all_methods:
        fieldnames += [f"{m}_qc", f"{m}_time"]
    fieldnames += ["best_baseline_qc", "delta", "ours_wins"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key, qc_ours, tex_row in sorted(matched, key=lambda x: x[0]):
            r = results_by_key.get(key, {})
            row: Dict = {
                "circuit":   key,
                "ours_qc":   qc_ours,
                "ours_time": round(r.get("total_time", 0.0), 4),
            }
            for method in all_methods:
                row[f"{method}_qc"]   = tex_row.get(method)
                row[f"{method}_time"] = tex_row.get(f"{method}_time")
            valid_qcs = [tex_row.get(m) for m in all_methods if tex_row.get(m) is not None]
            best_baseline = min(valid_qcs) if valid_qcs else None
            row["best_baseline_qc"] = best_baseline
            row["delta"]     = (qc_ours - best_baseline) if best_baseline is not None else None
            row["ours_wins"] = int(qc_ours < best_baseline) if best_baseline is not None else None
            writer.writerow(row)
    print(f"Saved CSV → {csv_path}")


def compare_and_report(
    results: List[Dict],
    tex_data: Dict[str, Dict],
    label: str,
    csv_path: Optional[Path] = None,
) -> None:
    successful = [r for r in results if r.get("success") and r.get("quantum_cost") is not None]
    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")
    print(f"Evaluated : {len(results)} circuits  |  Successful: {len(successful)}")

    # Normalise circuit names for tex lookup
    results_by_key: Dict[str, Dict] = {}
    matched = []
    for r in successful:
        key = r["circuit_name"].replace(".blif", "").replace(".pla", "")
        results_by_key[key] = r
        if key in tex_data:
            matched.append((key, r["quantum_cost"], tex_data[key]))

    if not matched:
        print("No circuits matched between results and tex tables.")
        return

    print(f"Matched with table : {len(matched)} circuits")

    # All methods to compare (baselines + ANNEAL if available)
    has_anneal = any(ANNEAL_LABEL in tex_row for _, _, tex_row in matched)
    all_methods = QC_LABELS + ([ANNEAL_LABEL] if has_anneal else [])

    # Win/Tie/Loss vs each method
    print(f"\n{'vs Method':<20} {'Wins':<8} {'Ties':<8} {'Losses':<8} {'Win%'}")
    print("-" * 55)
    for method in all_methods:
        wins = ties = losses = valid = 0
        for key, qc_ours, tex_row in matched:
            qc_ref = tex_row.get(method)
            if qc_ref is None:
                continue
            valid += 1
            if qc_ours < qc_ref:
                wins += 1
            elif qc_ours == qc_ref:
                ties += 1
            else:
                losses += 1
        if valid:
            print(f"{method:<20} {wins:<8} {ties:<8} {losses:<8} {wins/valid*100:.1f}%")

    # Total QC comparison
    print(f"\n{'Method':<22} {'Total QC':>12}  {'Ratio vs ours':>14}")
    print("-" * 52)
    our_total = sum(qc for _, qc, _ in matched)
    print(f"{'Ours':<22} {our_total:>12,}")
    for method in all_methods:
        total = 0
        n = 0
        for key, qc_ours, tex_row in matched:
            qc_ref = tex_row.get(method)
            if qc_ref is not None:
                total += qc_ref
                n += 1
        if n:
            print(f"{method:<22} {total:>12,}  {total/our_total:>14.4f}")

    # Per-circuit detail
    method_hdr = "".join(f" {method:>12}" for method in all_methods)
    print(f"\n{'Circuit':<35} {'Ours':>8}{method_hdr}")
    print("-" * (44 + 13 * len(all_methods)))
    for key, qc_ours, tex_row in sorted(matched, key=lambda x: x[0]):
        method_cols = "".join(f" {str(tex_row.get(method, '—')):>12}" for method in all_methods)
        qc_candidates = [tex_row.get(label) for label in all_methods]
        valid_qcs = [v for v in qc_candidates if v is not None]
        best_in_table = min(valid_qcs) if valid_qcs else None
        ours_is_best = best_in_table is not None and qc_ours < best_in_table
        marker = " ◀" if ours_is_best else ""
        print(f"{key:<35} {str(qc_ours):>8}{method_cols}{marker}")

    if csv_path is not None:
        save_csv(matched, results_by_key, all_methods, csv_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare a cuddFunc.c candidate.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--response", type=Path, default=None,
                     help="Path to a QuantumEvo response .txt containing C code")
    src.add_argument("--c-file", type=Path, default=None,
                     help="Path to a raw .c file to use directly")
    src.add_argument("--results", type=Path, default=None,
                     help="Path to an already-evaluated results JSON (skip evaluation)")

    parser.add_argument("--dataset", choices=list(DATASETS.keys()), default="revlib")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--best-of", type=int, default=1,
                        help="Run N seeds per circuit, keep best (default: 1)")
    parser.add_argument("--timeout", type=int, default=500,
                        help="Timeout per circuit in seconds (or total budget for best-of-N)")
    parser.add_argument("--independent-seed-timeout", action="store_true",
                        help="With --best-of N, apply --timeout to each seed instead of sharing it across all seeds")
    parser.add_argument("--limit",   type=int, default=None)
    parser.add_argument("--exclude-stems", nargs="*", default=[])
    parser.add_argument("--output",  type=Path, default=None,
                        help="Output JSON path for evaluation results")
    parser.add_argument("--csv",     type=Path, default=None,
                        help="Save per-circuit comparison table as CSV (auto-named if flag given without path)")
    parser.add_argument("--no-restore", action="store_true",
                        help="Do not restore the original cuddFunc.c after evaluation")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load / evaluate ──────────────────────────────────────────────────────
    results: List[Dict] = []

    if args.results:
        # Load pre-computed results
        print(f"Loading results from: {args.results}")
        with open(args.results) as f:
            results = json.load(f)
        label = args.results.stem

    else:
        # Extract C code
        if args.response:
            print(f"Extracting C code from: {args.response}")
            c_code = extract_c_code(args.response)
            label  = args.response.stem
        elif args.c_file:
            print(f"Using C file: {args.c_file}")
            c_code = args.c_file.read_text()
            label  = args.c_file.stem
        else:
            # Default: use gpt_cuddFunc_hga.c in the same directory
            default_response = (
                PROJECT_ROOT
                / "quantumevo/bdd_ordering/test"
                / "gpt_cuddFunc_hga.c"
            )
            print(f"No source specified – using default: {default_response}")
            c_code = extract_c_code(default_response)
            label  = "problem_iter14_response0"

        # Build
        print(f"\nBuilding cuddFunc.c ...")
        if not build_evolved(c_code):
            print("[FATAL] Build failed. Aborting.")
            sys.exit(1)
        print("Build succeeded.")

        # Evaluate
        seeds = list(range(args.seed, args.seed + max(args.best_of, 1)))
        mode  = f"best-of-{args.best_of}" if args.best_of > 1 else "single-seed"
        print(
            f"\nEvaluating on dataset={args.dataset}  mode={mode}  seeds={seeds}  "
            f"timeout={args.timeout}s  "
            f"independent_seed_timeout={args.independent_seed_timeout}"
        )
        results = evaluate_dataset(
            dataset=args.dataset,
            seeds=seeds,
            budget_sec=args.timeout,
            limit=args.limit,
            exclude_stems=args.exclude_stems or [],
            independent_seed_timeout=args.independent_seed_timeout,
        )

        # Restore original cuddFunc.c
        if not args.no_restore:
            print("\nRestoring original cuddFunc.c ...")
            restore_cudd_func()

        # Save results
        if args.output:
            out_path = args.output
        else:
            suffix = f"_best{args.best_of}" if args.best_of > 1 else "_single"
            out_path = RESULTS_DIR / f"eval_{label}_{args.dataset}{suffix}.json"

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved evaluation results → {out_path}")

    # ── Compare vs paper tables ──────────────────────────────────────────────
    tex_data = parse_tex_tables(SCRIPT_DIR)

    # Resolve CSV output path
    csv_out: Optional[Path] = None
    if args.csv is not None:
        csv_out = args.csv if str(args.csv) != "True" else RESULTS_DIR / f"compare_{label}_{args.dataset}.csv"
    elif hasattr(args, "results") and args.results:
        # Auto-generate CSV next to results JSON when loading pre-computed results
        csv_out = RESULTS_DIR / f"compare_{label}_{args.dataset}.csv"

    compare_and_report(results, tex_data, f"Comparison: {label} vs Paper Baselines ({args.dataset})", csv_path=csv_out)


if __name__ == "__main__":
    main()
