"""gen_revlib_pla_aug.py

Augment RevLib PLA BLIF circuits with three complementary strategies,
analogous to BDD2Seq2/src/data_aug/add_neg_gate.py for Verilog.

Three augmentation modes (combinable):
  input_neg   : negate k random input variables → f_new(x) = f_orig(x with xi flipped)
  output_comp : complement output bit of k random .names blocks → f_new = ~f on those outputs
  dc_expand   : randomly replace input bits with '-' in k rows → expand minterms to cubes

Each mode creates genuinely different Boolean functions with the same variable set,
producing different BDD variable-ordering problems.

Source : dataset/use4eval/revlib_pla_blif/   (95 circuits)
Output : dataset/revlib_pla_aug_blif/        (new folder, created here)

Naming convention:
    {stem}_in{k}_m{idx}.blif   ← input negation
    {stem}_oc{k}_m{idx}.blif   ← output complementation
    {stem}_dc{k}_m{idx}.blif   ← don't-care expansion

Usage
-----
    python gen_revlib_pla_aug.py [--mutations 5] [--seed 42]
"""

import argparse
import random
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR.parent
SRC_DIR    = DATASET_DIR / "use4eval" / "revlib_pla_blif"
OUT_DIR    = DATASET_DIR / "use4train" /"revlib_pla_aug_blif"


# ── BLIF parsing helpers ───────────────────────────────────────────────────────

def _parse_blif_inputs(lines: list[str]) -> list[str]:
    for line in lines:
        s = line.strip()
        if s.startswith(".inputs"):
            return s.split()[1:]
    return []


def _extract_names_blocks(lines: list[str]) -> list[tuple[int, int]]:
    """Return list of (start_idx, end_idx) for each .names block (exclusive end)."""
    blocks = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith(".names"):
            start = i
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("."):
                i += 1
            blocks.append((start, i))
        else:
            i += 1
    return blocks


def _get_table_rows(lines: list[str], start: int, end: int) -> list[int]:
    """Return line indices of truth-table rows in a .names block."""
    return [
        i for i in range(start + 1, end)
        if lines[i].strip() and not lines[i].strip().startswith("#")
        and len(lines[i].strip().split()) == 2
    ]


# ── Augmentation functions ────────────────────────────────────────────────────

def _input_negation(lines: list[str], inputs_to_negate: set[str]) -> list[str]:
    """Flip 0↔1 in selected input columns across all .names truth-table rows."""
    result: list[str] = []
    negate_positions: list[int] = []
    in_table = False

    for line in lines:
        s = line.strip()
        if s.startswith(".names"):
            support = s.split()[1:-1]
            negate_positions = [i for i, v in enumerate(support) if v in inputs_to_negate]
            in_table = True
            result.append(line)
        elif s.startswith(".") and in_table:
            in_table = False
            negate_positions = []
            result.append(line)
        elif in_table and s and not s.startswith("#"):
            parts = s.split()
            if len(parts) == 2:
                chars = list(parts[0])
                for pos in negate_positions:
                    if pos < len(chars):
                        if   chars[pos] == "0": chars[pos] = "1"
                        elif chars[pos] == "1": chars[pos] = "0"
                result.append("".join(chars) + " " + parts[1] + "\n")
            else:
                result.append(line)
        else:
            result.append(line)
    return result


def _output_complementation(lines: list[str], block_indices: list[int]) -> list[str]:
    """
    Flip the output bit (0↔1) in selected .names blocks.

    In BLIF, output=1 rows form the ON-set; output=0 rows form the OFF-set.
    Flipping creates the complement function: everything that was 1 becomes 0,
    and the implicit 0 outputs (unspecified) become 1.
    """
    flip_set = set(block_indices)
    blocks = _extract_names_blocks(lines)
    result = list(lines)

    for b_idx, (start, end) in enumerate(blocks):
        if b_idx not in flip_set:
            continue
        row_indices = _get_table_rows(lines, start, end)
        for ri in row_indices:
            parts = result[ri].strip().split()
            if len(parts) == 2:
                pat, out = parts
                new_out = "0" if out == "1" else "1"
                result[ri] = pat + " " + new_out + "\n"
    return result


def _dc_expansion(lines: list[str], rng: random.Random, k_rows: int) -> list[str]:
    """
    Randomly replace a definite bit (0 or 1) with '-' in k randomly chosen
    truth-table rows across all .names blocks.

    Each replacement merges two minterms into one cube, changing the function.
    """
    blocks = _extract_names_blocks(lines)
    all_rows: list[int] = []
    for start, end in blocks:
        all_rows.extend(_get_table_rows(lines, start, end))

    if not all_rows:
        return lines

    result = list(lines)
    chosen_rows = rng.sample(all_rows, min(k_rows, len(all_rows)))

    for ri in chosen_rows:
        parts = result[ri].strip().split()
        if len(parts) != 2:
            continue
        pat = list(parts[0])
        definite = [i for i, c in enumerate(pat) if c in "01"]
        if not definite:
            continue
        pos = rng.choice(definite)
        pat[pos] = "-"
        result[ri] = "".join(pat) + " " + parts[1] + "\n"

    return result


def _set_model_name(lines: list[str], new_name: str) -> list[str]:
    return [
        f".model {new_name}\n" if l.strip().startswith(".model") else l
        for l in lines
    ]


# ── Per-file augmentation ─────────────────────────────────────────────────────

def augment_file(
    blif_path: Path,
    out_dir: Path,
    mutations: int,
    rng: random.Random,
) -> int:
    raw   = blif_path.read_text()
    lines = raw.splitlines(keepends=True)
    inputs = _parse_blif_inputs(lines)
    blocks = _extract_names_blocks(lines)
    n_blocks = len(blocks)

    if not inputs:
        print(f"  [SKIP] no inputs found: {blif_path.name}")
        return 0

    stem  = blif_path.stem
    count = 0

    # ── 1. Input negation  (_in{k}_m{idx}) ───────────────────────────────────
    for k in range(1, min(6, len(inputs) + 1)):
        seen: set[frozenset] = set()
        for mut_idx in range(1, mutations + 1):
            for _ in range(50):
                chosen = frozenset(rng.sample(inputs, k))
                if chosen not in seen:
                    seen.add(chosen)
                    break
            new_name  = f"{stem}_in{k}_m{mut_idx}"
            new_lines = _input_negation(lines, set(chosen))
            new_lines = _set_model_name(new_lines, new_name)
            (out_dir / f"{new_name}.blif").write_text("".join(new_lines))
            count += 1

    # ── 2. Output complementation  (_oc{k}_m{idx}) ───────────────────────────
    if n_blocks > 0:
        for k in range(1, min(4, n_blocks + 1)):
            seen_oc: set[frozenset] = set()
            for mut_idx in range(1, mutations + 1):
                for _ in range(50):
                    chosen_b = frozenset(rng.sample(range(n_blocks), k))
                    if chosen_b not in seen_oc:
                        seen_oc.add(chosen_b)
                        break
                new_name  = f"{stem}_oc{k}_m{mut_idx}"
                new_lines = _output_complementation(lines, list(chosen_b))
                new_lines = _set_model_name(new_lines, new_name)
                (out_dir / f"{new_name}.blif").write_text("".join(new_lines))
                count += 1

    # ── 3. Don't-care expansion  (_dc{k}_m{idx}) ─────────────────────────────
    all_rows: list[int] = []
    for start, end in blocks:
        all_rows.extend(_get_table_rows(lines, start, end))

    if all_rows:
        for k in [1, 2, 3, 5]:
            for mut_idx in range(1, mutations + 1):
                new_name  = f"{stem}_dc{k}_m{mut_idx}"
                new_lines = _dc_expansion(lines, rng, k)
                new_lines = _set_model_name(new_lines, new_name)
                (out_dir / f"{new_name}.blif").write_text("".join(new_lines))
                count += 1

    return count


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Augment RevLib PLA BLIF circuits via input negation, "
                    "output complementation, and don't-care expansion."
    )
    parser.add_argument("--mutations", type=int, default=5,
                        help="Random mutations per (mode, k) combination (default: 5)")
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--src",  type=Path, default=SRC_DIR)
    parser.add_argument("--out",  type=Path, default=OUT_DIR)
    args = parser.parse_args()

    src_dir = args.src
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    blif_files = sorted(src_dir.glob("*.blif"))
    if not blif_files:
        print(f"[ERROR] No .blif files found in {src_dir}")
        return

    rng   = random.Random(args.seed)
    total = 0

    print(f"Source : {src_dir}  ({len(blif_files)} circuits)")
    print(f"Output : {out_dir}")
    print(f"Modes  : input_negation(k=1..5) + output_comp(k=1..3) + dc_expand(k=1,2,3,5)")
    print(f"Mutations per (mode,k): {args.mutations}")
    print()

    for blif_path in blif_files:
        n = augment_file(blif_path, out_dir, args.mutations, rng)
        print(f"  {blif_path.name:<40} → {n} augmented")
        total += n

    print(f"\nDone. Generated {total} augmented BLIF files in {out_dir}")


if __name__ == "__main__":
    main()
