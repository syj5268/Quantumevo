"""
main.py  –  QuantumEvo entry point for C-based BDD ordering evolution.

Usage:
  cd quantumevo/
  python main.py problem=bdd_ordering
"""

import hydra
import logging
import os
from pathlib import Path
import subprocess
import hashlib
from utils.utils import init_client, print_hyperlink

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logging.warning("wandb not installed. Install with 'pip install wandb' to enable logging.")


ROOT_DIR = os.getcwd()
logging.basicConfig(level=logging.INFO)


@hydra.main(version_base=None, config_path="cfg", config_name="config")
def main(cfg):
    workspace_dir = Path.cwd()
    logging.info(f"Workspace: {print_hyperlink(workspace_dir)}")
    logging.info(f"Project Root: {print_hyperlink(ROOT_DIR)}")
    logging.info(f"Using LLM: {cfg.get('model', cfg.llm_client.model)}")
    logging.info(f"Using Algorithm: {cfg.algorithm}")

    # Initialize wandb if enabled
    wandb_run = None
    if cfg.get('wandb', {}).get('enabled', False):
        if WANDB_AVAILABLE:
            wandb_config = {
                'algorithm': cfg.algorithm,
                'problem': cfg.problem.problem_name,
                'eval_mode': getattr(cfg.problem, 'eval_mode', 'cpp'),
                'problem_size': cfg.problem.problem_size,
                'model': cfg.get('model', cfg.llm_client.model),
                'max_fe': cfg.max_fe,
                'pop_size': cfg.pop_size,
                'init_pop_size': cfg.init_pop_size,
                'mutation_rate': cfg.mutation_rate,
                'timeout': cfg.timeout,
            }
            run_name = cfg.wandb.get('name') or workspace_dir.name
            wandb_run = wandb.init(
                project=cfg.wandb.get('project', 'quantumevo'),
                entity=cfg.wandb.get('entity'),
                name=run_name,
                tags=cfg.wandb.get('tags', []),
                notes=cfg.wandb.get('notes'),
                config=wandb_config,
            )
            logging.info(f"Weights & Biases logging enabled. Run: {wandb_run.name}")
        else:
            logging.warning("wandb is not installed. Skipping wandb logging.")

    client = init_client(cfg)
    long_ref_llm    = hydra.utils.instantiate(cfg.llm_long_ref)  if cfg.get("llm_long_ref")  else None
    short_ref_llm   = hydra.utils.instantiate(cfg.llm_short_ref) if cfg.get("llm_short_ref") else None
    crossover_llm   = hydra.utils.instantiate(cfg.llm_crossover) if cfg.get("llm_crossover") else None
    mutation_llm    = hydra.utils.instantiate(cfg.llm_mutation)  if cfg.get("llm_mutation")  else None

    from framework import QuantumEvo as LHH

    lhh = LHH(cfg, ROOT_DIR, client,
                  long_reflector_llm=long_ref_llm,
                  short_reflector_llm=short_ref_llm,
                  crossover_llm=crossover_llm,
                  mutation_llm=mutation_llm,
                  wandb_run=wandb_run)

    best_code_overall, best_code_path_overall = lhh.evolve()
    logging.info(f"Best Code Overall:\n{best_code_overall}")

    # best_code_path_overall ends in .c for cpp mode
    best_path = best_code_path_overall.replace(".c", ".txt").replace("code", "response")
    logging.info(f"Best Code Path Overall: {print_hyperlink(best_path, best_code_path_overall)}")

    # ── Write best evolved C code to gpt_cuddFunc.c ───────────────────────────
    problem_name = cfg.problem.problem_name
    gpt_c_path = f"{ROOT_DIR}/{problem_name}/gpt_cuddFunc.c"
    with open(gpt_c_path, 'w') as f:
        f.write(best_code_overall + '\n')
    logging.info(f"Best C code written to {gpt_c_path}")

    # ── Validation run ────────────────────────────────────────────────────────
    val_problem_size = cfg.problem.get('val_problem_size', cfg.problem.get('problem_size', 20))
    val_script = f"{ROOT_DIR}/{problem_name}/eval.py"

    base_env = os.environ.copy()
    if hasattr(cfg.problem, 'bdd_metric'):
        base_env['BDD_METRIC'] = str(cfg.problem.bdd_metric)
    if hasattr(cfg.problem, 'bdd_num_workers'):
        base_env['BDD_NUM_WORKERS'] = str(cfg.problem.bdd_num_workers)
    if hasattr(cfg.problem, 'bdd_dataset'):
        base_env['BDD_DATASET'] = str(cfg.problem.bdd_dataset)
    def _code_hash(code: str) -> str:
        return hashlib.sha1((code or "").strip().encode("utf-8")).hexdigest()

    validation_candidates = [
        {
            "label": "best_obj",
            "code": best_code_overall,
            "src_path": gpt_c_path,
            "stdout_file": "best_code_overall_val_stdout.txt",
            "obj": lhh.best_obj_overall,
            "negative_ratio": (
                lhh.best_individual_overall.get("negative_ratio")
                or lhh.best_individual_overall.get("final_negative_ratio")
                if lhh.best_individual_overall else None
            ),
        }
    ]

    seen_validation_hashes = set()
    for candidate in validation_candidates:
        code_hash = _code_hash(candidate["code"])
        if code_hash in seen_validation_hashes:
            logging.info(
                "Skipping validation for %s because it is identical to an earlier validation candidate.",
                candidate["label"],
            )
            continue
        seen_validation_hashes.add(code_hash)

        env = base_env.copy()
        env['BDD_GPT_FUNC_PATH'] = str(candidate["src_path"])
        logging.info(
            "Running validation (%s): %s on %s instances; train_obj=%s, negative_ratio=%s",
            candidate["label"],
            print_hyperlink(val_script),
            val_problem_size,
            candidate.get("obj"),
            candidate.get("negative_ratio"),
        )
        with open(candidate["stdout_file"], 'w') as stdout:
            subprocess.run(
                ["python", val_script, str(val_problem_size), ROOT_DIR, "val"],
                stdout=stdout, env=env,
            )

        logging.info(
            "Validation finished (%s). Results: %s",
            candidate["label"],
            print_hyperlink(candidate["stdout_file"]),
        )
        with open(candidate["stdout_file"], 'r') as f:
            for line in f.readlines():
                logging.info("[%s] %s", candidate["label"], line.strip())

    if wandb_run is not None:
        wandb.finish()
        logging.info("Weights & Biases run finished.")


if __name__ == "__main__":
    main()
