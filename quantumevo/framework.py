from typing import Optional
import hashlib
import logging
import random
import re
import subprocess
import numpy as np
import os
from omegaconf import DictConfig

from utils.utils import *
from utils.llm_client.base import BaseClient

try:
    import wandb
except ImportError:
    wandb = None


class QuantumEvo:
    def __init__(
        self, 
        cfg: DictConfig, 
        root_dir: str, 
        generator_llm: BaseClient, 
        reflector_llm: Optional[BaseClient] = None,
        
        # Support setting different LLMs for each of the four operators: 
        # Short-term Reflection, Long-term Reflection, Crossover, Mutation
        short_reflector_llm: Optional[BaseClient] = None,
        long_reflector_llm: Optional[BaseClient] = None,
        crossover_llm: Optional[BaseClient] = None,
        mutation_llm: Optional[BaseClient] = None,
        wandb_run = None
    ) -> None:
        self.cfg = cfg
        self.generator_llm = generator_llm
        self.reflector_llm = reflector_llm or generator_llm

        self.short_reflector_llm = short_reflector_llm or self.reflector_llm
        self.long_reflector_llm = long_reflector_llm or self.reflector_llm
        self.crossover_llm = crossover_llm or generator_llm
        self.mutation_llm = mutation_llm or generator_llm

        self.root_dir = root_dir
        self.wandb_run = wandb_run
        
        self.mutation_rate = cfg.mutation_rate
        self.iteration = 0
        self.function_evals = 0
        self.elitist = None
        self.long_term_reflection_str = ""
        self.failure_feedback_str = ""
        self.best_obj_overall = None
        self.best_code_overall = None
        self.best_code_path_overall = None
        self.best_individual_overall: Optional[dict] = None
        self.best_negative_ratio_overall = None
        self.cpp_seen_hashes = set()
        self.nr_elitist: Optional[dict] = None  # individual with best negative_ratio ever seen
        self.family_archive: dict[str, dict] = {}
        self.seed_family_order: list[str] = []

        self.init_prompt()
        self.init_population()


    def _build_cpp_seed_prompt(self, seed_code: str) -> str:
        return self.seed_prompt_template.format(seed_func=seed_code.strip())

    def _normalize_cpp_code(self, code: Optional[str]) -> str:
        if not code:
            return ""
        code = re.sub(r'/\*.*?\*/', ' ', code, flags=re.DOTALL)
        code = re.sub(r'//.*?$', ' ', code, flags=re.MULTILINE)
        code = re.sub(r'\s+', ' ', code)
        return code.strip()

    def _hash_cpp_code(self, code: Optional[str]) -> Optional[str]:
        normalized = self._normalize_cpp_code(code)
        if not normalized:
            return None
        return hashlib.sha1(normalized.encode("utf-8")).hexdigest()

    # Patterns that will always cause a compile error in this CUDD environment.
    # Checked before spending ~1.6 s on a build that is guaranteed to fail.
    _CPP_FORBIDDEN_PATTERNS = [
        # Redefining IndexKey as an anonymous struct typedef
        (re.compile(r'}\s*IndexKey\s*;'), "Redefines 'IndexKey' (already in cuddInt.h)"),
        # Redefining Move as a struct typedef
        (re.compile(r'typedef\s+struct\s+\w*\s*\{[^}]*\}\s*Move\s*;', re.DOTALL),
         "Redefines 'Move' (already in cuddInt.h)"),
        (re.compile(r'typedef\s+struct\s+Move\b'), "Redefines 'Move' (already in cuddInt.h)"),
        # Defining ddMin as a macro (cuddInt.h already has it; redefine causes expansion disaster)
        (re.compile(r'#\s*define\s+ddMin\b'), "Redefines 'ddMin' macro (already in cuddInt.h)"),
        # Defining ddMin as a standalone function (macro expansion corrupts it)
        (re.compile(r'\bddMin\s*\(\s*\w+\s+\w+'), "Defines 'ddMin' function (clashes with cuddInt.h macro)"),
        # Redefining MIN / MAX macros (already in util.h)
        (re.compile(r'#\s*define\s+MIN\b'), "Redefines 'MIN' macro (already in util.h)"),
        (re.compile(r'#\s*define\s+MAX\b'), "Redefines 'MAX' macro (already in util.h)"),
        # Nested top-level reordering inside cuddFunc is a known hard crash.
        (re.compile(r'\bCudd_ReduceHeap\s*\('), "Calls Cudd_ReduceHeap inside cuddFunc (nested reordering crash)"),
        # Most common runtime segfault: passing adjacent levels in reverse order.
        (re.compile(r'cuddSwapInPlace\s*\([^,\n]+,\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\1\s*-\s*1\s*\)'),
         "Calls cuddSwapInPlace(level, level-1); pass the lower level first, e.g. (level-1, level)"),
    ]

    _CPP_RISK_PATTERNS = [
        (
            re.compile(r'cuddSwapInPlace\s*\([^,\n]+,\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\1\s*-\s*1\s*\)'),
            "Likely reversed adjacent swap: `cuddSwapInPlace(table, curLevel, curLevel - 1)` is wrong. Pass the lower level first: `cuddSwapInPlace(table, curLevel - 1, curLevel)`."
        ),
        (
            re.compile(r'ddUndoMoves\s*\([^;]+\);\s*\n\s*cuddDeallocMove\s*\([^,\n]+,\s*(up|down|moves|first|list)\s*\)', re.MULTILINE),
            "After `ddUndoMoves(...)`, do not free only the head with `cuddDeallocMove(...)`. Free the full original move list with a loop/helper such as `freeMoves(...)`."
        ),
        (
            re.compile(r'ddUndoMoves[^\n]*frees?\s+(up|down|moves|list|first)|frees?\s+(up|down|moves|list|first)[^\n]*ddUndoMoves', re.IGNORECASE),
            "`ddUndoMoves(...)` returns an inverse history but does not magically free the original move list for you. The original list still needs full list cleanup."
        ),
        (
            re.compile(r'freed inside the backward call|backward call.*free|dd(Sifting|LinearAndSifting)Backward[^\n]*free', re.IGNORECASE),
            "`ddSiftingBackward(...)` and `ddLinearAndSiftingBackward(...)` do not free the move list for you. The caller still owns the list and must clean it up."
        ),
    ]

    def _apply_cpp_prefilter(self, individual: dict, register_hash: bool = True) -> dict:
        if getattr(self, "eval_mode", "initial_only") != "cpp":
            return individual

        code = individual.get("code")
        code_hash = self._hash_cpp_code(code)
        individual["code_hash"] = code_hash

        if code_hash is None:
            individual["precheck_reason"] = "Empty C code"
            return individual

        if code_hash in self.cpp_seen_hashes:
            individual["precheck_reason"] = "Exact duplicate skipped"
            individual["is_duplicate"] = True
            return individual

        if register_hash:
            self.cpp_seen_hashes.add(code_hash)

        # Static pre-flight: catch known-bad patterns before paying 1.6 s for a build
        for pattern, reason in self._CPP_FORBIDDEN_PATTERNS:
            if pattern.search(code):
                individual["precheck_reason"] = f"Static precheck: {reason}"
                logging.info(
                    "Static precheck rejected individual (response_id=%s): %s",
                    individual.get("response_id"),
                    reason,
                )
                return individual

        return individual

    def _cleanup_cpp_temp_file(self, individual: dict) -> None:
        tmp_path = individual.pop("_tmp_c_path", None)
        if not tmp_path:
            return
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    def _extract_cpp_failure_reason(
        self,
        stdout_str: str,
        traceback_msg: str,
        returncode: Optional[int],
    ) -> Optional[str]:
        if "[FATAL] Build failed" in stdout_str or "[ERROR] build_evolved.sh failed" in stdout_str:
            capture = False
            error_lines = []
            for line in stdout_str.splitlines():
                if "[ERROR] build_evolved.sh failed" in line:
                    capture = True
                if capture:
                    error_lines.append(line)
            return "\n".join(error_lines[-40:]).strip() or "Build failed"

        if traceback_msg:
            return traceback_msg.strip()

        if returncode and returncode != 0:
            recent_lines = [line for line in stdout_str.splitlines() if line.strip()]
            return "\n".join(recent_lines[-40:]).strip() or f"Evaluation failed with exit code {returncode}"

        return None

    def _analyze_cpp_runtime_risks(self, code: Optional[str]) -> list[str]:
        if not code:
            return []
        hints = []
        for pattern, message in self._CPP_RISK_PATTERNS:
            if pattern.search(code):
                hints.append(message)
        return hints

    def _detect_algorithm_family(self, individual: dict) -> str:
        """Best-effort family label used only to diversify mutation parents."""
        seed_name = str(individual.get("seed_name") or "").lower()
        base_seed_name = str(individual.get("base_seed_name") or "").lower()
        code = self._normalize_cpp_code(individual.get("code") or "").lower()
        text = f"{seed_name} {base_seed_name} {code}"

        family_patterns = [
            ("ga", r"\b(geneticinfo|pmx|popsize)\b"),
            ("sa", r"\b(alpha|temp|annealing)\b"),
        ]
        for family, pattern in family_patterns:
            if re.search(pattern, text):
                return family
        return "sifting"

    def _family_for_seed(self, seed: dict) -> str:
        return self._detect_algorithm_family({
            "seed_name": seed.get("name"),
            "code": seed.get("code"),
        })

    def _seed_metadata(self, seed: dict) -> dict:
        family = self._family_for_seed(seed)
        return {
            "seed_name": seed.get("name"),
            "base_seed_name": seed.get("name"),
            "algorithm_family": family,
        }

    def _child_family_metadata(self, parent: Optional[dict]) -> dict:
        if not parent:
            return {}
        return {
            "base_seed_name": parent.get("base_seed_name") or parent.get("seed_name"),
            "parent_obj": parent.get("obj"),
        }

    def _crossover_family_metadata(self, code_dict: dict) -> dict:
        better_seed = code_dict.get("better_base_seed_name")
        worse_seed = code_dict.get("worse_base_seed_name")
        seeds = [s for s in (better_seed, worse_seed) if s]
        return {
            "base_seed_name": "+".join(sorted(set(seeds))) if seeds else None,
        }

    def _archive_candidate(self, individual: dict) -> bool:
        if not individual.get("exec_success"):
            return False
        obj = individual.get("obj")
        if obj is None or not np.isfinite(obj):
            return False
        # eval.py uses very large finite penalties for runtime failures.
        # Do not let those become family champions.
        if obj >= 1.0e7:
            return False
        return True

    def _update_family_archive(self, population: list[dict]) -> None:
        updated = []
        for ind in population:
            if not self._archive_candidate(ind):
                continue
            family = self._detect_algorithm_family(ind)
            ind["algorithm_family"] = family
            current = self.family_archive.get(family)
            if current is None or ind["obj"] < current.get("obj", float("inf")):
                self.family_archive[family] = ind
                updated.append((family, ind["obj"]))

        for family, obj in updated:
            logging.info("Family archive updated: %s best obj=%s", family, obj)


    def init_prompt(self) -> None:
        self.problem = self.cfg.problem.problem_name
        self.problem_desc = self.cfg.problem.description
        self.problem_size = self.cfg.problem.problem_size
        self.obj_type = self.cfg.problem.obj_type
        self.problem_type = self.cfg.problem.problem_type
        self.eval_mode = getattr(self.cfg.problem, 'eval_mode', 'initial_only')

        if self.eval_mode == 'both':
            self.func_name = self.cfg.problem.func_name
        elif self.eval_mode == 'cpp':
            self.func_name = 'cuddFunc'

        logging.info("Problem: " + self.problem)
        logging.info("Problem description: " + self.problem_desc)
        logging.info("Function name: " + self.func_name)

        self.prompt_dir = f"{self.root_dir}/prompts"
        if self.eval_mode == 'cpp':
            self.output_file = f"{self.root_dir}/{self.problem}/gpt_cuddFunc.c"
        else:
            self.output_file = f"{self.root_dir}/{self.problem}/gpt.py"
        
        prompt_path_suffix = "_black_box" if self.problem_type == "black_box" else ""
        problem_prompt_path = f'{self.prompt_dir}/{self.problem}{prompt_path_suffix}'

        if self.eval_mode == 'cpp':
            cpp_seed_files = [
                "seed_func_cpp.c",
                "seed_func_cpp_2.c",
                "seed_func_cpp_3.c",
            ]
            self.seed_funcs = []
            for seed_file in cpp_seed_files:
                seed_path = f'{problem_prompt_path}/{seed_file}'
                if os.path.exists(seed_path):
                    seed = {
                        "name": seed_file,
                        "path": seed_path,
                        "code": file_to_string(seed_path),
                    }
                    seed["algorithm_family"] = self._family_for_seed(seed)
                    self.seed_funcs.append(seed)
            if not self.seed_funcs:
                raise FileNotFoundError(
                    f"No cpp seed functions found under {problem_prompt_path}"
                )
            self.seed_family_order = []
            for seed in self.seed_funcs:
                family = seed["algorithm_family"]
                if family not in self.seed_family_order:
                    self.seed_family_order.append(family)
            self.seed_func = self.seed_funcs[0]["code"]
            self.func_signature = file_to_string(f'{problem_prompt_path}/func_signature_cpp.txt')
            self.func_desc = file_to_string(f'{problem_prompt_path}/func_desc_cpp.txt')
            logging.info(
                "Loaded C prompts for cpp eval_mode (cuddFunc evolution) with %d seeds",
                len(self.seed_funcs),
            )
        elif self.eval_mode == 'both':
            # Load combined prompts for both functions
            seed_func_path = f'{problem_prompt_path}/seed_func_both.txt'
            func_signature_path = f'{problem_prompt_path}/func_signature_both.txt'
            func_desc_path = f'{problem_prompt_path}/func_desc_both.txt'
            # Use these if they exist, otherwise fall back to defaults
            if os.path.exists(seed_func_path):
                self.seed_func = file_to_string(seed_func_path)
                self.func_signature = file_to_string(func_signature_path)
                self.func_desc = file_to_string(func_desc_path)
                logging.info("Loaded combined prompts for two function evaluation (both functions)")
            else:
                self.seed_func = file_to_string(f'{problem_prompt_path}/seed_func.txt')
                self.func_signature = file_to_string(f'{problem_prompt_path}/func_signature.txt')
                self.func_desc = file_to_string(f'{problem_prompt_path}/func_desc.txt')
        elif self.eval_mode == 'reorder_only':
            self.seed_func = file_to_string(f'{problem_prompt_path}/seed_func_reorder.txt')
            self.func_signature = file_to_string(f'{problem_prompt_path}/func_signature_reorder.txt')
            self.func_desc = file_to_string(f'{problem_prompt_path}/func_desc_reorder.txt')
        else:
            # Default: single function
            self.seed_func = file_to_string(f'{problem_prompt_path}/seed_func.txt')
            self.func_signature = file_to_string(f'{problem_prompt_path}/func_signature.txt')
            self.func_desc = file_to_string(f'{problem_prompt_path}/func_desc.txt')

        self.cudd_context = ""
        if self.eval_mode == 'cpp':
            cudd_parts = []
            for fname in ['cudd_api.txt', 'cudd_structs.txt', 'cudd_patterns.txt']:
                path = f'{problem_prompt_path}/{fname}'
                if os.path.exists(path):
                    cudd_parts.append(file_to_string(path).strip())
                    logging.info(f"Loaded CUDD prompt context from {fname}")
            self.cudd_context = "\n\n".join(cudd_parts)

        self.prompt_func_desc = self.func_desc.strip()
        if self.cudd_context:
            self.prompt_func_desc = f"{self.prompt_func_desc}\n\n{self.cudd_context}"

        if os.path.exists(f'{problem_prompt_path}/external_knowledge.txt'):
            self.external_knowledge = file_to_string(f'{problem_prompt_path}/external_knowledge.txt')
            self.long_term_reflection_str = self.external_knowledge
        else:
            self.external_knowledge = ""
        
        
        if self.eval_mode == 'cpp':
            _sys_gen_suffix = '_cpp'
        else:
            _sys_gen_suffix = ''
        _sys_gen_path = f'{self.prompt_dir}/common/system_generator{_sys_gen_suffix}.txt'
        self.system_generator_prompt = file_to_string(_sys_gen_path)
        self.system_reflector_prompt = file_to_string(f'{self.prompt_dir}/common/system_reflector.txt')
        # Crossover comparison mode: 'per_function' or 'unified' (ablation study)
        self.crossover_comparison = getattr(self.cfg.problem, 'crossover_comparison', 'unified')
        logging.info(f"Crossover comparison mode: {self.crossover_comparison}")

        # Load short-term reflection prompt
        if self.eval_mode == 'both':
            suffix = '_both.txt' if self.crossover_comparison == 'per_function' else '_both_unified.txt'
            st_path = f'{self.prompt_dir}/common/user_reflector_st{suffix}'
            self.user_reflector_st_prompt = file_to_string(st_path) if os.path.exists(st_path) else file_to_string(f'{self.prompt_dir}/common/user_reflector_st.txt')
            logging.info(f"Using {os.path.basename(st_path)} for short-term reflection")
        else:
            self.user_reflector_st_prompt = file_to_string(f'{self.prompt_dir}/common/user_reflector_st.txt') if self.problem_type != "black_box" else file_to_string(f'{self.prompt_dir}/common/user_reflector_st_black_box.txt')
        # Load long-term reflection prompt
        if self.eval_mode == 'both':
            lt_path = f'{self.prompt_dir}/common/user_reflector_lt_both.txt'
            self.user_reflector_lt_prompt = file_to_string(lt_path) if os.path.exists(lt_path) else file_to_string(f'{self.prompt_dir}/common/user_reflector_lt.txt')
        else:
            self.user_reflector_lt_prompt = file_to_string(f'{self.prompt_dir}/common/user_reflector_lt.txt')
        # Load crossover and mutation prompts
        if self.eval_mode == 'cpp':
            _cx_sfx = '_cpp'
        else:
            _cx_sfx = None
        if _cx_sfx is not None:
            self.crossover_prompt = file_to_string(f'{self.prompt_dir}/common/crossover{_cx_sfx}.txt')
            self.mutation_prompt  = file_to_string(f'{self.prompt_dir}/common/mutation{_cx_sfx}.txt')
            verify_path = f'{self.prompt_dir}/common/verify{_cx_sfx}.txt'
            self.verify_prompt = file_to_string(verify_path) if os.path.exists(verify_path) else None
            logging.info(f"Using {_cx_sfx}-specific crossover/mutation prompts")
        elif self.eval_mode == 'both':
            cx_suffix = '_both.txt' if self.crossover_comparison == 'per_function' else '_both_unified.txt'
            crossover_path = f'{self.prompt_dir}/common/crossover{cx_suffix}'
            mutation_path = f'{self.prompt_dir}/common/mutation_both.txt'
            if os.path.exists(crossover_path) and os.path.exists(mutation_path):
                self.crossover_prompt = file_to_string(crossover_path)
                self.mutation_prompt = file_to_string(mutation_path)
                logging.info(f"Using {os.path.basename(crossover_path)} and mutation_both.txt")
            else:
                self.crossover_prompt = file_to_string(f'{self.prompt_dir}/common/crossover.txt')
                self.mutation_prompt = file_to_string(f'{self.prompt_dir}/common/mutation.txt')
        else:
            self.crossover_prompt = file_to_string(f'{self.prompt_dir}/common/crossover.txt')
            self.mutation_prompt = file_to_string(f'{self.prompt_dir}/common/mutation.txt')
        self.user_generator_prompt = file_to_string(f'{self.prompt_dir}/common/user_generator.txt').format(
            func_name=self.func_name,
            problem_desc=self.problem_desc,
            func_desc=self.prompt_func_desc,
            )

        # Use mode-specific seed prompt
        if self.eval_mode == 'cpp':
            self.seed_prompt_template = file_to_string(f'{self.prompt_dir}/common/seed_cpp.txt')
            self.seed_prompt = self._build_cpp_seed_prompt(self.seed_func)
            logging.info("Using seed_cpp.txt for C function generation")
        elif self.eval_mode == 'both':
            seed_prompt_path = f'{self.prompt_dir}/common/seed_both.txt'
            if os.path.exists(seed_prompt_path):
                self.seed_prompt = file_to_string(seed_prompt_path).format(
                    seed_func=self.seed_func,
                )
                logging.info("Using seed_both.txt for two function evaluation")
            else:
                self.seed_prompt = file_to_string(f'{self.prompt_dir}/common/seed.txt').format(
                    seed_func=self.seed_func,
                    func_name=self.func_name,
                )
        else:
            self.seed_prompt = file_to_string(f'{self.prompt_dir}/common/seed.txt').format(
                seed_func=self.seed_func,
                func_name=self.func_name,
            )

        # Flag to print prompts
        self.print_crossover_prompt = True # Print crossover prompt for the first iteration
        self.print_mutate_prompt = True # Print mutate prompt for the first iteration
        self.print_short_term_reflection_prompt = True # Print short-term reflection prompt for the first iteration
        self.print_long_term_reflection_prompt = True # Print long-term reflection prompt for the first iteration


    def init_population(self) -> None:
        # Evaluate the seed function, and set it as Elite
        logging.info("Evaluating seed function...")
        if getattr(self, "eval_mode", "initial_only") == "cpp":
            _ext = ".c"
            seed_population = []
            for seed_id, seed in enumerate(self.seed_funcs):
                seed_population.append(self._apply_cpp_prefilter({
                    "stdout_filepath": f"problem_iter{self.iteration}_stdout{seed_id}.txt",
                    "code_path": f"problem_iter{self.iteration}_code{seed_id}{_ext}",
                    "code": seed["code"].strip(),
                    "response_id": seed_id,
                    "origin": "seed",
                    **self._seed_metadata(seed),
                }))
            logging.info(
                "Evaluating %d cpp seed functions: %s",
                len(seed_population),
                ", ".join(seed["seed_name"] for seed in seed_population),
            )
            self.population = self.evaluate_population(seed_population)
            valid_seeds = [ind for ind in self.population if ind["exec_success"]]
            if not valid_seeds:
                raise RuntimeError(
                    f"All cpp seed functions are invalid. Please check the stdout files in {os.getcwd()}."
                )
            self.seed_ind = min(valid_seeds, key=lambda ind: ind["obj"])
            logging.info(
                "Best cpp seed: %s (obj=%s)",
                self.seed_ind.get("seed_name", "unknown"),
                self.seed_ind["obj"],
            )
        elif getattr(self, "eval_mode", "initial_only") == "both":
            code = self.seed_func.strip()
            code = code.replace("def get_variable_order(", "def get_variable_order_v2(")
            code = code.replace("def get_reorder(", "def get_reorder_v2(")
        else:
            if "```python" in self.seed_func:
                code = extract_code_from_generator(self.seed_func) or ""
            else:
                code = self.seed_func.strip()

            if code:
                code = code.replace("v1", "v2")
        if getattr(self, "eval_mode", "initial_only") != "cpp":
            logging.info("Seed function code: \n" + code)
            _ext = ".py"
            seed_ind = {
                "stdout_filepath": f"problem_iter{self.iteration}_stdout0.txt",
                "code_path": f"problem_iter{self.iteration}_code0{_ext}",
                "code": code,
                "response_id": 0,
            }
            self.seed_ind = seed_ind
            self.population = self.evaluate_population([seed_ind])

        # If seed function is invalid, stop
        if not self.seed_ind["exec_success"]:
            raise RuntimeError(f"Seed function is invalid. Please check the stdout file in {os.getcwd()}.")

        self.update_iter()
        
        # Generate responses
        system = self.system_generator_prompt
        if getattr(self, "eval_mode", "initial_only") == "cpp":
            messages_lst = []
            messages_meta = []
            for response_id in range(self.cfg.init_pop_size):
                seed = self.seed_funcs[response_id % len(self.seed_funcs)]
                seed_prompt = self._build_cpp_seed_prompt(seed["code"])
                user = self.user_generator_prompt + "\n" + seed_prompt + "\n" + self.long_term_reflection_str
                messages_lst.append(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}]
                )
                messages_meta.append(self._seed_metadata(seed))

            logging.info(
                "Initial Population Prompt: using %d seed prompts in round-robin: %s",
                len(self.seed_funcs),
                ", ".join(seed["name"] for seed in self.seed_funcs),
            )
            logging.info(
                "Initial Population Prompt Example: \nSystem Prompt: \n%s\nUser Prompt: \n%s",
                system,
                messages_lst[0][1]["content"],
            )

            responses = self.generator_llm.multi_chat_completion(
                messages_lst,
                temperature=self.generator_llm.temperature + 0.3,
            )
            population = [
                self.response_to_individual(
                    response,
                    response_id,
                    origin="initial_generation",
                    metadata=messages_meta[response_id],
                )
                for response_id, response in enumerate(responses)
            ]
        else:
            user = self.user_generator_prompt + "\n" + self.seed_prompt + "\n" + self.long_term_reflection_str
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            logging.info("Initial Population Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)

            responses = self.generator_llm.multi_chat_completion([messages], self.cfg.init_pop_size, temperature = self.generator_llm.temperature + 0.3) # Increase the temperature for diverse initial population
            population = [self.response_to_individual(response, response_id) for response_id, response in enumerate(responses)]

        # Run code and evaluate population
        population = self.evaluate_population(population)

        # Update iteration
        self.population = population
        self.update_iter()


    def response_to_individual(
        self,
        response: str,
        response_id: int,
        file_name: str = None,
        origin: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> dict:
        """
        Convert response to individual
        """
        # Write response to file
        file_stem = f"problem_iter{self.iteration}_response{response_id}" if file_name is None else file_name
        response_filepath = file_stem + ".txt"
        with open(response_filepath, 'w') as file:
            file.writelines(response + '\n')

        if getattr(self, "eval_mode", "initial_only") == "cpp":
            code = self._extract_c_code(response)
        else:
            code = extract_code_from_generator(response)

        # Extract code and description from response
        std_out_filepath = f"problem_iter{self.iteration}_stdout{response_id}.txt" if file_name is None else file_stem + "_stdout.txt"

        _mode = getattr(self, "eval_mode", "")
        _ext = ".c" if _mode == "cpp" else ".py"
        if file_name is None:
            code_path = f"problem_iter{self.iteration}_code{response_id}{_ext}"
        else:
            code_path = file_stem.replace("response", "code") + _ext
        individual = {
            "stdout_filepath": std_out_filepath,
            "code_path": code_path,
            "code": code,
            "response_id": response_id,
            "origin": origin,
        }
        if metadata:
            individual.update({k: v for k, v in metadata.items() if v is not None})
        if getattr(self, "eval_mode", "initial_only") == "cpp":
            individual = self._apply_cpp_prefilter(individual)
        return individual

    def _extract_c_code(self, response: str) -> str:
        """Extract C source code from an LLM response with ```c or ```cpp fences (last block wins)."""
        import re
        for pattern in [r'```c\n(.*?)```', r'```cpp\n(.*?)```', r'```c\r?\n(.*?)```']:
            matches = re.findall(pattern, response, re.DOTALL)
            if matches:
                return matches[-1].strip()
        # Fallback: return the whole response stripped (may be raw C)
        return response.strip() or None

    def mark_invalid_individual(self, individual: dict, traceback_msg: str) -> dict:
        """
        Mark an individual as invalid.
        """
        individual["exec_success"] = False
        individual["obj"] = float("inf")
        individual["traceback_msg"] = traceback_msg
        return individual

    def _collect_failure_feedback(self, population: list[dict]) -> None:
        """Collect unique failure messages from a just-evaluated population and update
        self.failure_feedback_str so the next mutation prompt can avoid the same bugs."""
        _skip = {"Exact duplicate skipped", "Invalid response!"}
        msgs = []
        for ind in population:
            if ind.get("exec_success"):
                continue
            msg = (ind.get("traceback_msg") or "").strip()
            if msg and msg not in _skip and len(msg) < 2000:
                msgs.append(msg)
        if not msgs:
            self.failure_feedback_str = ""
            return
        seen: set[str] = set()
        unique: list[str] = []
        for m in msgs:
            key = m[:200]
            if key not in seen:
                seen.add(key)
                unique.append(m)
        unique = unique[-3:]  # keep at most 3 most recent unique failures
        self.failure_feedback_str = "\n\n[Recent failure patterns to avoid]\n" + "\n---\n".join(unique)

    def evaluate_population(self, population: list[dict]) -> list[float]:
        """
        Evaluate population by running code in parallel and computing objective values.
        """
        skipped_duplicates = 0
        skipped_precheck_invalid = 0

        def finalize_run(response_id, inner_run):
            try:
                timeout_val = self.cfg.timeout
                inner_run.communicate(timeout=timeout_val) # Wait for code execution to finish
            except subprocess.TimeoutExpired as e:
                logging.info(f"Error for response_id {response_id}: {e}")
                self._cleanup_cpp_temp_file(population[response_id])
                population[response_id] = self.mark_invalid_individual(population[response_id], str(e))
                inner_run.kill()
                return

            individual = population[response_id]
            self._cleanup_cpp_temp_file(individual)
            stdout_filepath = individual["stdout_filepath"]
            with open(stdout_filepath, 'r') as f:  # read the stdout file
                stdout_str = f.read()
            traceback_msg = filter_traceback(stdout_str)

            failure_reason = None
            if self.eval_mode == 'cpp':
                failure_reason = self._extract_cpp_failure_reason(
                    stdout_str,
                    traceback_msg,
                    inner_run.returncode,
                )

            individual = population[response_id]
            if failure_reason:
                population[response_id] = self.mark_invalid_individual(population[response_id], failure_reason)
            elif traceback_msg == '': # If execution has no error
                try:
                    raw_obj = float(stdout_str.split('\n')[-2])
                    if raw_obj >= 1.0e7:
                        population[response_id] = self.mark_invalid_individual(
                            population[response_id],
                            "Runtime penalty on all instances (likely segfault or infinite loop in evolved code)",
                        )
                    else:
                        individual["obj"] = raw_obj if self.obj_type == "min" else -raw_obj
                        individual["exec_success"] = True
                    eval_mode = getattr(self.cfg.problem, 'eval_mode', 'initial_only')
                    
                    # Parse additional metrics for BDD ordering
                    for line in stdout_str.split('\n'):
                        if line.strip().startswith('Initial negative ratio:'):
                            try:
                                # Extract ratio from format: "    Initial negative ratio: 0.1234 (5/50)"
                                ratio_str = line.split(':')[1].strip().split()[0]
                                individual["initial_negative_ratio"] = float(ratio_str)
                            except:
                                pass
                        elif line.strip().startswith('Final negative ratio:'):
                            try:
                                # Extract ratio from format: "    Final negative ratio: 0.1234 (5/50)"
                                ratio_str = line.split(':')[1].strip().split()[0]
                                individual["final_negative_ratio"] = float(ratio_str)
                            except:
                                pass
                        elif eval_mode == 'both' and line.strip().startswith('Avg initial gap:'):
                            try:
                                # Extract from format: "    Avg initial gap: 20.1234 %"
                                individual["avg_initial_gap"] = float(line.split(':')[1].strip().split()[0])
                            except:
                                pass
                        elif line.strip().startswith('Avg rel. improvement:'):
                            try:
                                # Extract from format: "    Avg rel. improvement: 5.6789 %"
                                individual["avg_improvement"] = float(line.split(':')[1].strip().split()[0])
                            except:
                                pass
                        elif 'Negative ratio:' in line:
                            try:
                                # Extract from format: "[*] Negative ratio: 0.1234 (5/50)"
                                ratio_str = line.split('Negative ratio:')[1].strip().split()[0]
                                individual["negative_ratio"] = float(ratio_str)
                            except:
                                pass
                except:
                    population[response_id] = self.mark_invalid_individual(population[response_id], "Invalid std out / objective value!")
            else: # Otherwise, also provide execution traceback error feedback
                population[response_id] = self.mark_invalid_individual(population[response_id], traceback_msg)

            logging.info(f"Iteration {self.iteration}, response_id {response_id}: Objective value: {population[response_id]['obj']}")

        if self.eval_mode == 'cpp':
            for response_id in range(len(population)):
                self.function_evals += 1
                if population[response_id]["code"] is None:
                    population[response_id] = self.mark_invalid_individual(population[response_id], "Invalid response!")
                    continue
                precheck_reason = population[response_id].get("precheck_reason")
                if precheck_reason:
                    if precheck_reason == "Exact duplicate skipped":
                        skipped_duplicates += 1
                        population[response_id] = self.mark_invalid_individual(population[response_id], precheck_reason)
                        continue
                    skipped_precheck_invalid += 1
                    population[response_id] = self.mark_invalid_individual(population[response_id], precheck_reason)
                    continue

                logging.info(f"Iteration {self.iteration}: Running Code {response_id}")
                try:
                    process = self._run_code(population[response_id], response_id)
                except Exception as e:
                    logging.info(f"Error for response_id {response_id}: {e}")
                    population[response_id] = self.mark_invalid_individual(population[response_id], str(e))
                    continue

                finalize_run(response_id, process)
            if skipped_duplicates or skipped_precheck_invalid:
                logging.info(
                    "Iteration %d pre-eval skips: %d exact duplicates, %d other precheck skips",
                    self.iteration,
                    skipped_duplicates,
                    skipped_precheck_invalid,
                )
            return population

        # Non-cpp modes can still evaluate population members in parallel.
        inner_runs = []
        for response_id in range(len(population)):
            self.function_evals += 1
            # Skip if response is invalid
            if population[response_id]["code"] is None:
                population[response_id] = self.mark_invalid_individual(population[response_id], "Invalid response!")
                inner_runs.append(None)
                continue
            
            logging.info(f"Iteration {self.iteration}: Running Code {response_id}")
            
            try:
                process = self._run_code(population[response_id], response_id)
                inner_runs.append(process)
            except Exception as e: # If code execution fails
                logging.info(f"Error for response_id {response_id}: {e}")
                population[response_id] = self.mark_invalid_individual(population[response_id], str(e))
                inner_runs.append(None)
        
        for response_id, inner_run in enumerate(inner_runs):
            if inner_run is None:
                continue
            finalize_run(response_id, inner_run)
        return population


    def _run_code(self, individual: dict, response_id) -> subprocess.Popen:
        """
        Write code into a file and run eval script.
        """
        logging.debug(f"Iteration {self.iteration}: Processing Code Run {response_id}")
        
        # Write the evolved function to gpt.py / gpt_cuddFunc.c
        code_to_write = individual["code"]

        # For cpp mode write to a per-individual temp file to avoid races
        if self.eval_mode == 'cpp':
            from pathlib import Path as _Path
            _problem_dir = _Path(self.output_file).parent
            _func_dir = _problem_dir / "func"
            _func_dir.mkdir(exist_ok=True)
            tmp_c = _func_dir / f"gpt_cuddFunc_iter{self.iteration}_id{response_id}.c"
            with open(tmp_c, 'w') as file:
                file.writelines(code_to_write + '\n')
        else:
            with open(self.output_file, 'w') as file:
                file.writelines(code_to_write + '\n')

        # Set up environment variables for problem-specific settings
        env = os.environ.copy()

        # BDD ordering specific settings
        if self.problem == "bdd_ordering":
            if hasattr(self.cfg.problem, 'bdd_metric'):
                env['BDD_METRIC'] = str(self.cfg.problem.bdd_metric)
            if hasattr(self.cfg.problem, 'bdd_num_workers'):
                env['BDD_NUM_WORKERS'] = str(self.cfg.problem.bdd_num_workers)
            if hasattr(self.cfg.problem, 'bdd_dataset'):
                env['BDD_DATASET'] = str(self.cfg.problem.bdd_dataset)
            if hasattr(self.cfg.problem, 'eval_mode'):
                env['BDD_EVAL_MODE'] = str(self.cfg.problem.eval_mode)
            # For cpp mode: tell eval script which temp file to use
            if self.eval_mode == 'cpp':
                env['BDD_GPT_FUNC_PATH'] = str(tmp_c)
            # Seed evaluations (iter 0) use 1 seed for speed
            if individual.get('origin') == 'seed':
                env['BDD_NUM_SEEDS'] = '1'
                individual['_tmp_c_path'] = str(tmp_c)
        # Execute the python file with flags
        with open(individual["stdout_filepath"], 'w') as f:
            if self.eval_mode == 'cpp':
                eval_file_path = f'{self.root_dir}/{self.problem}/eval.py'
            elif self.problem_type != "black_box":
                eval_file_path = f'{self.root_dir}/{self.problem}/eval.py'
            else:
                eval_file_path = f'{self.root_dir}/{self.problem}/eval_black_box.py'
            process = subprocess.Popen(['python', '-u', eval_file_path, f'{self.problem_size}', self.root_dir, "train"],
                                        stdout=f, stderr=f, env=env)

        block_until_running(individual["stdout_filepath"], log_status=True, iter_num=self.iteration, response_id=response_id)
        return process

    def update_iter(self) -> None:
        """
        Update after each iteration
        """
        population = self.population
        objs = [individual["obj"] for individual in population]
        best_obj, best_sample_idx = min(objs), np.argmin(np.array(objs))
        duplicate_skipped = sum(
            1 for ind in population if ind.get("traceback_msg") == "Exact duplicate skipped"
        )
        precheck_invalid = sum(
            1
            for ind in population
            if ind.get("traceback_msg")
            and ind.get("traceback_msg") != "Exact duplicate skipped"
            and ind.get("precheck_reason")
        )
        
        # update best overall
        if self.best_obj_overall is None or best_obj < self.best_obj_overall:
            self.best_obj_overall = best_obj
            self.best_individual_overall = population[best_sample_idx]
            self.best_code_overall = population[best_sample_idx]["code"]
            self.best_code_path_overall = population[best_sample_idx]["code_path"]

        # update best negative_ratio overall — scan all valid individuals, not just best_obj
        for ind in population:
            if not ind.get("exec_success"):
                continue
            nr = ind.get("negative_ratio") or ind.get("final_negative_ratio")
            if nr is None:
                continue
            current_obj = self.nr_elitist.get("obj", float("inf")) if self.nr_elitist else float("inf")
            if (self.best_negative_ratio_overall is None
                    or nr > self.best_negative_ratio_overall
                    or (nr == self.best_negative_ratio_overall and ind.get("obj", float("inf")) < current_obj)):
                self.best_negative_ratio_overall = nr
                self.nr_elitist = ind
                logging.info(f"Iteration {self.iteration}: NR-Elitist updated: negative_ratio={nr:.4f}, obj={ind.get('obj')}")

        # update elitist
        if self.elitist is None or best_obj < self.elitist["obj"]:
            self.elitist = population[best_sample_idx]
            logging.info(f"Iteration {self.iteration}: Elitist: {self.elitist['obj']}")

        self._update_family_archive(population)
        
        _em = getattr(self, "eval_mode", "")
        _src_ext = ".c" if _em == "cpp" else ".py"
        best_path = self.best_code_path_overall.replace(_src_ext, ".txt").replace("code", "response")
        logging.info(f"Best obj: {self.best_obj_overall}, Best Code Path: {print_hyperlink(best_path, self.best_code_path_overall)}")
        logging.info(f"Iteration {self.iteration} finished...")
        logging.info(f"Function Evals: {self.function_evals}")
        if duplicate_skipped or precheck_invalid:
            logging.info(
                "Iteration %d summary: %d exact duplicates skipped, %d other precheck skips",
                self.iteration,
                duplicate_skipped,
                precheck_invalid,
            )
        
        # Log to wandb (namespaced): basic info separate from performance metrics
        if self.wandb_run is not None and wandb is not None:
            basic_log = {
                'basic/iteration': self.iteration,
                'basic/function_evals': self.function_evals,
                'basic/population_size': len(population),
                'basic/valid_individuals': sum([1 for ind in population if ind['exec_success']]),
                'basic/duplicate_skipped': duplicate_skipped,
                'basic/precheck_invalid_skipped': precheck_invalid,
                'basic/current_metric': getattr(self.cfg.problem, 'bdd_metric', None),
            }

            _best_nr = population[best_sample_idx].get("negative_ratio")
            if _best_nr is None:
                _best_nr = population[best_sample_idx].get("final_negative_ratio")
            perf_log = {
                'perf/best_obj': best_obj,
                'perf/best_obj_overall': self.best_obj_overall,
                'perf/negative_ratio': _best_nr,
                'perf/negative_ratio_overall': self.best_negative_ratio_overall,
                'perf/best_initial_negative_ratio': population[best_sample_idx].get('initial_negative_ratio'),
                'perf/best_final_negative_ratio': population[best_sample_idx].get('final_negative_ratio'),
                'perf/avg_initial_negative_ratio': sum([ind.get('initial_negative_ratio', 0) for ind in population if ind['exec_success'] and 'initial_negative_ratio' in ind]) / max(1, sum([1 for ind in population if ind['exec_success'] and 'initial_negative_ratio' in ind])) if any('initial_negative_ratio' in ind for ind in population if ind['exec_success']) else None,
                'perf/avg_final_negative_ratio': sum([ind.get('final_negative_ratio', 0) for ind in population if ind['exec_success'] and 'final_negative_ratio' in ind]) / max(1, sum([1 for ind in population if ind['exec_success'] and 'final_negative_ratio' in ind])) if any('final_negative_ratio' in ind for ind in population if ind['exec_success']) else None,
                'perf/best_improvement': population[best_sample_idx].get('avg_improvement'),
                'perf/avg_improvement': sum([ind.get('avg_improvement', 0) for ind in population if ind['exec_success'] and 'avg_improvement' in ind]) / max(1, sum([1 for ind in population if ind['exec_success'] and 'avg_improvement' in ind])) if any('avg_improvement' in ind for ind in population if ind['exec_success']) else None,
            }

            if getattr(self.cfg.problem, 'eval_mode', 'initial_only') == 'both':
                perf_log['perf/best_initial_gap'] = population[best_sample_idx].get('avg_initial_gap')
                perf_log['perf/avg_initial_gap'] = sum([ind.get('avg_initial_gap', 0) for ind in population if ind['exec_success'] and 'avg_initial_gap' in ind]) / max(1, sum([1 for ind in population if ind['exec_success'] and 'avg_initial_gap' in ind])) if any('avg_initial_gap' in ind for ind in population if ind['exec_success']) else None

            # Log basic info and performance metrics with iteration as step
            wandb.log(basic_log, step=self.iteration)
            wandb.log(perf_log, step=self.iteration)
        
        self.iteration += 1
        
    def rank_select(self, population: list[dict], num_children: Optional[int] = None) -> list[dict]:
        """
        Rank-based selection, select individuals with probability proportional to their rank.
        """
        if self.problem_type == "black_box":
            population = [individual for individual in population if individual["exec_success"] and individual["obj"] < self.seed_ind["obj"]]
        else:
            population = [individual for individual in population if individual["exec_success"]]
        if len(population) < 2:
            return None
        num_children = self.cfg.pop_size if num_children is None else num_children
        if num_children <= 0:
            return []
        # Sort population by objective value
        population = sorted(population, key=lambda x: x["obj"])
        ranks = [i for i in range(len(population))]
        probs = [1 / (rank + 1 + len(population)) for rank in ranks]
        # Normalize probabilities
        probs = [prob / sum(probs) for prob in probs]
        selected_population = []
        trial = 0
        while len(selected_population) < 2 * num_children:
            trial += 1
            parents = np.random.choice(population, size=2, replace=False, p=probs)
            if parents[0]["obj"] != parents[1]["obj"]:
                selected_population.extend(parents)
            if trial > 1000:
                return None
        return selected_population
    
    
    def random_select(self, population: list[dict], num_children: Optional[int] = None) -> list[dict]:
        """
        Random selection, select individuals with equal probability.
        """
        selected_population = []
        # Eliminate invalid individuals
        if self.problem_type == "black_box":
            population = [individual for individual in population if individual["exec_success"] and individual["obj"] < self.seed_ind["obj"]]
        else:
            population = [individual for individual in population if individual["exec_success"]]
        if len(population) < 2:
            return None
        num_children = self.cfg.pop_size if num_children is None else num_children
        if num_children <= 0:
            return []
        trial = 0
        while len(selected_population) < 2 * num_children:
            trial += 1
            parents = np.random.choice(population, size=2, replace=False)
            # If two parents have the same objective value, consider them as identical; otherwise, add them to the selected population
            if parents[0]["obj"] != parents[1]["obj"]:
                selected_population.extend(parents)
            if trial > 1000:
                return None
        return selected_population

    def gen_short_term_reflection_prompt(self, ind1: dict, ind2: dict) -> tuple[list[dict], dict]:
        """
        Short-term reflection before crossovering two individuals.
        For eval_mode='both', compare functions separately by their respective metrics.
        """
        if ind1["obj"] == ind2["obj"]:
            print(ind1["code"], ind2["code"])
            raise ValueError("Two individuals to crossover have the same objective value!")

        system = self.system_reflector_prompt
        eval_mode = getattr(self.cfg.problem, 'eval_mode', 'initial_only')

        if eval_mode == 'both' and self.crossover_comparison == 'per_function':
            # Per-function comparison: compare each function by its own metric
            ind1_initial_gap = ind1.get('avg_initial_gap', float('inf'))
            ind2_initial_gap = ind2.get('avg_initial_gap', float('inf'))
            if ind1_initial_gap <= ind2_initial_gap:
                better_initial_ind, worse_initial_ind = ind1, ind2
            else:
                better_initial_ind, worse_initial_ind = ind2, ind1

            ind1_improvement = ind1.get('avg_improvement', float('-inf'))
            ind2_improvement = ind2.get('avg_improvement', float('-inf'))
            if ind1_improvement >= ind2_improvement:
                better_improve_ind, worse_improve_ind = ind1, ind2
            else:
                better_improve_ind, worse_improve_ind = ind2, ind1

            # Extract functions separately (don't filter_code first — it strips def lines)
            better_initial_code = extract_function(better_initial_ind["code"], "get_variable_order_v2")
            worse_initial_code = extract_function(worse_initial_ind["code"], "get_variable_order_v2")
            better_reorder_code = extract_function(better_improve_ind["code"], "get_reorder_v2")
            worse_reorder_code = extract_function(worse_improve_ind["code"], "get_reorder_v2")

            user = self.user_reflector_st_prompt.format(
                func_name=self.func_name,
                func_desc=self.prompt_func_desc,
                problem_desc=self.problem_desc,
                worse_initial_code=worse_initial_code,
                better_initial_code=better_initial_code,
                worse_reorder_code=worse_reorder_code,
                better_reorder_code=better_reorder_code,
                worse_initial_gap=worse_initial_ind.get('avg_initial_gap', 0),
                better_initial_gap=better_initial_ind.get('avg_initial_gap', 0),
                worse_improvement=worse_improve_ind.get('avg_improvement', 0),
                better_improvement=better_improve_ind.get('avg_improvement', 0)
            )

            code_dict = {
                'worse_initial_code': worse_initial_code,
                'better_initial_code': better_initial_code,
                'worse_reorder_code': worse_reorder_code,
                'better_reorder_code': better_reorder_code,
                'worse_initial_gap': worse_initial_ind.get('avg_initial_gap', 0),
                'better_initial_gap': better_initial_ind.get('avg_initial_gap', 0),
                'worse_improvement': worse_improve_ind.get('avg_improvement', 0),
                'better_improvement': better_improve_ind.get('avg_improvement', 0),
            }
        elif eval_mode == 'both' and self.crossover_comparison == 'unified':
            # Unified comparison: compare whole individuals by overall obj (final_gap)
            if ind1["obj"] < ind2["obj"]:
                better_ind, worse_ind = ind1, ind2
            else:
                better_ind, worse_ind = ind2, ind1

            worse_code = worse_ind["code"]
            better_code = better_ind["code"]

            user = self.user_reflector_st_prompt.format(
                func_name=self.func_name,
                func_desc=self.prompt_func_desc,
                problem_desc=self.problem_desc,
                worse_code=worse_code,
                better_code=better_code,
                worse_initial_gap=worse_ind.get('avg_initial_gap', 0),
                better_initial_gap=better_ind.get('avg_initial_gap', 0),
                worse_improvement=worse_ind.get('avg_improvement', 0),
                better_improvement=better_ind.get('avg_improvement', 0)
            )

            code_dict = {
                'worse_code': worse_code,
                'better_code': better_code,
                'worse_family': worse_ind.get("algorithm_family"),
                'better_family': better_ind.get("algorithm_family"),
                'worse_base_seed_name': worse_ind.get("base_seed_name") or worse_ind.get("seed_name"),
                'better_base_seed_name': better_ind.get("base_seed_name") or better_ind.get("seed_name"),
            }
        else:
            # Original logic: compare by obj
            if ind1["obj"] < ind2["obj"]:
                better_ind, worse_ind = ind1, ind2
            else:
                better_ind, worse_ind = ind2, ind1

            if getattr(self, "eval_mode", "initial_only") == "cpp":
                worse_code = worse_ind["code"]
                better_code = better_ind["code"]
            else:
                worse_code = filter_code(worse_ind["code"])
                better_code = filter_code(better_ind["code"])

            user = self.user_reflector_st_prompt.format(
                func_name=self.func_name,
                func_desc=self.prompt_func_desc,
                problem_desc=self.problem_desc,
                worse_code=worse_code,
                better_code=better_code
            )

            code_dict = {
                'worse_code': worse_code,
                'better_code': better_code,
                'worse_obj': worse_ind["obj"],
                'better_obj': better_ind["obj"],
                'worse_family': worse_ind.get("algorithm_family"),
                'better_family': better_ind.get("algorithm_family"),
                'worse_base_seed_name': worse_ind.get("base_seed_name") or worse_ind.get("seed_name"),
                'better_base_seed_name': better_ind.get("base_seed_name") or better_ind.get("seed_name"),
            }

        message = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        # Print reflection prompt for the first iteration
        if self.print_short_term_reflection_prompt:
            logging.info("Short-term Reflection Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
            self.print_short_term_reflection_prompt = False

        return message, code_dict


    def short_term_reflection(self, population: list[dict]) -> tuple[list[str], list[dict]]:
        """
        Short-term reflection before crossovering two individuals.
        """
        messages_lst = []
        code_dict_lst = []
        for i in range(0, len(population), 2):
            # Select two individuals
            parent_1 = population[i]
            parent_2 = population[i+1]

            # Short-term reflection
            messages, code_dict = self.gen_short_term_reflection_prompt(parent_1, parent_2)
            messages_lst.append(messages)
            code_dict_lst.append(code_dict)

        # Asynchronously generate responses
        response_lst = self.short_reflector_llm.multi_chat_completion(messages_lst)
        return response_lst, code_dict_lst
    
    def long_term_reflection(self, short_term_reflections: list[str]) -> None:
        """
        Long-term reflection before mutation.
        """
        system = self.system_reflector_prompt
        user = self.user_reflector_lt_prompt.format(
            problem_desc = self.problem_desc,
            prior_reflection = self.long_term_reflection_str,
            new_reflection = "\n".join(short_term_reflections),
            )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        
        if self.print_long_term_reflection_prompt:
            logging.info("Long-term Reflection Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
            self.print_long_term_reflection_prompt = False
        
        self.long_term_reflection_str = self.long_reflector_llm.multi_chat_completion([messages])[0]
        
        # Write reflections to file
        file_name = f"problem_iter{self.iteration}_short_term_reflections.txt"
        with open(file_name, 'w') as file:
            file.writelines("\n".join(short_term_reflections) + '\n')
        
        file_name = f"problem_iter{self.iteration}_long_term_reflection.txt"
        with open(file_name, 'w') as file:
            file.writelines(self.long_term_reflection_str + '\n')


    def crossover(self, short_term_reflection_tuple: tuple[list[str], list[dict]]) -> list[dict]:
        reflection_content_lst, code_dict_lst = short_term_reflection_tuple
        messages_lst = []
        eval_mode = getattr(self.cfg.problem, 'eval_mode', 'initial_only')

        for reflection, code_dict in zip(reflection_content_lst, code_dict_lst):
            # Crossover
            system = self.system_generator_prompt
            func_signature0 = self.func_signature.format(version=0)
            func_signature1 = self.func_signature.format(version=1)

            if eval_mode == 'both' and self.crossover_comparison == 'per_function':
                user = self.crossover_prompt.format(
                    user_generator=self.user_generator_prompt,
                    func_signature0=func_signature0,
                    func_signature1=func_signature1,
                    worse_initial_code=code_dict['worse_initial_code'],
                    better_initial_code=code_dict['better_initial_code'],
                    worse_reorder_code=code_dict['worse_reorder_code'],
                    better_reorder_code=code_dict['better_reorder_code'],
                    worse_initial_gap=code_dict['worse_initial_gap'],
                    better_initial_gap=code_dict['better_initial_gap'],
                    worse_improvement=code_dict['worse_improvement'],
                    better_improvement=code_dict['better_improvement'],
                    reflection=reflection,
                    func_name=self.func_name,
                )
            else:
                user = self.crossover_prompt.format(
                    user_generator=self.user_generator_prompt,
                    func_signature0=func_signature0,
                    func_signature1=func_signature1,
                    worse_code=code_dict['worse_code'],
                    better_code=code_dict['better_code'],
                    worse_obj=code_dict.get('worse_obj', float('inf')),
                    better_obj=code_dict.get('better_obj', float('inf')),
                    reflection=reflection,
                    func_name=self.func_name,
                )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            messages_lst.append(messages)

            # Print crossover prompt for the first iteration
            if self.print_crossover_prompt:
                logging.info("Crossover Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
                self.print_crossover_prompt = False

        # Asynchronously generate responses
        response_lst = self.crossover_llm.multi_chat_completion(messages_lst)
        crossed_population = [
            self.response_to_individual(
                response,
                response_id,
                origin="crossover",
                metadata=self._crossover_family_metadata(code_dict_lst[response_id]),
            )
            for response_id, response in enumerate(response_lst)
        ]

        assert len(crossed_population) == len(reflection_content_lst)
        return crossed_population


    def mutate(
        self,
        elitist: Optional[dict] = None,
        num_mutations: Optional[int] = None,
        origin: str = "mutation",
        response_id_offset: int = 0,
    ) -> list[dict]:
        """Elitist-based mutation. We only mutate the best individual to generate n_pop new individuals."""
        if (elitist is None
                and getattr(self, "eval_mode", "initial_only") == "cpp"
                and self.best_individual_overall is not None):
            target_elitist = self.best_individual_overall
        else:
            target_elitist = self.elitist if elitist is None else elitist
        if target_elitist is None:
            return []
        mutation_count = int(self.cfg.pop_size * self.mutation_rate) if num_mutations is None else num_mutations
        if mutation_count <= 0:
            return []
        system = self.system_generator_prompt
        func_signature1 = self.func_signature.format(version=1)

        mutation_code = target_elitist["code"]
        mutation_obj = target_elitist["obj"]

        code_for_prompt = mutation_code if getattr(self, "eval_mode", "initial_only") == "cpp" else filter_code(mutation_code)

        user = self.mutation_prompt.format(
            user_generator = self.user_generator_prompt,
            reflection = self.long_term_reflection_str + self.external_knowledge + self.failure_feedback_str,
            func_signature1 = func_signature1,
            elitist_code = code_for_prompt,
            best_obj = mutation_obj if mutation_obj is not None else float('inf'),
            func_name = self.func_name,
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.print_mutate_prompt:
            logging.info("Mutation Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
            self.print_mutate_prompt = False
        responses = self.mutation_llm.multi_chat_completion([messages], mutation_count)
        population = [
            self.response_to_individual(
                response,
                response_id + response_id_offset,
                origin=origin,
                metadata=self._child_family_metadata(target_elitist),
            )
            for response_id, response in enumerate(responses)
        ]
        return population


    def evolve(self):
        while self.function_evals < self.cfg.max_fe:
            # If all individuals are invalid, stop
            if all([not individual["exec_success"] for individual in self.population]):
                raise RuntimeError(f"All individuals are invalid. Please check the stdout files in {os.getcwd()}.")
            population_to_select = self.population if (self.elitist is None or self.elitist in self.population) else [self.elitist] + self.population # add elitist to population for selection
            if self.family_archive:
                family_new = [
                    ind for ind in self.family_archive.values()
                    if ind not in population_to_select
                ]
                population_to_select = population_to_select + family_new
            # keep the best-negative-ratio individual alive regardless of its avg obj
            if self.nr_elitist is not None and self.nr_elitist not in population_to_select:
                population_to_select = population_to_select + [self.nr_elitist]
            if getattr(self, "eval_mode", "initial_only") == "cpp":
                selected_population = self.rank_select(population_to_select)
            else:
                selected_population = self.random_select(population_to_select)
            if selected_population is None:
                # All individuals have same obj — skip crossover, only mutate
                logging.warning("Selection failed (all obj identical). Skipping crossover, mutation only.")
            else:
                # Short-term reflection
                short_term_reflection_tuple = self.short_term_reflection(selected_population) # (response_lst, worse_code_lst, better_code_lst)
                # Crossover
                crossed_population = self.crossover(short_term_reflection_tuple)
                # Evaluate
                self.population = self.evaluate_population(crossed_population)
                self._collect_failure_feedback(self.population)
                # Update
                self.update_iter()
                # Long-term reflection
                self.long_term_reflection([response for response in short_term_reflection_tuple[0]])
            # Mutate
            mutated_population = self.mutate()
            # Evaluate
            evaluated_mutations = self.evaluate_population(mutated_population)
            self._collect_failure_feedback(evaluated_mutations)
            self.population.extend(evaluated_mutations)
            # Update
            self.update_iter()


        return self.best_code_overall, self.best_code_path_overall
