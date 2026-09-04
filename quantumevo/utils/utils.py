import logging
import re
import inspect
import hydra
import os

def init_client(cfg):
    global client
    if cfg.get("model", None): # for compatibility
        model: str = cfg.get("model")
        temperature: float = cfg.get("temperature", 1.0)
        if model.startswith("gpt"):
            from utils.llm_client.openai import OpenAIClient
            client = OpenAIClient(model, temperature)
        else: # fall back to Llama API
            from utils.llm_client.llama_api import LlamaAPIClient
            client = LlamaAPIClient(model, temperature)
    else:
        client = hydra.utils.instantiate(cfg.llm_client)
    return client
    

def file_to_string(filename):
    with open(filename, 'r') as file:
        return file.read()
    
    
def print_hyperlink(path, text=None):
    """Print hyperlink to file or folder for convenient navigation"""
    # Format: \033]8;;file:///path/to/file\033\\text\033]8;;\033\\
    text = text or path
    full_path = f"file://{os.path.abspath(path)}"
    return f"\033]8;;{full_path}\033\\{text}\033]8;;\033\\"


def filter_traceback(s):
    lines = s.split('\n')
    filtered_lines = []
    for i, line in enumerate(lines):
        if line.startswith('Traceback'):
            for j in range(i, len(lines)):
                if "Set the environment variable HYDRA_FULL_ERROR=1" in lines[j]:
                    break
                filtered_lines.append(lines[j])
            return '\n'.join(filtered_lines)
    return ''  # Return an empty string if no Traceback is found

def block_until_running(stdout_filepath, log_status=False, iter_num=-1, response_id=-1):
    # Ensure that the evaluation has started before moving on
    while True:
        log = file_to_string(stdout_filepath)
        if  len(log) > 0:
            if log_status and "Traceback" in log:
                logging.warning(
                    f"Iteration {iter_num}: Code Run {response_id} execution error! (see {print_hyperlink(stdout_filepath, 'stdout')}))"
                )
            else:
                logging.info(
                    f"Iteration {iter_num}: Code Run {response_id} successful! (see {print_hyperlink(stdout_filepath, 'stdout')})"
                )
            break


def add_import_statements(code_string: str) -> str:
    """Add necessary import statements to code if not already present."""
    if "np" in code_string or "numpy" in code_string:
        code_string = "import numpy as np\n" + code_string
    if "torch" in code_string:
        code_string = "import torch\n" + code_string
    if "defaultdict" in code_string or "Counter" in code_string or "deque" in code_string:
        code_string = "from collections import defaultdict, Counter, deque\n" + code_string
    if "random" in code_string:
        code_string = "import random\n" + code_string
    if "math" in code_string:
        code_string = "import math\n" + code_string
    typing_imports = []
    if "List[" in code_string or "List]" in code_string:
        typing_imports.append("List")
    if "Dict[" in code_string or "Dict]" in code_string or "Dict" in code_string:
        typing_imports.append("Dict")
    if "Tuple[" in code_string or "Tuple]" in code_string:
        typing_imports.append("Tuple")
    if "Optional[" in code_string:
        typing_imports.append("Optional")
    if typing_imports:
        code_string = f"from typing import {', '.join(typing_imports)}\n" + code_string
    return code_string


def extract_code_from_generator(content):
    """Extract code from the response of the code generator."""
    pattern_code = r'```python(.*?)```'
    code_string = re.search(pattern_code, content, re.DOTALL)
    code_string = code_string.group(1).strip() if code_string is not None else None
    if code_string is None:
        # Find the line that starts with "def" and the line that starts with "return", and extract the code in between
        lines = content.split('\n')
        start = None
        end = None
        for i, line in enumerate(lines):
            if line.startswith('def'):
                start = i
            if 'return' in line:
                end = i
                break
        if start is not None and end is not None:
            code_string = '\n'.join(lines[start:end+1])
    
    if code_string is None:
        return None
    return add_import_statements(code_string)


def filter_code(code_string):
    """Remove lines containing signature and import statements."""
    lines = code_string.split('\n')
    filtered_lines = []
    for line in lines:
        if line.startswith('def'):
            continue
        elif line.startswith('import'):
            continue
        elif line.startswith('from'):
            continue
        elif line.startswith('return'):
            filtered_lines.append(line)
            break
        else:
            filtered_lines.append(line)
    code_string = '\n'.join(filtered_lines)
    return code_string


def extract_function(code: str, func_name: str) -> str:
    """Extract a specific function from code by name.

    Args:
        code: Full code string containing multiple functions
        func_name: Name of the function to extract (e.g., 'get_variable_order_v2')

    Returns:
        The extracted function code, or empty string if not found
    """
    # Match function definition until next top-level def or end of string
    # Uses \b word boundary to handle any signature style (return type annotations, multi-line params, etc.)
    pattern = rf'(def {func_name}\b.*?)(?=\ndef [a-zA-Z_]|\Z)'
    match = re.search(pattern, code, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback: try base name without _v2 suffix
    if func_name.endswith("_v2"):
        base_name = func_name[:-3]
        pattern = rf'(def {base_name}\b.*?)(?=\ndef [a-zA-Z_]|\Z)'
        match = re.search(pattern, code, re.DOTALL)
        if match:
            return match.group(1).strip()
    return ""


