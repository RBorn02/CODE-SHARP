"""Compiles skill code from the archive into classes and embeds skill names (all-MiniLM-L6-v2)."""
import json
import os
import re
import ast
import tempfile
import importlib.util
import jax.numpy as jnp
from sentence_transformers import SentenceTransformer
import torch

# Names in scope of the LLM-written skill code: jax, jnp and the game's own constants
# and game-logic functions, i.e. exactly what the environment description shows.
_REQUIRED_IMPORTS_EXTENDED = '''
import jax
import jax.numpy as jnp
from typing import Any, Tuple
from craftax.craftax.constants import *
from craftax.craftax.game_logic import *
'''

_REQUIRED_IMPORTS_CLASSIC = '''
import jax
import jax.numpy as jnp
from typing import Any, Tuple
from craftax.craftax_classic.constants import *
from craftax.craftax_classic.game_logic import *
'''

def _get_required_imports() -> str:
    """Pick the Craftax variant's imports based on the CRAFTAX_VARIANT env var (set by codesharp.envs)."""
    variant = os.environ.get("CRAFTAX_VARIANT", "extended").lower()
    if variant == "classic":
        return _REQUIRED_IMPORTS_CLASSIC
    return _REQUIRED_IMPORTS_EXTENDED

def load_skills_for_iteration(skills_history_path: str, iteration: int) -> dict:
    with open(skills_history_path, 'r') as f:
        history = json.load(f)
    if isinstance(history, dict) and 'skills' in history:
        history = [history]
    if history[-1].get('iteration') < iteration:
        return history[-1]['skills']
    for entry in history:
        if entry.get('iteration') == iteration:
            return entry['skills']
    raise ValueError(f"No entry for iteration={iteration}")

def _clean_skill_code(source_code: str) -> str:
    """Remove residual JSON escape sequences that survive json.loads.

    LLMs sometimes double-escape characters when embedding Python code
    inside a JSON string value.  After json.loads removes one layer of
    escaping the source may still contain literal backslash-quote (\\")
    sequences — e.g. \\\"\\\"\\\" instead of triple-quotes — which cause
    a SyntaxError ("unexpected character after line continuation character")
    when Python tries to compile the code.

    This helper strips those leftover escapes so the code is valid Python.
    """
    # Replace escaped quotes  \" -> "
    source_code = source_code.replace('\\"', '"')
    # Replace escaped backslashes  \\\\ -> \\  (in case of quadruple-escaping)
    source_code = source_code.replace('\\\\', '\\')
    
    # Fix LLMs sometimes producing invalid docstrings with 4 or more quotes
    source_code = re.sub(r'"{4,}', '"""', source_code)
    source_code = re.sub(r"'{4,}", "'''", source_code)

    # Fix JSON/JS-style booleans and null that LLMs occasionally emit
    source_code = re.sub(r'\bfalse\b', 'False', source_code)
    source_code = re.sub(r'\btrue\b', 'True', source_code)
    source_code = re.sub(r'\bnull\b', 'None', source_code)

    return source_code


def _extract_class_name(source_code: str) -> str:
    """Extracts the first top-level class name from the source string."""
    parsed = ast.parse(source_code)
    for node in parsed.body:
        if isinstance(node, ast.ClassDef):
            return node.name
    raise ValueError("No class definition found in source code.")


def load_skills_from_functions_dict(skills_dict: dict):
    """
    1) Strip @jax.jit out of the raw class code
    2) Dynamically compile all the classes
    3) Instantiate each one under its skill name key
    4) Wrap each instance's __call__ inside a 2-arg closure
    5) Return instances, fns, names, idxs, and embeddings
    """
    snippets = []
    instantiations = []
    skill_names = sorted(skills_dict.keys())

    # 1) prepare cleaned class definitions and instantiation lines
    for skill_name in skill_names:
        raw_src = skills_dict[skill_name]
        cleaned_src = _clean_skill_code(raw_src)
        cleaned_src = _strip_jax_jit(cleaned_src)
        class_name = _extract_class_name(cleaned_src)

        snippets.append(cleaned_src)
        # create an instance named by the skill key
        instantiations.append(f"{skill_name} = {class_name}()")

    global_code = "\n".join(instantiations)
    combined_src = "\n\n".join([
        _get_required_imports(),
        *snippets,
        "# Instantiate skills under their dict names",
        global_code,
    ])

    # 2) write to temp file and load module
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as tmp:
        tmp.write(combined_src)
        module_path = tmp.name

    spec = importlib.util.spec_from_file_location("all_skills_module", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.remove(module_path)

    # 3) collect instances and wrap call
    skill_fns = []
    skill_idxs = []
    skill_instances = []

    for skill_name in skill_names:
        inst = getattr(mod, skill_name, None)
        if inst is None:
            raise ValueError(f"Skill instance '{skill_name}' not found in module")

        skill_instances.append(inst)
        if not hasattr(inst, 'parent_skill_index'):
            raise AttributeError(
                f"Skill '{skill_name}' (class {type(inst).__name__}) is missing "
                f"'parent_skill_index'. The class __init__ must set "
                f"self.parent_skill_index = <int>."
            )
        actual_index = inst.parent_skill_index

        # 4) hide `self` in a closure correctly
        def make_fn(obj):
            return lambda start_state, current_state: obj(start_state, current_state)

        raw_fn = make_fn(inst)
        skill_fns.append(raw_fn)
        skill_idxs.append(actual_index)

    # 5) embed names
    skill_embeddings = embed_skill_names(skill_names)

    return skill_fns, skill_names, skill_idxs, skill_embeddings, skill_instances


def _strip_jax_jit(src: str) -> str:
    # remove any @jax.jit lines to avoid double-wrapping confusion
    return "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("@jax.jit"))

def embed_skill_names(skill_names: list[str], model_name: str = 'sentence-transformers/all-MiniLM-L6-v2') -> jnp.ndarray:
    model = SentenceTransformer(model_name)
    with torch.inference_mode():
        embs = model.encode(
            skill_names,
            show_progress_bar=False,
            normalize_embeddings=True
        )
    return jnp.asarray(embs)
    

    
