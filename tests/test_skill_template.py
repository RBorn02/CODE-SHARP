"""Unit tests that every LLM-proposed skill must pass before it can enter the archive.

Not a test suite for this repository: codesharp/skill_tests.py runs this file with
pytest for each candidate skill (signatures, execution, JIT compilation, valid
prerequisite indices), passing the candidate via environment variables.
"""
import os
import pytest
import jax
import jax.numpy as jnp
import time

from codesharp.skill_loader import load_skills_for_iteration, load_skills_from_functions_dict
from codesharp.skill_tests import make_minimal_test_env

# Environment var names
SKILL_HISTORY_VAR = "SKILL_HISTORY_PATH"
CANDIDATE_NAME_VAR = "CANDIDATE_SKILL_NAME"
IS_MUTATION_VAR = "IS_MUTATION"

@pytest.fixture
def skill_history_file():
    path = os.environ.get(SKILL_HISTORY_VAR)
    assert path, f"Please set {SKILL_HISTORY_VAR} to point at your JSON history file"
    return path

@pytest.fixture
def candidate_name():
    name = os.environ.get(CANDIDATE_NAME_VAR)
    assert name, f"Please set {CANDIDATE_NAME_VAR} to the candidate skill's name"
    return name

@pytest.fixture
def loaded_candidate(skill_history_file, candidate_name):
    """
    Load only the candidate skill for iteration=1, compile it, and return fn, name, idx, embedding
    """
    skills_dict = load_skills_for_iteration(skill_history_file, iteration=1)
    assert candidate_name in skills_dict, \
        f"Candidate skill '{candidate_name}' not found in history"

    fns, names, idxs, embeddings, _ = load_skills_from_functions_dict(skills_dict)
    # locate candidate
    try:
        pos = names.index(candidate_name)
    except ValueError:
        pytest.fail(f"Candidate name {candidate_name} not among loaded names {names}")

    fn = fns[pos]
    idx = idxs[pos]
    emb = embeddings[pos]
    return fn, candidate_name, idx, emb

def is_scalar_integer(x):
    return isinstance(x, (int, jnp.integer)) or (
        isinstance(x, jnp.ndarray) and x.shape == () and jnp.issubdtype(x.dtype, jnp.integer)
    )

def is_scalar_float32(x):
    return (
        isinstance(x, float)
        or (
            isinstance(x, jnp.ndarray)
            and x.shape == ()
            and x.dtype == jnp.float32
        )
        or (
            hasattr(x, "shape") and hasattr(x, "dtype")
            and x.shape == ()
            and x.dtype == jnp.float32
        )
    )

def is_boolean_scalar(x):
    return (
        isinstance(x, (bool, jnp.bool_))
        or (isinstance(x, jnp.ndarray) and x.shape == () and jnp.issubdtype(x.dtype, jnp.bool_))
        or (hasattr(x, "shape") and x.shape == () and jnp.issubdtype(x.dtype, jnp.bool_))
    )

def test_skill_signatures_and_helpers(loaded_candidate):
    """
    Validate the candidate skill's structure and type signatures.
    Checks cond_fns, prereq_fns, and _finalize.
    Ensures logic is JAX-compatible and indices exist in history.
    """
    fn, name, expected_idx, _ = loaded_candidate
    inst = fn.__closure__[0].cell_contents
    
    is_mutation = os.environ.get(IS_MUTATION_VAR, 'False').lower() in ('true', '1', 't')

    # Check parent index
    assert inst.parent_skill_index == expected_idx, \
        f"{name}.parent_skill_index ({inst.parent_skill_index}) != loader index ({expected_idx})"

    # Check cond/prereq tuples
    assert hasattr(inst, 'cond_fns') and hasattr(inst, 'prereq_fns'), \
        f"{name} missing cond_fns or prereq_fns"
    
    conds = inst.cond_fns
    prereqs = inst.prereq_fns
    
    # The wrapper expects these to be aligned tuples
    assert isinstance(conds, tuple), f"{name}.cond_fns must be a tuple"
    assert isinstance(prereqs, tuple), f"{name}.prereq_fns must be a tuple"
    assert len(conds) == len(prereqs), \
        f"{name} cond_fns and prereq_fns must have same length, got {len(conds)} and {len(prereqs)}"

    start_time = time.time()
    # Dummy states — picks classic or extended mock env based on CRAFTAX_VARIANT
    env = make_minimal_test_env()
    key = jax.random.PRNGKey(0)
    start_state = env.reset(key)
    current_state = start_state
    print(f"Signature Test Env Reset Time: {time.time() - start_time}")
    start_time = time.time()

    # 1. Test Conditions (cond_fns)
    # Must accept single tuple argument (states) -> bool
    for i, cond in enumerate(conds):
        try:
            # Wrapper passes (prev, cur) as a single tuple arg
            out = cond((start_state, current_state))
        except TypeError as e:
            pytest.fail(f"{name}.cond_fns[{i}] failed execution. Ensure it accepts a single argument (states tuple). Error: {e}")
            
        assert isinstance(out, jnp.ndarray) and is_boolean_scalar(out), \
            f"{name}.cond_fns[{i}] must return jnp.bool_, got type {type(out)}"

    # 2. Test Prerequisites (prereq_fns)
    # Must accept single tuple argument (states) -> (int, float, bool)
    for i, pre in enumerate(prereqs):
        try:
            out = pre((start_state, current_state))
        except TypeError as e:
            pytest.fail(f"{name}.prereq_fns[{i}] failed execution. Ensure it accepts a single argument (states tuple). Error: {e}")

        assert isinstance(out, tuple) and len(out) == 3, \
            f"{name}.prereq_fns[{i}] must return 3-tuple, got {out}"
        idx_out, rew_out, done_out = out
        
        assert is_scalar_integer(idx_out), \
            f"{name}.prereq_fns[{i}][0] (index) not int-like"
        assert is_scalar_float32(rew_out), \
            f"{name}.prereq_fns[{i}][1] (reward) not float-like"
        assert is_boolean_scalar(done_out), \
            f"{name}.prereq_fns[{i}][2] (done) not bool-like"

    # 3. Test Finalize (_finalize)
    # Must accept two arguments (prev, cur) -> (int, float, bool)
    if hasattr(inst, '_finalize'):
        try:
            out = inst._finalize(start_state, current_state)
        except TypeError as e:
            pytest.fail(f"{name}._finalize failed execution. Ensure it accepts (prev, cur) arguments. Error: {e}")
            
        assert isinstance(out, tuple) and len(out) == 3, \
            f"{name}._finalize must return 3-tuple (parent_idx, reward, success), got {out}"
        
        pidx_out, rew_out, success_out = out
        assert is_scalar_integer(pidx_out), f"{name}._finalize[0] (parent_idx) not int-like"
        assert is_scalar_float32(rew_out), f"{name}._finalize[1] (reward) not float-like"
        assert is_boolean_scalar(success_out), f"{name}._finalize[2] (success) not bool-like"
        
        # Check consistency of returned parent index
        p_val = int(jnp.asarray(pidx_out))
        assert p_val == inst.parent_skill_index, \
            f"{name}._finalize returned parent index {p_val}, expected {inst.parent_skill_index}"
    else:
        pytest.fail(f"{name} missing required method _finalize(prev, cur)")

    print(f"Precondition Check Time: {time.time() - start_time}")

    # --- Load historical skills to verify prerequisite indices exist ---
    skill_history_path = os.environ.get("SKILL_HISTORY_PATH")
    assert skill_history_path, "Please set SKILL_HISTORY_PATH"
    all_skills_dict = load_skills_for_iteration(skill_history_path, iteration=1)
    all_fns, all_names, _, _, _ = load_skills_from_functions_dict(all_skills_dict)

    # Check duplicate indices if not mutation
    index_to_names = {}
    for fn_all, name_all in zip(all_fns, all_names):
        inst_all = fn_all.__closure__[0].cell_contents
        parent_idx = int(jnp.asarray(inst_all.parent_skill_index))
        index_to_names.setdefault(parent_idx, []).append(name_all)

    duplicates = {idx: names for idx, names in index_to_names.items() if idx != -1 and len(names) > 1}

    if not is_mutation:
        assert not duplicates, (
            "Found duplicate parent_skill_index values. "
            f"Duplicates: {duplicates}"
        )

    # Valid index set
    valid_indices = set(index_to_names.keys())

    # --- Multi-step consistency check ---
    env_for_steps = make_minimal_test_env()
    key_steps = jax.random.PRNGKey(1234)
    state_steps = env_for_steps.reset(key_steps)

    start_time = time.time()
    num_checks = 20 # Reduced count for speed, still sufficient

    for step_i in range(num_checks):
        current_state_steps = state_steps

        for i, pre in enumerate(prereqs):
            out = pre((start_state, current_state_steps))
            idx_out, rew_out, done_out = out
            idx_int = int(jnp.asarray(idx_out))

            # -1 is valid (dummy/no-op), otherwise must be in history OR the candidate's own index
            if idx_int != -1 and idx_int != expected_idx:
                assert idx_int in valid_indices, \
                    (f"{name}.prereq_fns[{i}] returned index {idx_int} at step {step_i}, "
                     f"which is not in loaded skills.")

                # Reward/Done must be 0.0/False for prerequisites in the wrapper logic
                # (The wrapper handles reward scaling and completion flags internally)
                assert jnp.allclose(jnp.asarray(rew_out), 0.0, atol=1e-6), \
                    f"{name}.prereq_fns[{i}] reward must be 0.0, got {rew_out}"
                assert not bool(done_out), \
                    f"{name}.prereq_fns[{i}] done must be False, got {done_out}"

        # Advance state
        key_steps, subkey = jax.random.split(key_steps)
        action_steps = jax.random.randint(subkey, (), 0, env_for_steps.action_space.shape[0])
        state_steps, _, _ = env_for_steps.step(subkey, state_steps, action_steps)

    print(f"Skill logic consistency check: {time.time() - start_time:.3f}s")

    # --- Test JIT Compatibility of Critical Components ---
    print("Testing JIT compilation...")
    
    # 1. JIT _finalize
    try:
        jitted_finalize = jax.jit(inst._finalize)
        jitted_finalize(start_state, current_state)
    except Exception as e:
        raise AssertionError(f"{name}._finalize failed JIT compilation: {e}")

    # 2. JIT condition functions
    for i, cond in enumerate(conds):
        try:
            # Wrap lambda to be jittable (lambda itself is jittable if it captures 'self' correctly)
            # We JIT a wrapper that calls the function
            @jax.jit
            def test_cond(s): return cond(s)
            test_cond((start_state, current_state))
        except Exception as e:
            raise AssertionError(f"{name}.cond_fns[{i}] failed JIT compilation: {e}")

    print("JIT checks passed.")
