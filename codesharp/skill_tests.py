"""Runs tests/test_skill_template.py on a candidate skill, with minimal Craftax test environments."""
import json
import subprocess
import os
import tempfile
import sys
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
from flax import struct


def test_candidate_skill(
    all_skills: Dict[str, str],
    candidate_name: str,
    candidate_code: str,
    pytest_test_file: str = "tests/test_skill_template.py",
    iteration: int = 1,
    env_var_name: str = "SKILL_HISTORY_PATH",
    candidate_env_var_name: str = "CANDIDATE_SKILL_NAME",
    is_mutation_env_var_name: str = "IS_MUTATION",
    mutation: bool = False
) -> Tuple[bool, str]:
    """
    Returns True if `candidate_code` for `candidate_name`, when appended
    to the in-memory `all_skills` repertoire and tested via pytest,
    passes the tests in `pytest_test_file`.

    - all_skills: dict mapping existing skill names to their Python code.
    - candidate_name: the new skill's name.
    - candidate_code: the new skill's class source as a string.
    - pytest_test_file: path to your pytest module that uses SKILL_HISTORY_PATH.
    - iteration: numeric iteration index to embed in the temp JSON.
    - env_var_name: name of the env var your pytest fixture reads.
    - is_mutation_env_var_name: name of the env var for the mutation flag.
    - mutation: boolean flag to indicate if the skill is a mutation.
    """
    
    # 1) Build a tiny history with one entry
    history = [{
        "iteration": iteration,
        "skills": { **all_skills, candidate_name: candidate_code }
    }]

    # 2) Dump to a temp file
    tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(history, tf, indent=2)
    tf.flush()
    tf.close()

    # 3) Prepare environment for pytest
    env = os.environ.copy()
    env[env_var_name] = tf.name
    env[candidate_env_var_name] = candidate_name
    env[is_mutation_env_var_name] = str(mutation)

    # 4) Run pytest in a subprocess, bail on first fail
    result = subprocess.run([
            sys.executable,
            "-m", 
            "pytest",
            "-s",
            "--maxfail=1",
            "--disable-warnings",
            "-q",
            pytest_test_file
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    # 5) Clean up the temp file
    os.unlink(tf.name)

    if result.returncode == 0:
        print(f"[✅] {candidate_name} passed unit tests")
        return True, ""
    else:
        print(f"[❌] {candidate_name} FAILED unit tests")
        error_details = f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
        return False, error_details



@struct.dataclass
class Inventory:
    wood: int
    stone: int
    coal: int
    iron: int
    diamond: int
    sapling: int
    pickaxe: int
    sword: int
    bow: int
    arrows: int
    armour: jnp.ndarray
    torches: int
    ruby: int
    sapphire: int
    potions: jnp.ndarray
    books: int


@struct.dataclass
class Mobs:
    position: jnp.ndarray
    health: jnp.ndarray
    mask: jnp.ndarray
    attack_cooldown: jnp.ndarray
    type_id: jnp.ndarray


@struct.dataclass
class EnvState:
    map: jnp.ndarray
    item_map: jnp.ndarray
    mob_map: jnp.ndarray
    light_map: jnp.ndarray
    down_ladders: jnp.ndarray
    up_ladders: jnp.ndarray
    chests_opened: jnp.ndarray
    monsters_killed: jnp.ndarray

    player_position: jnp.ndarray
    player_level: int
    player_direction: int

    # Intrinsics
    player_health: float
    player_food: int
    player_drink: int
    player_energy: int
    player_mana: int
    is_sleeping: bool
    is_resting: bool

    # Second order intrinsics
    player_recover: float
    player_hunger: float
    player_thirst: float
    player_fatigue: float
    player_recover_mana: float

    # Attributes
    player_xp: int
    player_dexterity: int
    player_strength: int
    player_intelligence: int

    inventory: Inventory

    melee_mobs: Mobs
    passive_mobs: Mobs
    ranged_mobs: Mobs

    mob_projectiles: Mobs
    mob_projectile_directions: jnp.ndarray
    player_projectiles: Mobs
    player_projectile_directions: jnp.ndarray

    growing_plants_positions: jnp.ndarray
    growing_plants_age: jnp.ndarray
    growing_plants_mask: jnp.ndarray

    potion_mapping: jnp.ndarray
    learned_spells: jnp.ndarray

    sword_enchantment: int
    bow_enchantment: int
    armour_enchantments: jnp.ndarray

    boss_progress: int
    boss_timesteps_to_spawn_this_round: int

    light_level: float

    achievements: jnp.ndarray

    state_rng: Any

    timestep: int

    fractal_noise_angles: tuple[int, int, int, int] = (None, None, None, None)


@struct.dataclass
class EnvParams:
    max_timesteps: int = 100000
    day_length: int = 300

    always_diamond: bool = False

    mob_despawn_distance: int = 14
    max_attribute: int = 5

    god_mode: bool = False

    fractal_noise_angles: tuple[int, int, int, int] = (None, None, None, None)


@struct.dataclass
class StaticEnvParams:
    map_size: Tuple[int, int] = (48, 48)
    num_levels: int = 9

    # Mobs
    max_melee_mobs: int = 3
    max_passive_mobs: int = 3
    max_growing_plants: int = 10
    max_ranged_mobs: int = 2
    max_mob_projectiles: int = 3
    max_player_projectiles: int = 3

# Constants (copied from StaticEnvParams defaults for convenience)
MAP_SIZE = (9, 48, 48)
NUM_LEVELS = 9
MAX_MELEE = 3
MAX_PASSIVE = 3
MAX_RANGED = 2
MAX_GROWING = 10
MAX_MOB_PROJECTILES = 3
MAX_PLAYER_PROJECTILES = 3

class MinimalTestEnv:
    def __init__(self):
        self.action_space = jnp.arange(8)

    def reset(self, key: jnp.ndarray):
        """Return a random EnvState (JAX arrays) matching the new EnvState layout."""
        # allocate enough subkeys for all fields
        keys = jax.random.split(key, 68)
        (k_map, k_item_map, k_mob_map, k_light_map, k_down, k_up,
         k_chests, k_monsters,
         k_pos, k_plev, k_dir,
         k_health, k_food, k_drink, k_energy, k_mana, k_sleep, k_rest,
         k_recov, k_hunger, k_thirst, k_fatigue, k_recov_mana,
         k_xp, k_dex, k_str, k_int,
         k_inv_wood, k_inv_stone, k_inv_coal, k_inv_iron, k_inv_diamond,
         k_inv_sapling, k_inv_pick, k_inv_sword, k_inv_bow, k_inv_arrows,
         k_inv_armour, k_inv_torches, k_inv_ruby, k_inv_sapphire, k_inv_potions,
         k_inv_books,
         k_melee_pos, k_melee_mask, k_passive_pos, k_passive_mask, k_ranged_pos, k_ranged_mask,
         k_mob_proj_pos, k_mob_proj_mask, k_player_proj_pos, k_player_proj_mask,
         k_mob_proj_dir, k_player_proj_dir,
         k_grow_pos, k_grow_age, k_grow_mask,
         k_potion_map, k_learned_spells,
         k_s_ench, k_b_ench, k_armour_ench,
         k_boss_prog, k_boss_ts, k_light_lvl, k_ach, k_fractal) = keys

        env_map = jax.random.randint(k_map, MAP_SIZE, 0, 6)
        item_map = jax.random.randint(k_item_map, MAP_SIZE, 0, 8)
        mob_map = jax.random.randint(k_mob_map, MAP_SIZE, 0, 4)
        light_map = jax.random.uniform(k_light_map, MAP_SIZE)
        down_ladders = jax.random.randint(k_down, MAP_SIZE, 0, 2)
        up_ladders = jax.random.randint(k_up, MAP_SIZE, 0, 2)
        chests_opened = jax.random.bernoulli(k_chests, 0.1, (NUM_LEVELS,))
        monsters_killed = jax.random.randint(k_monsters, (NUM_LEVELS,), 0, 50)

        player_position = jax.random.randint(k_pos, (2,), 0, MAP_SIZE[0])
        player_level = jax.random.randint(k_plev, (), 1, 10)
        player_direction = jax.random.randint(k_dir, (), 0, 4)

        player_health = jax.random.uniform(k_health, (), minval=10.0, maxval=100.0)
        player_food = jax.random.randint(k_food, (), 0, 100)
        player_drink = jax.random.randint(k_drink, (), 0, 100)
        player_energy = jax.random.randint(k_energy, (), 0, 100)
        player_mana = jax.random.randint(k_mana, (), 0, 200)
        is_sleeping = jnp.bool(jax.random.bernoulli(k_sleep, 0.05))
        is_resting = jnp.bool(jax.random.bernoulli(k_rest, 0.1))

        player_recover = jax.random.normal(k_recov, ()) * 0.5 + 1.0
        player_hunger = jax.random.normal(k_hunger, ()) * 2.0
        player_thirst = jax.random.normal(k_thirst, ()) * 2.0
        player_fatigue = jax.random.normal(k_fatigue, ()) * 1.0
        player_recover_mana = jax.random.normal(k_recov_mana, ()) * 0.3 + 0.5

        player_xp = jax.random.randint(k_xp, (), 0, 10000)
        player_dexterity = jax.random.randint(k_dex, (), 0, 5)
        player_strength = jax.random.randint(k_str, (), 0, 5)
        player_intelligence = jax.random.randint(k_int, (), 0, 5)

        inventory = Inventory(
            wood=jax.random.randint(k_inv_wood, (), 0, 10),
            stone=jax.random.randint(k_inv_stone, (), 0, 10),
            coal=jax.random.randint(k_inv_coal, (), 0, 8),
            iron=jax.random.randint(k_inv_iron, (), 0, 6),
            diamond=jax.random.randint(k_inv_diamond, (), 0, 3),
            sapling=jax.random.randint(k_inv_sapling, (), 0, 5),
            pickaxe=jax.random.randint(k_inv_pick, (), 0, 3),
            sword=jax.random.randint(k_inv_sword, (), 0, 3),
            bow=jax.random.randint(k_inv_bow, (), 0, 2),
            arrows=jax.random.randint(k_inv_arrows, (), 0, 64),
            armour=jax.random.randint(k_inv_armour, (4,), 0, 3),
            torches=jax.random.randint(k_inv_torches, (), 0, 32),
            ruby=jax.random.randint(k_inv_ruby, (), 0, 2),
            sapphire=jax.random.randint(k_inv_sapphire, (), 0, 2),
            potions=jax.random.randint(k_inv_potions, (5,), 0, 3),
            books=jax.random.randint(k_inv_books, (), 0, 10),
        )

        def make_mobs(k_pos_key, k_mask_key, max_count, k_type_key=None):
            # Mob attributes have a leading NUM_LEVELS dimension
            pos = jax.random.randint(k_pos_key, (NUM_LEVELS, max_count, 2), 0, MAP_SIZE[0])
            mask = jax.random.bernoulli(k_mask_key, 0.5, (NUM_LEVELS, max_count))
            health = jnp.full((NUM_LEVELS, max_count), float(jax.random.randint(k_pos_key, (), 5, 30)))
            attack_cd = jnp.zeros((NUM_LEVELS, max_count))
            type_id = (jax.random.randint(k_type_key or k_pos_key, (NUM_LEVELS, max_count), 0, 4)
                       if k_type_key is not None else jnp.zeros((NUM_LEVELS, max_count), dtype=jnp.int32))
            return Mobs(position=pos, health=health, mask=mask, attack_cooldown=attack_cd, type_id=type_id)

        melee_mobs = make_mobs(k_melee_pos, k_melee_mask, MAX_MELEE)
        passive_mobs = make_mobs(k_passive_pos, k_passive_mask, MAX_PASSIVE)
        ranged_mobs = make_mobs(k_ranged_pos, k_ranged_mask, MAX_RANGED)

        mob_projectiles = make_mobs(k_mob_proj_pos, k_mob_proj_mask, MAX_MOB_PROJECTILES)
        player_projectiles = make_mobs(k_player_proj_pos, k_player_proj_mask, MAX_PLAYER_PROJECTILES)
        
        # Projectile directions have a leading NUM_LEVELS dimension
        mob_projectile_directions = jax.random.normal(k_mob_proj_dir, (NUM_LEVELS, MAX_MOB_PROJECTILES, 2))
        player_projectile_directions = jax.random.normal(k_player_proj_dir, (NUM_LEVELS, MAX_PLAYER_PROJECTILES, 2))

        growing_plants_positions = jax.random.randint(k_grow_pos, (MAX_GROWING, 2), 0, MAP_SIZE[0])
        growing_plants_age = jax.random.randint(k_grow_age, (MAX_GROWING,), 0, 5)
        growing_plants_mask = jax.random.bernoulli(k_grow_mask, 0.4, (MAX_GROWING,))

        potion_mapping = jax.random.randint(k_potion_map, (5,), 0, 3)
        learned_spells = jax.random.bernoulli(k_learned_spells, 0.1, (16,))

        sword_enchantment = jax.random.randint(k_s_ench, (), 0, 4)
        bow_enchantment =jax.random.randint(k_b_ench, (), 0, 4)
        armour_enchantments = jax.random.randint(k_armour_ench, (4,), 0, 3)

        boss_progress =jax.random.randint(k_boss_prog, (), 0, 3)
        boss_timesteps_to_spawn_this_round =jax.random.randint(k_boss_ts, (), 0, 500)

        light_level = float(jax.random.uniform(k_light_lvl, (), minval=0.0, maxval=1.0))

        achievements = jax.random.bernoulli(k_ach, 0.0, (64,))

        state_rng = key
        timestep = 0
        fractal_noise_angles = (None, None, None, None)

        env_state = EnvState(
            map=env_map,
            item_map=item_map,
            mob_map=mob_map,
            light_map=light_map,
            down_ladders=down_ladders,
            up_ladders=up_ladders,
            chests_opened=chests_opened,
            monsters_killed=monsters_killed,
            player_position=player_position,
            player_level=player_level,
            player_direction=player_direction,
            player_health=player_health,
            player_food=player_food,
            player_drink=player_drink,
            player_energy=player_energy,
            player_mana=player_mana,
            is_sleeping=is_sleeping,
            is_resting=is_resting,
            player_recover=player_recover,
            player_hunger=player_hunger,
            player_thirst=player_thirst,
            player_fatigue=player_fatigue,
            player_recover_mana=player_recover_mana,
            player_xp=player_xp,
            player_dexterity=player_dexterity,
            player_strength=player_strength,
            player_intelligence=player_intelligence,
            inventory=inventory,
            melee_mobs=melee_mobs,
            passive_mobs=passive_mobs,
            ranged_mobs=ranged_mobs,
            mob_projectiles=mob_projectiles,
            mob_projectile_directions=mob_projectile_directions,
            player_projectiles=player_projectiles,
            player_projectile_directions=player_projectile_directions,
            growing_plants_positions=growing_plants_positions,
            growing_plants_age=growing_plants_age,
            growing_plants_mask=growing_plants_mask,
            potion_mapping=potion_mapping,
            learned_spells=learned_spells,
            sword_enchantment=sword_enchantment,
            bow_enchantment=bow_enchantment,
            armour_enchantments=armour_enchantments,
            boss_progress=boss_progress,
            boss_timesteps_to_spawn_this_round=boss_timesteps_to_spawn_this_round,
            light_level=light_level,
            achievements=achievements,
            state_rng=state_rng,
            timestep=timestep,
            fractal_noise_angles=fractal_noise_angles,
        )

        return env_state

    def step(self, key: jnp.ndarray, state: EnvState, action: jnp.ndarray):
        new_state = self.reset(key)
        info = {}
        done = bool(jax.random.bernoulli(key, 0.05))
        return new_state, info, done


# ---------------------------------------------------------------------------
# Classic Craftax mock env for skill compile-testing
# ---------------------------------------------------------------------------
@struct.dataclass
class ClassicInventory:
    wood: int
    stone: int
    coal: int
    iron: int
    diamond: int
    sapling: int
    wood_pickaxe: int
    stone_pickaxe: int
    iron_pickaxe: int
    wood_sword: int
    stone_sword: int
    iron_sword: int


@struct.dataclass
class ClassicMobs:
    position: jnp.ndarray
    health: jnp.ndarray
    mask: jnp.ndarray
    attack_cooldown: jnp.ndarray


@struct.dataclass
class ClassicEnvState:
    map: jnp.ndarray
    mob_map: jnp.ndarray
    player_position: jnp.ndarray
    player_direction: int

    player_health: float
    player_food: int
    player_drink: int
    player_energy: int

    is_sleeping: bool
    player_recover: float
    player_hunger: float
    player_thirst: float
    player_fatigue: float

    inventory: ClassicInventory

    zombies: ClassicMobs
    cows: ClassicMobs
    skeletons: ClassicMobs
    arrows: ClassicMobs
    arrow_directions: jnp.ndarray

    growing_plants_positions: jnp.ndarray
    growing_plants_age: jnp.ndarray
    growing_plants_mask: jnp.ndarray

    light_level: float
    achievements: jnp.ndarray
    state_rng: Any
    timestep: int
    fractal_noise_angles: tuple[int, int, int, int] = (None, None, None, None)


_CLASSIC_MAP_SIZE = (64, 64)
_CLASSIC_MAX_MOBS = 3
_CLASSIC_MAX_ARROWS = 3
_CLASSIC_MAX_GROWING = 10


class MinimalTestEnvClassic:
    """Mock Craftax-Classic env for offline skill compile/JIT checks.

    Matches the field layout exposed by
    ``craftax.craftax_classic.envs...EnvState``: 2-D ``map``, separate
    ``cows``/``zombies``/``skeletons`` mob arrays, no ``player_level``, no
    mana / attributes / potions.
    """

    def __init__(self):
        self.action_space = jnp.arange(17)

    def reset(self, key: jnp.ndarray):
        keys = jax.random.split(key, 32)
        (k_map, k_mobmap, k_pos, k_dir,
         k_h, k_f, k_dr, k_e,
         k_sleep, k_recov, k_hu, k_th, k_fa,
         k_inv, k_z_pos, k_z_mask, k_c_pos, k_c_mask, k_s_pos, k_s_mask,
         k_a_pos, k_a_mask, k_a_dir,
         k_g_pos, k_g_age, k_g_mask,
         k_light, k_ach, *_rest) = keys

        env_map = jax.random.randint(k_map, _CLASSIC_MAP_SIZE, 0, 17)
        mob_map = jax.random.bernoulli(k_mobmap, 0.05, _CLASSIC_MAP_SIZE)

        player_position = jax.random.randint(k_pos, (2,), 0, _CLASSIC_MAP_SIZE[0])
        player_direction = jax.random.randint(k_dir, (), 0, 4)

        player_health = jax.random.uniform(k_h, (), minval=1.0, maxval=9.0)
        player_food = jax.random.randint(k_f, (), 0, 10)
        player_drink = jax.random.randint(k_dr, (), 0, 10)
        player_energy = jax.random.randint(k_e, (), 0, 10)
        is_sleeping = jnp.bool(jax.random.bernoulli(k_sleep, 0.05))
        player_recover = jax.random.normal(k_recov, ()) * 0.5 + 1.0
        player_hunger = jax.random.normal(k_hu, ()) * 2.0
        player_thirst = jax.random.normal(k_th, ()) * 2.0
        player_fatigue = jax.random.normal(k_fa, ()) * 1.0

        inv_keys = jax.random.split(k_inv, 12)
        inventory = ClassicInventory(
            wood=jax.random.randint(inv_keys[0], (), 0, 10),
            stone=jax.random.randint(inv_keys[1], (), 0, 10),
            coal=jax.random.randint(inv_keys[2], (), 0, 8),
            iron=jax.random.randint(inv_keys[3], (), 0, 6),
            diamond=jax.random.randint(inv_keys[4], (), 0, 3),
            sapling=jax.random.randint(inv_keys[5], (), 0, 5),
            wood_pickaxe=jax.random.randint(inv_keys[6], (), 0, 2),
            stone_pickaxe=jax.random.randint(inv_keys[7], (), 0, 2),
            iron_pickaxe=jax.random.randint(inv_keys[8], (), 0, 2),
            wood_sword=jax.random.randint(inv_keys[9], (), 0, 2),
            stone_sword=jax.random.randint(inv_keys[10], (), 0, 2),
            iron_sword=jax.random.randint(inv_keys[11], (), 0, 2),
        )

        def make_mobs(k_pos_key, k_mask_key, max_count):
            pos = jax.random.randint(k_pos_key, (max_count, 2), 0, _CLASSIC_MAP_SIZE[0])
            mask = jax.random.bernoulli(k_mask_key, 0.5, (max_count,))
            health = jnp.full((max_count,), 5.0)
            attack_cd = jnp.zeros((max_count,))
            return ClassicMobs(position=pos, health=health, mask=mask, attack_cooldown=attack_cd)

        zombies = make_mobs(k_z_pos, k_z_mask, _CLASSIC_MAX_MOBS)
        cows = make_mobs(k_c_pos, k_c_mask, _CLASSIC_MAX_MOBS)
        skeletons = make_mobs(k_s_pos, k_s_mask, _CLASSIC_MAX_MOBS)
        arrows = make_mobs(k_a_pos, k_a_mask, _CLASSIC_MAX_ARROWS)
        arrow_directions = jax.random.normal(k_a_dir, (_CLASSIC_MAX_ARROWS, 2))

        growing_plants_positions = jax.random.randint(k_g_pos, (_CLASSIC_MAX_GROWING, 2), 0, _CLASSIC_MAP_SIZE[0])
        growing_plants_age = jax.random.randint(k_g_age, (_CLASSIC_MAX_GROWING,), 0, 5)
        growing_plants_mask = jax.random.bernoulli(k_g_mask, 0.4, (_CLASSIC_MAX_GROWING,))

        light_level = float(jax.random.uniform(k_light, (), minval=0.0, maxval=1.0))
        achievements = jax.random.bernoulli(k_ach, 0.0, (22,))

        return ClassicEnvState(
            map=env_map,
            mob_map=mob_map,
            player_position=player_position,
            player_direction=player_direction,
            player_health=player_health,
            player_food=player_food,
            player_drink=player_drink,
            player_energy=player_energy,
            is_sleeping=is_sleeping,
            player_recover=player_recover,
            player_hunger=player_hunger,
            player_thirst=player_thirst,
            player_fatigue=player_fatigue,
            inventory=inventory,
            zombies=zombies,
            cows=cows,
            skeletons=skeletons,
            arrows=arrows,
            arrow_directions=arrow_directions,
            growing_plants_positions=growing_plants_positions,
            growing_plants_age=growing_plants_age,
            growing_plants_mask=growing_plants_mask,
            light_level=light_level,
            achievements=achievements,
            state_rng=key,
            timestep=0,
            fractal_noise_angles=(None, None, None, None),
        )

    def step(self, key: jnp.ndarray, state, action: jnp.ndarray):
        new_state = self.reset(key)
        return new_state, {}, bool(jax.random.bernoulli(key, 0.05))


def make_minimal_test_env():
    """Return the mock env matching the current Craftax variant.

    Selection is driven by the ``CRAFTAX_VARIANT`` environment variable
    (set by ``codesharp.envs.get_variant`` /
    ``detect_variant_from_env``). Defaults to extended.
    """
    variant = os.environ.get("CRAFTAX_VARIANT", "extended").lower()
    if variant == "classic":
        return MinimalTestEnvClassic()
    return MinimalTestEnv()
