"""Config loading.

A run is described by a method config (config/classic.yaml or
config/extended.yaml) plus a user config with the machine- and account-specific
settings: LLM endpoint and model names, GPU, Weights & Biases
(see config/user.example.yaml). Keys in the user config override the method
config, so it can also change e.g. run_name or seed.
"""
import yaml

# Keys train.py needs from the user config.
USER_KEYS = ("openai_base_url", "openai_api_key", "code_model", "proposal_model", "judge_model")


def load_config(config_path, user_config_path=None):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if user_config_path:
        with open(user_config_path) as f:
            config.update(yaml.safe_load(f) or {})
    return config
