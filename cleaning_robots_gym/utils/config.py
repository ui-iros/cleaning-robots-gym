from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from cleaning_robots_gym.envs.common.defaults import JOURNAL_CONFIG


def load_env_config(
    config_name: Optional[str] = None,
    config_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Return independent benchmark defaults or load an external YAML mapping."""
    if config_path is None and config_name in (None, "cleaning_robots_v0", "cleaning_robots_v0.yaml"):
        return deepcopy(JOURNAL_CONFIG)
    path = Path(config_path if config_path is not None else config_name)
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data
