from __future__ import annotations

import argparse
import itertools
from copy import deepcopy
from pathlib import Path
from typing import Any

from muon_superposition.config import deep_update, load_yaml
from muon_superposition.run_tms import run


def _set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    current = config
    for key in keys[:-1]:
        current = current.setdefault(key, {})
    current[keys[-1]] = deepcopy(value)


def _label_value(key: str, value: Any) -> str:
    name = key.split(".")[-1]
    if isinstance(value, dict):
        parts = [str(value.get("name", name))]
        if "lr" in value:
            parts.append(f"lr{value['lr']}")
        if "weight_decay" in value:
            parts.append(f"wd{value['weight_decay']}")
        return "-".join(parts)
    return f"{name}={value}"


def expand_grid(base: dict[str, Any], grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    configs = []
    for values in itertools.product(*(grid[key] for key in keys)):
        cfg = deepcopy(base)
        label_parts = []
        for key, value in zip(keys, values, strict=True):
            _set_dotted(cfg, key, value)
            label_parts.append(_label_value(key, value))
        cfg["run_name"] = "_".join(
            str(part).replace("/", "-").replace(" ", "").replace("{", "").replace("}", "")
            for part in label_parts
        )
        configs.append(cfg)
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a YAML-defined TMS sweep.")
    parser.add_argument("--sweep", required=True, help="Path to sweep YAML.")
    args = parser.parse_args()
    sweep_cfg = load_yaml(args.sweep)
    base = load_yaml(sweep_cfg["base_config"])
    base = deep_update(base, sweep_cfg.get("override", {}))
    configs = expand_grid(base, sweep_cfg["grid"])
    root = Path(sweep_cfg.get("out_dir", base.get("out_dir", "runs/tms")))
    for index, cfg in enumerate(configs):
        cfg["out_dir"] = str(root)
        cfg["run_name"] = f"{index:04d}_{cfg['run_name']}"
        run(cfg)


if __name__ == "__main__":
    main()
