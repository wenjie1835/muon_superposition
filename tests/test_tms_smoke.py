from copy import deepcopy

from muon_superposition.config import load_yaml
from muon_superposition.run_tms import run


def test_tms_smoke_run(tmp_path):
    config = load_yaml("configs/tms/muon.yaml")
    config = deepcopy(config)
    config["out_dir"] = str(tmp_path)
    config["train"]["steps"] = 2
    config["train"]["batch_size"] = 16
    config["train"]["eval_every"] = 1
    config["train"]["eval_batch_size"] = 16
    config["metrics"]["ablation_max_features"] = 4
    out_dir = run(config)
    assert (out_dir / "metrics.csv").exists()
    assert (out_dir / "summary.json").exists()

