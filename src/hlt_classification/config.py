"""The paper recipe and its explicitly optional FUSION extension."""
from copy import deepcopy
import json
import math
from pathlib import Path

CLASS_NAMES = ("QCD", "X_bb", "X_cc", "X_ss", "X_qq", "X_gg")
LADDER = ("UE050", "UE100", "DE066", "DE033", "DE000")
VIEWS = {"M0HLT": "D000", "DirectKD": "D000", "OFFLINE": "OFFLINE",
         "CONCAT": "CONCAT", "FUSION": "FUSION", "UE050": "U050",
         "UE100": "U100", "DE066": "D066", "DE033": "D033", "DE000": "D000"}
DEFAULT = dict(seed=42, epochs=20, batch_size=256, validation_batch_size=256,
               draws_per_epoch=None, learning_rate=1e-4, minimum_learning_rate=5e-6,
               warmup_epochs=2, weight_decay=.01, temperature=2., embedding_weight=10.,
               auxiliary_kd_weight=1., direct_ce_weight=.25, direct_kd_weight=.75,
               use_fusion=False, precision="bf16", workers=0, model={})


def validate(config):
    if set(config) != set(DEFAULT):
        raise ValueError(f"Unknown/missing configuration keys: {set(config) ^ set(DEFAULT)}")
    for key in ("seed", "epochs", "batch_size", "validation_batch_size", "warmup_epochs", "workers"):
        value = config[key]
        if type(value) is not int or value < (1 if key in ("epochs", "batch_size", "validation_batch_size") else 0):
            raise ValueError(f"Invalid {key}")
    if config["batch_size"] < 2 or config["validation_batch_size"] < 2:
        raise ValueError("Batch sizes must be >=2")
    draws = config["draws_per_epoch"]
    if draws is not None and (type(draws) is not int or draws < 2):
        raise ValueError("draws_per_epoch must be null or an integer >=2")
    for key in ("learning_rate", "minimum_learning_rate", "weight_decay", "temperature",
                "embedding_weight", "auxiliary_kd_weight", "direct_ce_weight", "direct_kd_weight"):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"Invalid {key}")
    if not 0 < config["minimum_learning_rate"] <= config["learning_rate"] or config["temperature"] <= 0:
        raise ValueError("Invalid learning-rate bounds or temperature")
    if not math.isclose(config["direct_ce_weight"] + config["direct_kd_weight"], 1.):
        raise ValueError("Direct-KD coefficients must sum to one")
    if type(config["use_fusion"]) is not bool or config["precision"] not in ("fp32", "bf16"):
        raise ValueError("Invalid FUSION/precision setting")
    if not isinstance(config["model"], dict):
        raise ValueError("model must be a dictionary")
    if config["workers"] != 0:
        raise ValueError("This portable sharded reader currently uses workers=0")
    return config


def read_config(path):
    given = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(given) - set(DEFAULT):
        raise ValueError(f"Unknown configuration keys: {set(given) - set(DEFAULT)}")
    return validate(dict(deepcopy(DEFAULT), **given))


def teachers(stage, config):
    if stage == "DirectKD":
        return ["OFFLINE"]
    if stage not in LADDER:
        return []
    return ["OFFLINE", "CONCAT"] + (["FUSION"] if config["use_fusion"] else []) + list(LADDER[:LADDER.index(stage)])


def stages(config):
    return ["OFFLINE", "M0HLT", "CONCAT"] + (["FUSION"] if config["use_fusion"] else []) + ["DirectKD", *LADDER]


def learning_rate(progress, config):
    warm = config["warmup_epochs"]
    if warm and progress <= warm:
        return config["learning_rate"] * progress / warm
    span = max(config["epochs"] - warm, 1)
    fraction = min(1., max(0., (progress - warm) / span))
    return config["minimum_learning_rate"] + .5 * (config["learning_rate"] - config["minimum_learning_rate"]) * (1 + math.cos(math.pi * fraction))
