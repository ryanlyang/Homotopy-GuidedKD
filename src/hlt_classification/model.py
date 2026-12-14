"""Native installed-Weaver model with removable teacher-specific heads."""
from copy import deepcopy
import importlib
import torch
from torch import nn

CONFIG = dict(input_dim=17, num_classes=6, pair_input_dim=4,
              use_pre_activation_pair=False, embed_dims=[128, 512, 128],
              pair_embed_dims=[64, 64, 64], num_heads=8, num_layers=8,
              block_params=None, num_cls_layers=2,
              cls_block_params=dict(dropout=0., attn_dropout=0., activation_dropout=0.),
              fc_params=[], activation="gelu", trim=False, for_inference=False)


def model_config(overrides=None):
    result = deepcopy(CONFIG)
    overrides = overrides or {}
    if set(overrides) - set(CONFIG):
        raise ValueError("Unknown model configuration key")
    result.update(overrides)
    if any(result[k] != CONFIG[k] for k in ("input_dim", "num_classes", "fc_params", "trim", "for_inference")):
        raise ValueError("Input, classifier and nontruncating model interface must stay fixed")
    return result


def load_weaver():
    try:
        return importlib.import_module("weaver.nn.model.ParticleTransformer").ParticleTransformer
    except ImportError as exc:
        raise ImportError("Install the project dependencies, including weaver-core==0.5.3") from exc


class Classifier(nn.Module):
    def __init__(self, teacher_names=(), *, overrides=None, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.mod = load_weaver()(**model_config(overrides))
        self.width = self.mod.fc[0].in_features
        self.embedding_heads = nn.ModuleDict()
        self.logit_heads = nn.ModuleDict()
        for i, teacher in enumerate(teacher_names):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 10000 + i)
                self.embedding_heads[teacher] = nn.Sequential(nn.Linear(self.width, self.width), nn.GELU(), nn.Linear(self.width, self.width))
                self.logit_heads[teacher] = nn.Linear(self.width, 6)

    def forward(self, features, vectors, mask, *, auxiliary=False):
        captured = []
        handle = self.mod.fc.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        try:
            logits = self.mod(features, v=vectors, mask=mask)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one native classifier embedding")
        h = captured[0]
        emb, soft = {}, {}
        if auxiliary:
            with torch.autocast(device_type=h.device.type, enabled=False):
                emb = {t: head(h.float()) for t, head in self.embedding_heads.items()}
                soft = {t: head(h.float()) for t, head in self.logit_heads.items()}
        return logits, h, emb, soft

    def native_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                if not k.startswith(("embedding_heads.", "logit_heads."))}

    def no_weight_decay(self):
        return {"mod.cls_token"}


def new_model(stage, config, teacher_names=()):
    if stage == "FUSION":
        if config["model"]:
            raise ValueError("Optional FUSION uses the full paper architecture")
        from .fusion import FusionTeacher
        torch.manual_seed(config["seed"])
        return FusionTeacher(context_initialization_seed=config["seed"] + 200000)
    return Classifier(teacher_names, overrides=config["model"], seed=config["seed"])


def forward(model, batch, stage, *, auxiliary=False):
    keys = ("features", "vectors", "mask")
    if stage == "FUSION":
        captured = []
        handle = model.primary_mod.fc.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        try:
            logits = model(*(batch[k] for k in keys), *(batch["context_" + k] for k in keys))
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected one fused teacher embedding")
        return logits, captured[0], {}, {}
    return model(*(batch[k] for k in keys), auxiliary=auxiliary)
