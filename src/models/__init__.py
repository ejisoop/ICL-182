from dataclasses import replace

from .common import ModelConfig, LayerStackLM
from .pure_deltanet import build_pure
from .hybrid import build_hybrid, placement_to_layer


def build_model(arch: str, cfg: ModelConfig):
    if arch == "transformer":
        return LayerStackLM(replace(cfg, attn_layers=list(range(cfg.n_layers))))
    if arch == "pure":
        return build_pure(cfg)
    if arch.startswith("multi_"):  # e.g. multi_4_6: attention at layers 4 and 6 (§28)
        idx = [int(x) for x in arch.split("_")[1:]]
        m = LayerStackLM(replace(cfg, attn_layers=idx))
        assert m.attention_layer_indices() == sorted(idx)
        return m
    if arch.startswith("hybrid_"):
        return build_hybrid(cfg, arch.split("_", 1)[1])
    raise ValueError(arch)
