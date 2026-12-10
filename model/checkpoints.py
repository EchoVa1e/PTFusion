import re
from collections.abc import Mapping
from pickle import UnpicklingError

import torch


def read_weights(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (UnpicklingError, EOFError) as error:
        raise ValueError(f"Could not read tensor weights from {path}.") from error
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"{path} must contain a PyTorch state dictionary.")
    state_dict = checkpoint.get("model", checkpoint)
    if not isinstance(state_dict, Mapping) or any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in state_dict.items()
    ):
        raise TypeError(
            f"{path} must contain a state dictionary mapping names to tensors."
        )
    weights = {
        name.removeprefix("module."): value for name, value in state_dict.items()
    }
    if len(weights) != len(state_dict):
        raise ValueError(f"{path} contains duplicate parameter names.")
    return weights


def load_fusion_weights(model, path):
    weights = read_weights(path)
    # Older checkpoints stored projections and a class token absent from the forward graph.
    legacy_projection = re.compile(
        r"blocks_PTTR\.\d+\.hf_linears\.5\.(?:weight|bias)|decoder_blocks_PTTR\.\d+\.dimExpand\.weight"
    )
    weights = {
        name: value
        for name, value in weights.items()
        if name not in {"cls_token", "dimReduction.weight"}
        and not legacy_projection.fullmatch(name)
    }
    expected = model.state_dict().keys()
    missing = sorted(expected - weights.keys())
    unexpected = sorted(weights.keys() - expected)
    if missing or unexpected:
        raise ValueError(
            f"{path} is incompatible with PTFusion. "
            f"Missing tensors ({len(missing)}): {', '.join(missing[:5]) or 'none'}. "
            f"Unexpected tensors ({len(unexpected)}): {', '.join(unexpected[:5]) or 'none'}."
        )
    model.load_state_dict(weights)


def initialize_from_mae(model, path, *, resume_weights=None):
    weights = read_weights(path)
    weights.pop("cls_token", None)
    weights.pop("mask_token", None)
    if resume_weights:
        load_fusion_weights(model, resume_weights)
    else:
        incompatible = model.load_state_dict(weights, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                f"Unexpected MAE weights in {path}: {incompatible.unexpected_keys}"
            )

    for name, parameter in model.named_parameters():
        if name in weights:
            parameter.requires_grad_(False)
