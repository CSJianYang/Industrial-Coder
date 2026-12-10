"""Convert the loss-preserving recipe to the public Swift command-line API."""
import json
from pathlib import Path


def trainer_argv(config):
    effective = dict(config)
    mtp_layers = effective.get("mtp_num_layers")
    if mtp_layers is None or mtp_layers == "auto":
        model = json.loads((Path(effective["model"]) / "config.json").read_text())
        text = model.get("text_config", model)
        mtp_layers = text.get("mtp_num_hidden_layers", text.get("num_nextn_predict_layers", 0))
    if type(mtp_layers) is not int or mtp_layers < 0:
        raise ValueError("Expected a non-negative integer MTP layer count")
    effective["mtp_num_layers"] = mtp_layers
    if effective.get("truncation_strategy") == "raise":
        if effective.get("strict") is not True or effective.get("packing") is not True:
            raise ValueError("Legacy raise policy requires strict audited packing")
        # Swift's public 'delete' policy selects template 'raise'. The custom
        # mmap dataset bypasses filtering, and strict packing rejects oversized rows.
        effective["truncation_strategy"] = "delete"
    result = []
    for key, value in effective.items():
        if value is None:
            continue
        value = str(value).lower() if isinstance(value, bool) else str(value)
        result.extend(["--" + key, value])
    return result

def validate_trainer_argv(config):
    from transformers import HfArgumentParser
    from swift.megatron.arguments import MegatronSftArguments
    parser = HfArgumentParser(MegatronSftArguments)
    parsed, remaining = parser.parse_known_args(trainer_argv(config))
    if remaining:
        raise ValueError("Unknown training arguments: " + repr(remaining))
    if parsed.strict is not True or parsed.truncation_strategy != "delete":
        raise ValueError("Expected strict non-truncating training")
    return parsed
