#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Split a monolithic V-JEPA 2 checkpoint into encoder + head.

Extracts the pooler and classifier weights from a full
VJEPA2ForVideoClassification checkpoint and saves them as a standalone
head checkpoint that can be loaded independently via VJepa2Encoder.load_head().

Usage:
    # Split from HuggingFace model
    python scripts/split_vjepa_head.py facebook/vjepa2-vitl-fpc16-256-ssv2 \
        --output heads/ssv2/ --name ssv2

    # Split from local checkpoint
    python scripts/split_vjepa_head.py /path/to/model \
        --output heads/custom/ --name custom
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def split_head(
    model_id: str,
    output_dir: Path,
    name: str,
) -> dict:
    """Extract pooler + classifier from a full model and save as head checkpoint."""
    from transformers import AutoModelForVideoClassification

    print(f"Loading model: {model_id}")
    model = AutoModelForVideoClassification.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    config = model.config
    hidden_size = config.hidden_size
    num_labels = config.num_labels
    id2label = getattr(config, "id2label", {})

    # Extract head weights (pooler.* + classifier.*)
    head_state = {}
    full_state = model.state_dict()
    for key, value in full_state.items():
        if key.startswith("pooler.") or key.startswith("classifier."):
            head_state[key] = value

    pooler_params = sum(
        v.numel() for k, v in head_state.items() if k.startswith("pooler.")
    )
    classifier_params = sum(
        v.numel() for k, v in head_state.items() if k.startswith("classifier.")
    )
    total_params = pooler_params + classifier_params

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save weights
    weights_path = output_dir / "head.pt"
    torch.save(head_state, weights_path)

    # Save metadata
    metadata = {
        "name": name,
        "backbone_model": model_id,
        "hidden_size": hidden_size,
        "num_labels": num_labels,
        "id2label": {str(k): v for k, v in id2label.items()},
        "pooler_params": pooler_params,
        "classifier_params": classifier_params,
        "total_params": total_params,
        "keys": list(head_state.keys()),
    }
    meta_path = output_dir / "head_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2))

    print(f"Head saved to {output_dir}/")
    print(f"  Pooler:     {pooler_params:>12,} params")
    print(f"  Classifier: {classifier_params:>12,} params")
    print(f"  Total:      {total_params:>12,} params")
    print(f"  Labels:     {num_labels}")
    print(f"  Hidden:     {hidden_size}")

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Split V-JEPA 2 model into encoder + head",
    )
    parser.add_argument(
        "model_id",
        help="HuggingFace model ID or local path",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output directory for head checkpoint",
    )
    parser.add_argument(
        "--name", "-n",
        default="default",
        help="Name for this head (default: 'default')",
    )

    args = parser.parse_args()
    split_head(args.model_id, args.output, args.name)


if __name__ == "__main__":
    main()
