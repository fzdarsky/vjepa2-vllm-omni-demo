#!/usr/bin/env python3
"""Validate multi-head serving path: head extraction, routing, inference."""
import sys
sys.path.insert(0, "/workspace/vllm-omni")

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}")

# === Setup: Load model and extract two heads ===
print("\n=== Setup: Load Model ===")
from transformers import AutoModelForVideoClassification, AutoVideoProcessor
from vllm_omni.model_executor.models.vjepa.encoder import ClassificationHead

model_id = "facebook/vjepa2-vitl-fpc16-256-ssv2"
model = AutoModelForVideoClassification.from_pretrained(model_id, trust_remote_code=True)
processor = AutoVideoProcessor.from_pretrained(model_id, trust_remote_code=True)
print(f"Model loaded: {model.config.num_labels} labels, hidden={model.config.hidden_size}")

# === Test 1: Default head extraction ===
print("\n=== Test 1: Default Head Extraction ===")
default_head = ClassificationHead.from_hf_model(model, name="default")
print(f"Default head: {default_head.num_labels} labels")

# === Test 2: Save and reload head from checkpoint ===
print("\n=== Test 2: Head Checkpoint Save/Load ===")
with tempfile.TemporaryDirectory() as tmpdir:
    # Save head
    head_state = {}
    for key, value in model.state_dict().items():
        if key.startswith("pooler.") or key.startswith("classifier."):
            head_state[key] = value
    checkpoint_path = Path(tmpdir) / "ssv2_head.pt"
    torch.save(head_state, checkpoint_path)

    labels_path = Path(tmpdir) / "labels.json"
    labels_path.write_text(json.dumps(model.config.id2label))

    # Load head via the same mechanism as _load_heads
    from copy import deepcopy
    import torch.nn as nn

    loaded_state = torch.load(checkpoint_path, weights_only=True)
    pooler = deepcopy(model.pooler)
    classifier = nn.Linear(model.config.hidden_size, model.config.num_labels)

    pooler_state = {k.removeprefix("pooler."): v for k, v in loaded_state.items() if k.startswith("pooler.")}
    classifier_state = {k.removeprefix("classifier."): v for k, v in loaded_state.items() if k.startswith("classifier.")}
    pooler.load_state_dict(pooler_state)
    classifier.load_state_dict(classifier_state)

    label_map = {int(k): v for k, v in json.loads(labels_path.read_text()).items()}

    loaded_head = ClassificationHead(
        pooler=pooler,
        classifier=classifier,
        hidden_size=model.config.hidden_size,
        num_labels=model.config.num_labels,
        label_map=label_map,
        name="ssv2_loaded",
    )
    print(f"Loaded head: {loaded_head.num_labels} labels, {len(loaded_head.label_map)} label names")

    # === Test 3: Both heads produce identical output ===
    print("\n=== Test 3: Head Output Consistency ===")
    dummy_frames = [np.zeros((256, 256, 3), dtype=np.uint8)] * 16
    inputs = processor(dummy_frames, return_tensors="pt")
    pixel_key = "pixel_values_videos" if "pixel_values_videos" in inputs else "pixel_values"
    pixel_values = inputs[pixel_key]

    with torch.no_grad():
        encoder_out = model.vjepa2(pixel_values)
        logits_default = default_head(encoder_out.last_hidden_state)
        logits_loaded = loaded_head(encoder_out.last_hidden_state)

    # Should be identical (same weights)
    max_diff = (logits_default - logits_loaded).abs().max().item()
    print(f"Max logit difference: {max_diff:.2e}")
    assert max_diff < 1e-5, f"Heads should produce identical output, got diff={max_diff}"
    print("Outputs match!")

    # === Test 4: Full model vs head-only path consistency ===
    print("\n=== Test 4: Full Model vs Head-Only Path ===")
    with torch.no_grad():
        full_outputs = model(pixel_values)
        full_logits = full_outputs.logits

    max_diff_full = (full_logits - logits_default).abs().max().item()
    print(f"Max logit difference (full vs head-only): {max_diff_full:.2e}")
    assert max_diff_full < 1e-5, f"Full and head-only paths should match, got diff={max_diff_full}"
    print("Full model and head-only paths produce identical results!")

    # === Test 5: Label map works ===
    print("\n=== Test 5: Label Routing ===")
    probs = torch.softmax(logits_loaded[0], dim=-1)
    top3 = torch.topk(probs, k=3)
    for idx, prob in zip(top3.indices.tolist(), top3.values.tolist()):
        label = loaded_head.label_map.get(idx, f"class_{idx}")
        print(f"  {label}: {prob:.4f}")

print("\n=== All Serving Tests Passed ===")
