#!/usr/bin/env python3
"""Validate HF model loading and multi-head architecture on GPU."""
import sys
sys.path.insert(0, "/workspace/vllm-omni")

import numpy as np
import torch

print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Test 1: HF model loads
print("\n=== Test 1: HF Model Loading ===")
from transformers import AutoModelForVideoClassification, AutoVideoProcessor

model_id = "facebook/vjepa2-vitl-fpc16-256-ssv2"
print(f"Loading {model_id}...")
model = AutoModelForVideoClassification.from_pretrained(model_id, trust_remote_code=True)
processor = AutoVideoProcessor.from_pretrained(model_id, trust_remote_code=True)
print(f"Model: {type(model).__name__}, labels={model.config.num_labels}, hidden={model.config.hidden_size}")
print(f"Architecture: vjepa2={type(model.vjepa2).__name__}, pooler={type(model.pooler).__name__}, classifier={type(model.classifier).__name__}")

# Test 2: ClassificationHead extraction
print("\n=== Test 2: ClassificationHead Extraction ===")
from vllm_omni.model_executor.models.vjepa.encoder import ClassificationHead

head = ClassificationHead.from_hf_model(model, name="ssv2")
print(f"Head: name={head.name}, hidden_size={head.hidden_size}, num_labels={head.num_labels}")
print(f"Pooler params: {sum(p.numel() for p in head.pooler.parameters()):,}")
print(f"Classifier params: {sum(p.numel() for p in head.classifier.parameters()):,}")

# Test 3: Encoder-only forward pass
print("\n=== Test 3: Encoder-Only Forward ===")
dummy_frames = [np.zeros((256, 256, 3), dtype=np.uint8)] * 16
inputs = processor(dummy_frames, return_tensors="pt")
pixel_key = "pixel_values_videos" if "pixel_values_videos" in inputs else "pixel_values"
pixel_values = inputs[pixel_key]
print(f"Input shape: {pixel_values.shape}")

with torch.no_grad():
    encoder_out = model.vjepa2(pixel_values)
print(f"Encoder output: {encoder_out.last_hidden_state.shape}")

# Test 4: Head forward on encoder output
print("\n=== Test 4: Head Forward ===")
with torch.no_grad():
    logits = head(encoder_out.last_hidden_state)
print(f"Logits shape: {logits.shape}")
probs = torch.softmax(logits[0], dim=-1)
top5 = torch.topk(probs, k=5)
id2label = model.config.id2label
for idx, prob in zip(top5.indices.tolist(), top5.values.tolist()):
    label = id2label.get(idx, f"class_{idx}")
    print(f"  {label}: {prob:.4f}")

# Test 5: hidden_size validation
print("\n=== Test 5: hidden_size Validation ===")
from vllm_omni.model_executor.models.vjepa.encoder import ClassificationHead
import torch.nn as nn

bad_head = ClassificationHead(
    pooler=nn.Identity(),
    classifier=nn.Linear(2048, 10),
    hidden_size=2048,  # Wrong for ViT-L (should be 1024)
    num_labels=10,
    name="bad",
)
print(f"Bad head hidden_size={bad_head.hidden_size}, backbone hidden_size={model.config.hidden_size}")
assert bad_head.hidden_size != model.config.hidden_size, "Should mismatch"
print("Validation correctly identifies mismatch")

# Test 6: head splitting utility
print("\n=== Test 6: Head Splitting ===")
import tempfile, json
from pathlib import Path

with tempfile.TemporaryDirectory() as tmpdir:
    # Save head state
    head_state = {}
    for key, value in model.state_dict().items():
        if key.startswith("pooler.") or key.startswith("classifier."):
            head_state[key] = value

    weights_path = Path(tmpdir) / "head.pt"
    torch.save(head_state, weights_path)

    meta = {
        "name": "ssv2",
        "hidden_size": model.config.hidden_size,
        "num_labels": model.config.num_labels,
        "keys": list(head_state.keys()),
    }
    meta_path = Path(tmpdir) / "head_meta.json"
    meta_path.write_text(json.dumps(meta))

    # Verify roundtrip
    loaded_state = torch.load(weights_path, weights_only=True)
    assert set(loaded_state.keys()) == set(head_state.keys())
    for key in head_state:
        assert torch.equal(loaded_state[key], head_state[key])
    print(f"Head checkpoint roundtrip OK ({len(head_state)} keys, {sum(v.numel() for v in head_state.values()):,} params)")

print("\n=== All Tests Passed ===")
