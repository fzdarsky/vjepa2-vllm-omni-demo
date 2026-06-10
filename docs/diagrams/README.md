# Architecture Diagrams

SVG diagrams documenting the V-JEPA 2 integration into vLLM-Omni.

## Generating Diagrams

Diagrams are authored in [D2](https://d2lang.com/) and compiled to SVG.

```bash
# Install D2
brew install d2

# Generate a single diagram (SVG and PNG) with ELK layout
d2 --layout elk --theme 0 01-data-flow.d2 01-data-flow.svg
d2 --layout elk --theme 0 01-data-flow.d2 01-data-flow.png

# Generate all diagrams (both formats)
for f in [0-9]*.d2; do
  d2 --layout elk --theme 0 "$f" "${f%.d2}.svg"
  d2 --layout elk --theme 0 "$f" "${f%.d2}.png"
done
```

**Note**: Theme 0 is the neutral/light theme with white background and black text. PNG export requires Playwright (auto-downloaded on first use).

## Visual Language

| Layer | Color | Hex | Usage |
|-------|-------|-----|-------|
| vLLM-Omni | Green | `#16a34a` / `#dcfce7` | Stage Graph, Connectors, Orchestrator |
| V-JEPA | Orange | `#ea580c` / `#ffedd5` | Encoder, Predictor, FrameBuffer, IOProcessor |
| Future (AC/RL) | Purple | `#9333ea` / `#f3e8ff` | Action conditioning, state, RL (dashed) |
| Tensors | Gray | `#6b7280` / `#f3f4f6` | Tensor shape annotations |

## Diagrams

| File | Purpose |
|------|---------|
| `_base.d2` | Shared styles (import with `...@_base.d2`) |
| `00-nomenclature` | Color/shape conventions and visual language |
| `01-vllm-architecture` | Base vLLM + vLLM-Omni architecture |
| `02-vllm-jepa-architecture` | Full architecture with V-JEPA extensions |
| `03-timing-diagram` | Stride=8 overlap strategy with async_chunk |
| `04-component-mapping` | vjepa2-demo → vLLM-Omni component mapping |
| `05-interface-boundaries` | IOProcessor vs Stage Graph responsibilities |

## Incremental Layering

Diagrams support progressive disclosure:
1. **vLLM base** (blue) — Core vLLM components
2. **vLLM-Omni delta** (green) — Stage Graph, Connectors
3. **V-JEPA delta** (orange) — Encoder, Predictor, FrameBuffer
4. **Future** (purple, dashed) — Action conditioning, RL
