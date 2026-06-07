# Plan: Route V-JEPA 2 Through Engine with FeedForwardEngine

## Context

Our `OmniOpenAIServingWorld` loads a second HF model and bypasses the engine entirely. This wastes GPU memory, makes benchmarks non-representative, and can't upstream. We need to route inference through the engine while:

1. **Minimizing end-to-end latency** via zero-copy GPU decode (NVDEC, DMA-BUF)
2. **Aligning with Session Management RFC #1987 and OpenPI/DreamZero patterns**
3. **Using the right engine type** — not shoehorning into DiffusionEngine

## Why Not DiffusionEngine

DiffusionEngine is architecturally incompatible:
- Assumes iterative denoising (noise schedules, timesteps, trajectory tracking)
- No session state (frame/action buffers)
- Output format locked to `DiffusionOutput` (pixel images + latent trajectory)
- `num_inference_steps=1` works technically but adds ~10-15% overhead from unused diffusion machinery (cache refresh, step validation)
- RFC #2727 already proposed `ReconstructionEngine` for this exact gap — vLLM-Omni team recognizes DiffusionEngine isn't right for non-iterative models

## Recommended: FeedForwardEngine (aligned with RFC #2727)

RFC #2727 proposes `ReconstructionEngine` for VGGT (3D reconstruction) — a feed-forward, non-iterative engine. Our need is the same pattern. Rather than creating a competing abstraction, we align with and generalize RFC #2727 under the name `FeedForwardEngine` — suitable for any single-pass model (V-JEPA, VGGT, MAE, DINO, etc.).

A lightweight engine (~500 lines) that reuses vLLM-Omni's executor RPC and worker infrastructure but removes diffusion coupling:

```
FeedForwardEngine
├── Scheduler: NoOp (always dispatch, no stepping)
├── Executor: Reuses DiffusionExecutor's RPC (collective_rpc → worker)
├── Worker: Reuses DiffusionWorker's execute_model → model_runner pattern
├── ModelRunner: pipeline.forward(request) → FeedForwardOutput
└── SessionState: Frame buffer, action history, latent cache (RFC #1987 prep)
```

Key differences from DiffusionEngine:

- No noise/timestep logic
- Output type: extensible (embeddings, logits, latent predictions)
- Session-aware: request carries `session_id`, engine maintains per-session state
- Single forward pass per request — no step scheduling
- Supports batched candidate evaluation (for planner loops)

## Data Flow: Zero-Copy GPU Path

### Streaming sessions (primary path)

```
Video source (file, RTSP, MoQ camera)
    ↓
VisionIOProcessor (GStreamer subprocess)
    ├── NVDEC/VA-API hardware decode → GPU memory
    ├── DMA-BUF zero-copy import to CUDA tensor
    ├── GStreamer videoscale + videoconvert on GPU
    └── appsink → on_frame_callback
    ↓
OmniConnector (SharedMemory / DMA-BUF handoff)
    ↓
FrameBuffer (temporal accumulation, stride-based clip extraction)
    ↓ clip ready (16 frames, stride 8)
serving_world.py: yield clip as StreamingInput
    ↓
AsyncOmni.generate(prompt=streaming_clip_generator, ...)
    ↓
FeedForwardEngine.step(request)
    ↓
SinglePassExecutor.execute_request()
    ↓ collective_rpc
SinglePassWorker.execute_model()
    ↓
VJepa2Encoder.forward(pixel_values)
    ├── input_preprocess (AutoVideoProcessor, already on GPU via DMA-BUF)
    ├── jepa_encode (ViT encoder)
    ├── jepa_pool (attentive pooling)
    └── output_postprocess (softmax, top-k)
    ↓
FeedForwardOutput(predictions=[...], latent_embedding=tensor)
    ↓
OmniRequestOutput(multimodal_output={"predictions": [...], "embedding": ...})
    ↓
serving_world.py: queue_prediction → SSE stream
```

### Key zero-copy decisions

1. **Decode → GPU:** GStreamer NVDEC decodes directly to GPU memory. DMA-BUF import creates a CUDA tensor without CPU round-trip. This is already implemented in `gstreamer.py`.

2. **GPU → Engine:** The OmniConnector currently uses SHM (CPU shared memory). For zero-copy, we should pass the CUDA tensor pointer directly to the engine when both run on the same GPU. This is an optimization we can do in a follow-up — for now, the SHM path works but copies through CPU.

3. **Preprocessing on GPU:** `AutoVideoProcessor` currently runs on CPU (numpy). Moving normalization and resize to GPU (via torchvision transforms or DALI) eliminates the CPU→GPU copy. This is the highest-impact latency optimization after engine routing, but can be done independently.

### Single-shot classification (/v2/infer)

Routes through the **same session path** as streaming — no parallel CPU-decode infrastructure. The `/v2/infer` endpoint becomes a thin wrapper:

1. Upload video to storage (already implemented)
2. Create ephemeral session with the uploaded file URI
3. Stream all predictions, collect them
4. Delete session, return collected predictions as JSON

This eliminates PyAV as a parallel decode path. All video goes through GStreamer (NVDEC on NVIDIA, VA-API on Intel). The overhead of session create/delete for a single video is <1ms — negligible compared to inference.

## Session Management Alignment (RFC #1987 / RFC #3745)

### Current session model (serving_world.py)

Our `Session` dataclass already tracks:
- `session_id`, `status`, `config` (num_frames, stride, ttl)
- `source` (file, RTSP, V4L2, MoQ camera)
- `_vision_processor`, `_frame_connector`, `_frame_consumer_task`
- `predictions_count`, `frames_processed`

### Alignment with RFC #1987

RFC #1987 defines: `create_session → add_frames → predict → delete_session`. Our API already matches:
- `POST /v1/world/session` → create (source config)
- `GET /v1/world/session/{id}/predictions` → SSE stream
- `DELETE /v1/world/session/{id}` → cleanup

What we add: the engine request ID maps 1:1 to a session. The session's lifetime = the streaming engine request's lifetime. Session state (FrameBuffer, action history) lives in `FeedForwardEngine`'s per-request state, not in serving_world.py.

### Alignment with OpenPI/DreamZero

OpenPI passes observations via `extra_args` in sampling params. We do the same:

```python
WorldSamplingParams:
    session_id: str
    head: str | None          # classification head selection
    top_k: int                # predictions to return
    action: Tensor | None     # for V-JEPA 2-AC
    reset: bool               # session initialization
    extra_args: dict           # extensible
```

The key parallel: OpenPI's `robot_obs` ↔ our `pixel_values`. OpenPI's `reset` ↔ our session creation. OpenPI's `session_id` ↔ our session ID.

### Future: V-JEPA 2-AC action-conditioned loop with planner

```
Planner (engine client) ←──── latent predictions
      ↓ N candidate actions (batched)
FeedForwardEngine (per-session state):
  ├── encoder(frames) → latent_embedding (cached per clip)
  ├── predictor(latent_embedding, action_i) → predicted_latent_i  [×N, batched]
  └── output: N predicted latents + scores
      ↓
Planner: argmax(score) → best action → actuator
```

The planner runs as an engine client, not as part of the engine. It submits N candidate actions as a **batch request** against the current session's cached latent embedding. The engine's scheduler batches these N forward passes efficiently on the GPU. This is the same pattern as beam search in LLM decoding — multiple candidates evaluated in parallel.

The predictor stage can be:

- A second forward pass in the same FeedForwardEngine request (sequential, Phase 1)
- A separate stage in a multi-stage pipeline (when Stage 1 support is added, Phase 2)
- Batched candidate evaluation within a single engine step (for MPC/tree search planners)

## Implementation Steps

### Step 1: Create FeedForwardEngine skeleton

- New module: `vllm_omni/feed_forward/`
- `engine.py`: Simplified busy loop (schedule→execute→output, no stepping)
- `worker.py`: `execute_model(req)` → `model.forward(pixel_values)` → `FeedForwardOutput`
- `executor.py`: Reuse `MultiprocDiffusionExecutor` patterns for RPC
- `request.py`: `WorldSamplingParams`, `OmniWorldRequest`, `FeedForwardOutput`
- Align naming and interfaces with RFC #2727's `ReconstructionEngine` where possible

### Step 2: Wire FeedForwardEngine into AsyncOmni
- Register `JEPA_ENCODER` stage type → uses `FeedForwardEngine` (not DiffusionEngine)
- Route `engine_client.generate()` calls with world model requests to Stage 0

### Step 3: Refactor serving_world.py

- Remove `_load_vjepa_model()` — no more duplicate model
- Remove `_run_clip_inference_sync()` — inference goes through engine
- `_consume_frames()`: yield clips as `StreamingInput` to engine
- `infer_video()`: create ephemeral session, collect predictions, return JSON
- Remove PyAV dependency from serving_world — all decode via GStreamer
- Keep `VisionIOProcessor`, `FrameBuffer`, `OmniConnector` — they feed into the engine

### Step 4: Adapt VJepa2Encoder for engine invocation
- `forward()` receives `pixel_values` from engine's input staging
- Returns logits in `FeedForwardOutput` format
- Multi-head routing via `WorldSamplingParams.head`

### Step 5: Update benchmarks
- Re-run all benchmarks — now measuring actual engine path
- Compare GB10 vs L4 to see if bimodality persists through the engine

## Files

| File | Change |
|------|--------|
| `vllm_omni/feed_forward/` (new) | FeedForwardEngine, worker, executor, request types |
| `vllm_omni/entrypoints/openai/serving_world.py` | Remove HF model + PyAV, route all through engine via sessions |
| `vllm_omni/entrypoints/async_omni.py` | Route JEPA stage to FeedForwardEngine |
| `vllm_omni/config/stage_config.py` | Register JEPA_ENCODER → FeedForwardEngine |
| `vllm_omni/config/pipeline_registry.py` | Map "vjepa2" pipeline → FeedForwardEngine stages |
| `vllm_omni/model_executor/models/vjepa/encoder.py` | Adapt forward() for engine input |

## Design Decisions

1. **Streaming input model:** A session is a single long-running engine request. Clips are fed as `AsyncGenerator[StreamingInput]`, matching the `realtime_connection` pattern. The engine manages session lifecycle.

2. **Single-shot through sessions:** `/v2/infer` creates an ephemeral session, streams predictions, deletes session, returns JSON. No parallel PyAV decode path — all video goes through GStreamer (hardware decode).

3. **Preprocessing location:** `AutoVideoProcessor` runs in the serving layer before engine submission (Phase 1). Migration to GPU-side preprocessing (torchvision on CUDA or DALI) is a follow-up optimization.

4. **Planner as engine client:** For V-JEPA 2-AC, the planner submits batched candidate actions to the engine. The engine evaluates them in parallel on the GPU. The planner is a client loop, not part of the engine.

5. **Align with RFC #2727:** Name the engine `FeedForwardEngine` as a generalization of RFC #2727's `ReconstructionEngine`. Propose this generalization upstream.

## Open Questions

1. **Stage routing:** Does vLLM-Omni automatically route to Stage 0 for non-diffusion models, or does it need explicit configuration?
2. **Output format:** Should the engine return raw logits or postprocessed predictions?
3. **RFC #2727 status:** Is `ReconstructionEngine` close to merging? Should we wait and adapt it, or build now and align retroactively?

## Verification

1. Single-shot: `POST /v2/models/vjepa2/infer` → same predictions as before (now via ephemeral session)
2. Streaming: session API → same inter-prediction latency profile
3. GPU memory: `nvidia-smi` shows one model copy, not two
4. Benchmark: re-run `benchmark.run` and `benchmark_session` on spark-2 + EC2
5. Bimodality: check if engine path is stable on GB10 (the key open question)
6. L4 regression: verify no regression on EC2 g6.xlarge
