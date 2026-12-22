# ComfyUI-llama-cpp_vlm

A ComfyUI custom node suite for running large language models and vision-language models locally, built on [llama.cpp](https://github.com/ggerganov/llama.cpp) through the [llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) fork. It loads GGUF models and vision projectors, handles chat formatting and thinking-mode control per model family, and supports speculative decoding for faster generation.

![Preview](img/preview.png)

## Features

### Multi-image and video workflows

- **Dynamic sockets** — up to 9 image inputs (`image_0`–`image_8`) and 9 video-frame inputs (`video_0`–`video_8`), expanded from the canvas as needed.
- **Placeholder interleaving** — reference images inline in a prompt with tags such as `<Picture 1>`, `<Picture 2>`, `<image_0>`, or `<image_1>`. Visual tokens are placed at the exact placeholder positions.
- **High-resolution input** — images are processed at up to `max_size = 4096` without forced downscaling.

### Model support

Dedicated chat handlers, with thinking and non-thinking variants where a model family supports them, for multimodal and text-only inference:

| Family | Handlers | Notes |
| --- | --- | --- |
| Gemma 4 (12B, 31B) | `Gemma4`, `Gemma4-Thinking` | Automatic non-causal attention batching (`n_ubatch >= 2048`) |
| Qwen 3.5 / 3.6 / 3.8 | `Qwen3.5`, `Qwen3.6`, `Qwen3.8` (+ `-Thinking`), `Qwen3-VL`, `Qwen2.5-VL` | Thinking on/off with block redaction for non-thinking variants |
| Qwen 4 (Qwen4-35B-A3B) | `Qwen4`, `Qwen4-Thinking` | `llama-cpp-python` 0.4.10+. Split-GGUF PLE shards (`model_shards`), MoE CPU offload (`n_cpu_moe`), MTP drafting |
| Inkling 2 Mini | `Inkling2`, `Inkling2-Thinking` | `llama-cpp-python` 0.4.9+. Custom Jinja2 chat template, `reasoning_effort` toggle (`"none"` / `"high"`), DFlash2 / DSpark |
| Muse Glimmer 1.5 | `MuseGlimmer1.5`, `MuseGlimmer1.5-Thinking` | `llama-cpp-python` 0.4.11+. Official chat template embedded; images as `< \|patch\|>`, video as `< \|video\|>`; non-thinking uses `reasoning_effort="low"` with `assistant to self` redaction, thinking uses `"xhigh"` |
| OCR and specialized | `MiniCPM-v4.5`, `MiniCPM-v4.6`, `Qwen3-ASR`, `GLM-4.6V` | Native handlers |

### Speculative decoding and performance

- **Modes** — `speculative_mode` supports `auto`, `NGRAM`, `DFlash`, `DFlash2`, `LiliCorr`, `DSpark`, `MTP`, and `Eagle3`, with a dedicated draft model sidecar selection.
- **Multimodal guard** — engines are checked for `supports_predecoded_media`; capable engines (N-gram, MTP, DFlash family) accelerate image and video chat, while text-only drafts are bypassed automatically to avoid KV cache mismatches.
- **Flash Attention** (`flash_attn`) — reduces KV cache VRAM by 50–70% on long contexts (16k–128k).
- **Quantized KV cache** (`kv_cache_type`) — `f16`, `q8_0`, or `q4_0`, saving up to 75% VRAM on large-context workflows.

Key upstream milestones this fork builds on:

| llama-cpp-python | What it added here |
| --- | --- |
| 0.4.3 | MTP in MTMD multimodal image chat |
| 0.4.5 | Native LiliCorr block decoding |
| 0.4.6 | Native device feature transfers for DFlash/DSpark; optimized Gemma 4 MTP prefill |
| 0.4.7 | NextN device hidden-state transfer for non-shared MTP; Gemma 4 assistant multimodal prefill |
| 0.4.8 | Explicit `DFlash2` / `LiliCorr` routing; llama.cpp 1.0 API alignment |
| 0.4.9 | Inkling 2 Mini image chat with DFlash2 / DSpark (including RNN Markov context) and `llama_batch_ext` |
| 0.4.10 | Day-one Qwen 4 support with MTP drafting |
| 0.4.11 | Muse Glimmer 1.5 in MTMD (images and video) |

### Prompt enhancer presets

Built-in presets inject curated system prompts for image-generation workflows:

- `Krea 2 T2I` — step-by-step reasoning prompt expansion for Krea 2 and next-generation T2I models
- `Flux.2 T2I` and `Flux.2 I2I` — visual prompt engineering and precise editing instructions for FLUX.2
- `Z-Image Turbo` — structured aesthetic prompt expansion
- `Qwen-Image` suite — English prompt expansion and editing presets (`Qwen-Image`, `Qwen-Image 2512`, `Qwen-Image-Edit`)

## Installation

**Requirements:** `llama-cpp-python` v0.4.11 (Muse Glimmer 1.5, Qwen 4 day-one support, `llama_batch_ext`, Inkling 2 Mini). Pre-built wheels with CUDA 13.0 (Windows), CUDA 13.1 (Linux), and Metal (macOS) are published at the [JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) repository.

1. Clone into ComfyUI's custom nodes folder:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/grimztha/ComfyUI-llama-cpp_vlm.git
   python -m pip install -r ComfyUI-llama-cpp_vlm/requirements.txt
   ```

2. Place model files in `ComfyUI/models/LLM`:
   - GGUF model files
   - Matching vision projector (`mmproj`) files
   - Speculative draft models (for example `dflash-*.gguf`, `dspark-*.gguf`)

## Node reference

### `llama_cpp_model_loader`

Loads a model and its chat handler.

- `n_ctx` — total context length (default `16384`, up to `327680`).
- `image_min_tokens` / `image_max_tokens` — vision token allocation per image patch (default `1024` / `4096`).
- `speculative_mode` — `auto`, `NGRAM`, `DFlash`, `DFlash2`, `LiliCorr`, `DSpark`, `MTP`, `Eagle3`.
- `draft_model` — optional draft model sidecar (DFlash, DSpark, MTP, and others).
- `model_shards` — comma-separated extra GGUF shards for split-GGUF models, such as a Qwen 4 PLE table (`ple-Q8_0.gguf`); `llama-cpp-python` 0.4.10+.
- `n_cpu_moe` — keep the MoE expert weights of the first N layers on CPU (`0` = all on GPU); useful for large MoE models such as Qwen4-35B-A3B.
- `vram_limit` — VRAM limit in GB (`-1` = no limit).
- `n_batch` / `n_ubatch` — logical prompt batch and physical micro-batch size.
- `flash_attn` — Flash Attention for low-VRAM long-context processing.
- `offload_kqv` — offload KV cache tensors to GPU VRAM.
- `kv_cache_type` — `f16`, `q8_0`, or `q4_0`.
- `n_threads` — CPU threads (`0` = auto-detect).
- `enable_mtp` — speculative decoding via `SpecConfig`.

### `llama_cpp_instruct_adv`

Runs inference over text, images, and video.

- `image_0`–`image_8` — reference images.
- `video_0`–`video_8` — video frame batches (`IMAGE` tensors) for temporal understanding.
- `video_path` (optional) — local video file (`.mp4`, `.mkv`, `.webm`, and others) or URL, processed directly via MTMD/FFmpeg.
- `custom_prompt` — prompt text; supports `<Picture 0>` and `<image_0>` tags for inline image placement.
- `preset_prompt` — built-in prompts for captioning, tagging, and multi-image comparison.
- `max_size` — maximum image resolution dimension (default `4096`).
- `max_frames` — frames sampled evenly from input video batches.

### `PromptEnhancerPreset`

Connects to a prompt input and injects a curated system prompt (`Krea 2 T2I`, `Flux.2 T2I`, `Flux.2 I2I`, `Z-Image Turbo`, `Qwen-Image`, and others).

### `llama_cpp_parameters`

Sampling and generation controls.

- `max_tokens` — maximum generated tokens (default `4096`; `-1` = uncapped).
- `stop` — comma-separated stop phrases.
- `reasoning_budget` — token budget for thinking models (`Gemma4-Thinking`, `Qwen4-Thinking`, `Qwen3.8-Thinking`, `Qwen3.6-Thinking`).
- Sampling: `temperature`, `top_p`, `min_p`, `repeat_penalty`, `frequency_penalty`.

## Credits & Acknowledgments

- [llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) by @JamePeng
- [ComfyUI-llama-cpp](https://github.com/lihaoyun6/ComfyUI-llama-cpp) by @lihaoyun6
- [ComfyUI-llama-cpp](https://github.com/kijai/ComfyUI-llama-cpp) by @kijai
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) by @comfyanonymous
