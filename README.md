# vibevoice.cpp

A C++ port of [Microsoft VibeVoice](https://github.com/microsoft/VibeVoice) — real-time text-to-speech and automatic speech recognition, built on the [ggml](https://github.com/ggml-org/ggml) runtime.

## Features

- **TTS** — text-to-speech with pre-baked voices (0.5B realtime) or runtime voice cloning from WAV (1.5B)
- **ASR** — speech-to-text with encoder-based transcription
- **GGUF models** — native loading of quantized GGUF checkpoints; selective quantization keeps conv1d kernels intact
- **C API** — clean `extern "C"` interface (`include/vibevoice.h`) for bindings in any language
- **GPU-ready** — CUDA, Metal, Vulkan and hipBLAS via ggml (build flags, GPU compute path pending)

## Quick start

```bash
# 1. Initialize the ggml submodule
git submodule init && git submodule update

# 2. Build
cmake -B build && cmake --build build -j

# 3. Get models and tokenizer
mkdir -p models
hf download stnmrshx/vibevoice.cpp-models --local-dir models

# 4. Synthesize speech
./build/bin/vibevoice-cli tts \
    --model     models/vibevoice-realtime-0.5B-q8_0.gguf \
    --voice     models/voice-en-Carter_man.gguf \
    --tokenizer models/tokenizer.gguf \
    --text "Hello from vibevoice.cpp." --out hello.wav

# 5. Transcribe audio
./build/bin/vibevoice-cli asr \
    --model     models/vibevoice-asr-q8_0.gguf \
    --tokenizer models/tokenizer.gguf \
    --audio     hello.wav
```

## Building

```bash
# Static library + examples (default)
cmake -B build && cmake --build build -j

# With tests
cmake -B build -DVIBEVOICE_BUILD_TESTS=ON && cmake --build build -j

# Large / E2E tests (~16 GB models, gated by env vars)
cmake -B build -DVIBEVOICE_BUILD_TESTS=ON -DVIBEVOICE_TEST_LARGE=ON \
    && cmake --build build -j

# CUDA build
cmake -B build -DVIBEVOICE_GGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j
```

Other backends: `-DVIBEVOICE_GGML_METAL=ON`, `-DVIBEVOICE_GGML_VULKAN=ON`, `-DVIBEVOICE_GGML_HIPBLAS=ON`.

## Testing

```bash
cmake --build build && ctest --test-dir build --output-on-failure
```

Tests auto-skip (exit 77) when model weights are missing — a green result is expected even without models. Set environment variables for E2E tests:

```bash
export VIBEVOICE_MODEL=/path/to/vibevoice-realtime-0.5B.gguf
export VIBEVOICE_TOKENIZER=/path/to/tokenizer.gguf
ctest --test-dir build -R test_e2e_tts --output-on-failure
```

## Model conversion

Convert from Hugging Face safetensors to GGUF:

```bash
# Tokenizer (do once)
python scripts/convert_tokenizer.py \
    --src models/qwen2.5/tokenizer.json \
    --out models/tokenizer.gguf

# TTS model
python scripts/convert_vibevoice_to_gguf.py \
    --src models/vv-rt-0.5b \
    --out models/vibevoice-realtime-0.5B.gguf

# Voice (pre-baked KV cache)
python scripts/convert_voice_to_gguf.py \
    --src en-Carter_man.pt \
    --out models/voice-en-Carter_man.gguf

# Quantize (optional)
python scripts/quantize_gguf.py \
    --src models/vibevoice-realtime-0.5B.gguf \
    --out models/vibevoice-realtime-0.5B-q8_0.gguf \
    --type q8_0
```

See [docs/conversion.md](docs/conversion.md) for the full conversion pipeline and tensor naming conventions.

## CLI reference

### TTS

```bash
./build/bin/vibevoice-cli tts \
    --model <gguf>       # required: model checkpoint
    --tokenizer <gguf>   # required: tokenizer
    --voice <gguf>       # pre-baked voice (0.5B realtime)
    --ref-audio <wav>    # reference WAV for 1.5B voice cloning
    --text "Hello"       # input text (or --text-file)
    --out hello.wav      # output path
    --steps 20           # diffusion steps
    --cfg 1.3            # CFG scale (1.0 = disabled)
```

### ASR

```bash
./build/bin/vibevoice-cli asr \
    --model <gguf>       # required: ASR model
    --tokenizer <gguf>   # required: tokenizer
    --audio <wav>        # required: input audio (mono ≥16 kHz)
    --max-new-tokens 256
```

## Architecture

| Layer | Path | Purpose |
|-------|------|---------|
| C API | `include/vibevoice.h` | Public ABI — bindings-friendly |
| Core | `src/vibevoice.cpp` | Model loading, context, audio I/O |
| TTS | `src/vibevoice_tts.{cpp,hpp}` | Diffusion-based speech synthesis |
| ASR | `src/vibevoice_asr.{cpp,hpp}` | Encoder-based transcription |
| Tokenizer | `src/tokenizer.{cpp,hpp}` | BPE tokenization from GGUF |
| Qwen2 | `src/qwen2.{cpp,hpp}` | Transformer blocks, attention, FFN |
| Conv1d | `src/conv1d.{cpp,hpp}` | Strided convolution (selectively quantized) |
| Diffusion | `src/diffusion_head.{cpp,hpp}` | TTS prediction head |
| DPM Solver | `src/dpm_solver.{cpp,hpp}` | Multistep diffusion sampler |
| Acoustic Tokenizer | `src/acoustic_tokenizer.{cpp,hpp}` | Speech codec (encoder + decoder) |

## License

MIT — see [LICENSE](LICENSE).
