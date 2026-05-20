# vibevoice.cpp — Agent Instructions

## Prerequisites

- `git submodule init && git submodule update` — the ggml submodule at `third_party/ggml` is often uncloned. All downstream builds (CUDA, Metal, tests) depend on it existing.
- CMake ≥ 3.18, C++17 compiler (GCC/Clang). Python 3.9+ for scripts and reference-dump tests.

## Build commands

```bash
# Default (static lib + examples, no tests)
cmake -B build && cmake --build build -j

# With tests + large/E2E suite
cmake -B build -DVIBEVOICE_BUILD_TESTS=ON -DVIBEVOICE_TEST_LARGE=ON
cmake --build build -j

# CUDA (enables ggml-cuda; .so builds but current compute path is CPU-only)
cmake -B build -DVIBEVOICE_GGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Testing

Tests use `ctest` via CMake. The test harness auto-skips (exit 77) any test whose model weights are missing — so **run `ctest` without flags and expect a green result for all tests**.

```bash
cmake --build build && ctest --test-dir build --output-on-failure
```

Large/E2E models (TTS ~3.8 GB, ASR ~15 GB total) are gated behind `VIBEVOICE_TEST_LARGE`. The CLI `--model`/`--tokenizer` tests read env vars:

```bash
# Set any subset; missing paths → skip (exit 77):
export VIBEVOICE_MODEL=/path/to/vibevoice-realtime-0.5B.gguf
export VIBEVOICE_TOKENIZER=/path/to/tokenizer.gguf
ctest --test-dir build -R test_e2e_tts --output-on-failure

# Full closed-loop (TTS→ASR roundtrip, ~16 GB models):
VIBEVOICE_TTS_MODEL=$PWD/models/vibevoice-realtime-0.5B.gguf \
VIBEVOICE_VOICE=$PWD/models/voice-en-Carter_man.gguf \
VIBEVOICE_ASR_MODEL=$PWD/models/vibevoice-asr.gguf \
VIBEVOICE_TOKENIZER=$PWD/models/tokenizer.gguf \
VIBEVOICE_CLI=$PWD/build/bin/vibevoice-cli \
ctest --test-dir build -R "test_closed_loop|test_long_form_asr" --output-on-failure
```

Reference-dump tests (`tests/dump_*_reference.py`) use torch + numpy to regenerate `.gguf` fixtures. Run after upstream changes to verify parity:

```bash
cd tests && python dump_qwen2_reference.py --out fixtures/qwen2_layer0.gguf
```

## Directory structure

| Path | Purpose |
|------|---------|
| `src/` | Core library (C++): model loading, tokenization, TTS, ASR, diffusion solver, acoustic tokenizer, conv1d |
| `include/vibevoice.h` | Public C API header |
| `include/vibevoice_capi.h` | C ABI compatibility header |
| `tests/test_*.cpp` | Unit tests — each becomes a ctest executable |
| `tests/fixtures/` | Reference weights (git-ignored .wav/.gguf/.npy generated at runtime) |
| `scripts/*.py` | Model conversion pipeline: HF safetensors → GGUF, tokenizer conversion, quantization |
| `examples/cli/main.cpp` | `vibevoice-cli` — TTS + ASR front-end |
| `examples/quantize/main.cpp` | Selective tensor quantizer CLI (C++ counterpart to `scripts/quantize_gguf.py`) |
| `third_party/ggml` | Embedded ggml submodule (git sub) |

## Key conventions and gotchas

- **GGUF tensor naming**: the C++ runtime uses a compact naming scheme (`lm.blk.0.attn_q.weight`, `tlm.blk.1.ffn_up.weight`) mapped from HF safetensors by regex in `convert_vibevoice_to_gguf.py`. Do not rename tensors without updating the conversion script's mapping table.
- **Quantization must be selective**: conv1d kernels are inline-cast to fp16, **not** dequantized on the fly. Quantizing them produces silent corruption. Both `scripts/quantize_gguf.py` and `examples/quantize/main.cpp` skip conv1d by design — preserve this behaviour when adding new quant types.
- **Encoder stride reversal**: acoustic / semantic encoders apply downsample strides in reversed order vs the decoder (see `src/acoustic_tokenizer.cpp::load_encoder`). New encoder code must mirror this.
- **E2E tests skip without models**: `test_e2e_tts`, `test_e2e_asr`, `test_closed_loop` and others return exit 77 when `VIBEVOICE_MODEL` / `VIBEVOICE_TOKENIZER` env vars are missing or point to nonexistent files. This is by design — do not treat skip as failure.
- **Voice vs ref-audio**: 0.5B models use `--voice` (pre-baked `.gguf` KV cache); 1.5B models use `--ref-audio` (runtime voice cloning from WAV). The CLI validates this mutually exclusively — passing both returns error code 1.
- **Default build type is Release** (set by CMakeLists.txt if not specified). Debug builds work but skip some optimizations in ggml.
