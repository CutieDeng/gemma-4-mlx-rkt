# gemma-4-mlx-rkt

Gemma 4 31B inference in Racket, powered by [MLX](https://github.com/ml-explore/mlx) C API on Apple Silicon.

## Features

- Pure Racket inference pipeline (text + vision), no Python runtime
- 6-bit quantized, runs on Apple Silicon unified memory
- OpenAI-compatible HTTP server (SSE streaming)
- MLX C FFI bindings with bf16 forward pass

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Unified memory >= 32GB (64GB recommended)
- Racket >= 9.1
- MLX C library (`libmlx.dylib`)
- Gemma 4 31B 6-bit model weights (from HuggingFace)

## Quick Start

```bash
# Text generation
racket mlx-rkt/generate-fast.rkt

# Vision (multimodal)
racket mlx-rkt/generate-vision.rkt [image-path]

# OpenAI-compatible server
racket mlx-rkt/server.rkt --port 8080 --debug
```

Server endpoints:

| Endpoint | Method |
|---|---|
| `/v1/chat/completions` | POST |
| `/v1/completions` | POST |
| `/v1/models` | GET |
| `/health` | GET |

## Project Structure

```
mlx-rkt/
  mlx-c-ffi.rkt        # MLX C API FFI bindings
  mlx.rkt               # MLX tensor operations layer
  tokenizer.rkt          # SentencePiece tokenizer (pure Racket)
  gemma4-fast.rkt        # Gemma 4 text model (optimized)
  gemma4-vision.rkt      # Vision encoder (ViT + projection)
  server.rkt             # OpenAI-compatible HTTP server
  generate-fast.rkt      # Text generation benchmark
  generate-vision.rkt    # Multimodal generation benchmark
```
