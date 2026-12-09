# Video on a Mac: where it stands

Status 2026-12-09: ai-serve-image offers LTX-2.5 on Apple Silicon, but on a 24 GB Mac only as **slow** (never
ticked). No other video path for Macs is built for now. This page lists what was looked at and why it isn't in.

## What runs today

| Model | On a 24 GB Mac (M5 Pro, measured) | Why it is slow |
|---|---|---|
| LTX-2.5 Q3 (`ltx-2.5-q3`), with sound | 4 s at 512×512 in ~4 min, 768×768 in ~14 min | its peak (~18.5 GB) is past the ~16 GB a 24 GB Mac lets its GPU use; the rest swaps |

A Mac with 32 GB or more, or a raised GPU limit (`sudo sysctl iogpu.wired_limit_mb=<MB>`, until the next restart),
avoids the swapping. Licence: LTX-2 Community License (free below USD 10 million annual revenue).

## Looked at, not built

| Option | What it would give | Why not now |
|---|---|---|
| **Kandinsky 6.0 Video Lite** (distilled, 3B) | video with sound, text or picture → video; ~11 min for 5 s at 480×864, ~4.5 min at 384×672 on a 24 GB Mac (measured outside ai-serve, diffusers on MPS) | The model is MIT, but its repository ships **HunyuanVideo's VAE** (Tencent Hunyuan Community License: not valid in the EU, the UK and South Korea) and **MMAudio's audio VAE** (CC-BY-NC-4.0, non-commercial). Every video goes through both. A plugin was written and tested without the model (kept locally, not published). |
| **LTX through MLX** (`mlx-community/ltx-2.5-mlx`) | possibly much faster: one report of LTX-2.3 on an M5 Pro 24 GB at ~150 s for 5 s at 704×512 | a second runtime beside ComfyUI (MLX); a single report, not measured here; same LTX licence |
| **A smaller LTX text encoder** (GGUF, e.g. Q4_K_M ~8.4 GB) | a lower peak, possibly no swapping on 24 GB | the published GGUFs are gated, and ComfyUI-GGUF doesn't read Gemma 4 text encoders without a patch |
| **The text encoder through llama.cpp** | ai-serve's core loads and unloads it like any language model, Metal, quantized | tried with Kandinsky's Qwen2.5-VL encoder: ~4 s instead of 93 s, but the embeddings differ from transformers' (cosine mean 0.77) for a reason not found yet |
| **FastMetal** (Wan 2.2 TI2V 5B, 3 steps, INT8, MLX) | built for 16 GB Macs; Apache-2.0 | no sound; no published times; a second runtime |
| **Wan 2.2** (ComfyUI, offered) | Apache-2.0, picture → video | no sound; on Macs very slow (reports: 5B ~7 min for 2 s on an M5 Max) |
| **SANA-Video 2.5** | Apache-2.0 | 76.6 GB in BF16, too large for a Mac; the licence of its audio VAE is unclear |

Picking one of these up again starts with a measurement on a 24 GB Mac.
