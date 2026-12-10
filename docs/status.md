# What has been tried where

Back to the [README](../README.md).

## Linux (NVIDIA)

Fresh setup with ComfyUI v0.42.4 and CUDA 13: Z-Image, Qwen-Image 2.1, editing, style transfer, MOSS with and
without `layout` (int8, bf16 and the GGUF), a real bundle file downloaded and checked. ERNIE, sound effects, music and
video (LTX-2.5, Wan 2.2) run on the developer's machine, but weren't part of the fresh-setup test. LTX's open text
encoder: built once by hand and run (LTX-2.5 Q3, RTX 3090); the download's assembly code reproduced that file's sha256
from the same parts -- a whole LTX download through the plugin has not run yet. MOSS's GGUF also
ran on a Linux CPU without CUDA (one picture in ~4 min at 256 px, 1 step; the int8 file didn't finish one step in 20
min). AMD: not tried.

## Mac (Apple Silicon)

Measured on an M5 Pro with 24 GB, from a fresh copy:

| What | Time | Peak memory |
|---|---|---|
| Z-Image Turbo, 1024×1024 | 51 s (76 s with loading) | ~13.4 GB |
| FLUX.2 [klein], edit / picture from text | ~34 s / ~12 s (less reliable with fine structures such as spokes; Z-Image stays the default) | ~11.4 GB |
| BiRefNet cut-out | 9–12 s | |
| MOSS-Image (GGUF Q5), turbo-4, 1024×1024 | 26 s (71 s with loading); German text with umlauts right, `layout` kept its boxes | ~11.4 GB, of it the 7.3 GB text encoder |
| Sound effect (Stable Audio 3), 4 s | 5 s | ~3.3 GB |
| Video (LTX-2.5 Q3, Lightricks' encoder -- the open one is not tried on a Mac yet), 4 s with sound | 512×512: ~4 min; 768×768: 14 min (past Metal's 16 GB limit, swaps) | ~19.5 GB at 512×512 |

- Not on a Mac: Qwen-Image-Edit (its fp8 text encoder is made for CUDA).
- ComfyUI starts with `--fp32-vae` there: Stable Audio 3's audio VAE gave only noise in bf16 on Metal. Pictures
  take 4–7 % longer with it.
- Video on a Mac with up to 24 GB runs with `--disable-smart-memory` (see [Video](video.md)).
- The peaks show what ComfyUI keeps when there is room; with less memory it frees the text encoder before the main
  model. A 16 GB Mac is not tried.
