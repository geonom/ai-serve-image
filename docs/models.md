# Models

What the plugin can download, how the files are checked, and their licences. Back to the [README](../README.md).

| Model | For | Download |
|---|---|---|
| Z-Image Turbo (GGUF Q6_K) | fast, photorealistic images -- the default | ~9.1 GB |
| Qwen-Image-Edit 2511 (GGUF Q2_K + Lightning 4-step LoRA) | editing by instruction, style transfer | ~16.7 GB |
| FLUX.2 [klein] 4B (GGUF Q8_0) | editing from up to four reference images in 4 steps -- small and fast (shares Z-Image's text encoder) | ~7.7 GB |
| ERNIE-Image Turbo (GGUF Q6_K) | fast, a bit more illustrative | ~13.7 GB |
| MOSS-Image (int8 + 4- and 8-step turbo LoRAs) | text in images, long prompts, placing things where you draw boxes (`layout`) -- with an NVIDIA GPU | ~14.4 GB |
| MOSS-Image (GGUF Q5 + the same LoRAs) | the same, for a Mac or a machine without NVIDIA | ~13.0 GB |
| MOSS-Image bf16 main model | the full-precision variants (on top of MOSS-Image) | ~9.5 GB |
| BiRefNet | cutting out (background removed) | ~0.4 GB |
| Stable Audio 3 Small SFX | sound effects | ~3.3 GB |
| ACE-Step 1.5 Turbo | songs with vocals | ~9.3 GB |
| LTX-2.5 video (unsloth's GGUF UD-Q3_K_XL + open text encoder) | text or picture -> video with sound (voices, ambience) | ~27.2 GB |
| LTX-2.5 video (the same as UD-Q4_K_XL / UD-Q2_K_XL; not tried yet) | the same with more / less memory | ~29.0 / ~24.8 GB |
| Wan 2.2 14B video (lightx2v 4-step, GGUF Q4_K_M) | picture -> video, no sound | ~24.5 GB |
| Wan 2.2 14B video (the same as Q3_K_M) | the same with less memory | ~19.9 GB |

Only one of the two MOSS-Image downloads is offered: int8 with an NVIDIA GPU (fast CUDA kernels), the GGUF without one
(int8 is unusably slow there). The GGUF is leejet's Q5_K of MOSS-Image-SFT (pinned to a commit of
`leejet/MOSS-Image-SFT-GGUF`); ComfyUI-GGUF learns it from `patches/comfyui-gguf-moss-image.patch`, applied by
`setup.sh` or by the download itself.

All image and Wan models are Apache-2.0, ACE-Step MIT, Stable Audio 3 under the Stability AI Community License; LTX-2.5 is under the LTX-2 Community License (free, also commercially, below
USD 10 million annual revenue). Each file is pinned by Hugging Face repo, size and sha256 (`image_serve/bundles.py`) and
checked while downloading. LTX's text encoder is built during the download from two open files (see [Video](video.md));
the three LTX downloads share it, the VAEs and the upscaler, so a second one only adds its model file.

The download list says for each model what it is for (`tasks`: `image`, `edit`, `video`, `cutout`, `sfx`, `music`...),
whether it fits this machine (the largest NVIDIA card's memory, the share of a Mac's memory its GPU may use, or the RAM
without a GPU) and why, and suggests one model per task -- the first that fits, or the one already there. Pages tick
the suggested ones for their task; nothing is downloaded unasked. `./setup.sh` without `--models` sets up ComfyUI only.
