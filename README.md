# ai-serve-image -- ComfyUI as an ai-serve plugin (image-serve)

Image generation, image editing and style transfer -- and video (LTX-2.5, Wan 2.2) and music and sound effects -- for
[ai-serve](https://github.com/geonom/ai-serve), run by
[ComfyUI](https://github.com/Comfy-Org/ComfyUI). ai-serve reaches it through its standard image API
(`/v1/images/generations`, `/v1/images/edits`); ComfyUI starts only when an image is asked for and gives its memory
back when idle. ComfyUI's own web interface is passed through as well.

| Model | For | Download |
|---|---|---|
| Z-Image Turbo (GGUF Q6_K) | fast, photorealistic images -- the default | ~9.1 GB |
| Qwen-Image-Edit 2511 (GGUF Q2_K + Lightning 4-step LoRA) | editing by instruction, style transfer | ~16.7 GB |
| FLUX.2 [klein] 4B (GGUF Q8_0) | editing from up to four reference images in 4 steps -- small and fast (shares Z-Image's text encoder) | ~7.7 GB |
| ERNIE-Image Turbo (GGUF Q6_K) | fast, a bit more illustrative | ~13.7 GB |
| MOSS-Image (int8 + 4- and 8-step turbo LoRAs) | text in images, long prompts, placing things where you draw boxes (`layout`) -- with an NVIDIA GPU | ~14.4 GB |
| MOSS-Image (GGUF Q5 + the same LoRAs) | the same, for a Mac or a machine without NVIDIA | ~13.0 GB |
| MOSS-Image bf16 main model | the full-precision variants (on top of MOSS-Image) | ~9.5 GB |

Only one of the two MOSS-Image downloads is offered: int8 with an NVIDIA GPU (fast CUDA kernels), the GGUF without one
(int8 is unusably slow there). The GGUF is leejet's Q5_K of MOSS-Image-SFT (pinned to a commit of
`leejet/MOSS-Image-SFT-GGUF`); ComfyUI-GGUF learns it from `patches/comfyui-gguf-moss-image.patch`, applied by
`setup.sh` or by the download itself.

All are Apache-2.0. Each file is pinned by Hugging Face repo, size and sha256 (`image_serve/bundles.py`) and
checked while downloading.

## Install in ai-serve

From the dashboard (*Compute & models → Plugins → Images, video, music (ComfyUI) → Install*: you see what its setup will do first), from
the Playground page that needs it, with the setup offer (`./ai-serve setup --offers image-comfyui`), or at the terminal:

```bash
./ai-serve plugin add https://github.com/geonom/ai-serve-image   # clones into plugins/, runs setup.sh after you confirm
```

Nothing more has to be done by hand (tried on Linux): the plugin starts even
before ComfyUI is set up, and the Playground or the dashboard (*Compute & models → Downloads*) offer ComfyUI and the models -- a
model download sets up ComfyUI first. By hand:

```bash
./setup.sh                                   # ComfyUI (pinned release) + ComfyUI-GGUF + ComfyUI's Python
./setup.sh --models z-image-turbo,qwen-edit-2511,moss
```

`setup.sh` clones ComfyUI `v0.42.4` and city96's ComfyUI-GGUF (pinned, with `patches/` for Qwen-Image 2.1) into
`./ComfyUI` and builds ComfyUI's Python with the PyTorch for this machine: CUDA 13 with an NVIDIA driver that supports it (ComfyUI's
fast int8 kernels need it -- MOSS-Image is ~5x faster), else CUDA 12.8; PyPI's build on a Mac (Metal), else CPU. To
use a ComfyUI you already have, set `COMFYUI_DIR` (and `COMFYUI_PYTHON`, `COMFYUI_MODELS_ROOT`) in `.env` -- see
`.env.example`; MOSS-Image is then offered only if that ComfyUI is v0.42 or newer.

**MOSS-Image with `layout`:** `/v1/images/generations` with `"model": "moss-turbo-4"` (or `moss`, `moss-turbo-8`, the
`-bf16` variants) takes an extra `layout`: up to 20 elements `{"box": [left, top, right, bottom] (0..1), "kind":
"object"|"character"|"text", "caption": "...", "text": "..." (kind text)}` -- the Playground's *With positions* page
draws them. ComfyUI runs on 127.0.0.1:8192 behind this plugin (not 8188,
so a ComfyUI you already run keeps its port).

**Or let it lay out the picture:** instead of `layout`, send `"medium"` (`cover`, `title_card`, `document`,
`poster`, `item`, `sign`) and a `"brief"`: `{"texts": ["exact text", "line 1\nline 2"], "scene": "what should be seen",
"style": "look and type", "must_not": ["what must not be in it"]}`. A chat model through ai-serve (`MOSS_LAYOUT_MODEL`,
default `default`) lays it out under rules for that medium; every text is kept verbatim, nothing is added, and if the
model's answer doesn't pass the checks a fixed layout for the medium is used. The answer includes the `layout` that was
drawn, so you can adjust it and send it back as `layout`.

**Getting MOSS-Image on an older setup:** image-serve's own ComfyUI (`./ComfyUI`, e.g. set up before setup.sh pinned
v0.42) is updated to the pinned release when you download MOSS-Image (Playground → *With positions*, or the
dashboard's *Downloads*) or run `./setup.sh` again; a running ComfyUI is restarted once it's idle. A ComfyUI of your
own (`COMFYUI_DIR` in `.env`) is never changed: MOSS is then listed with the reason, and you update that ComfyUI
yourself (`git fetch --depth 1 origin tag v0.42.4 && git checkout v0.42.4`, then its `requirements.txt` into its
Python) or remove `COMFYUI_DIR` to let image-serve use its own.

**Status:** tested on Linux with NVIDIA (fresh setup with ComfyUI v0.42.4 and CUDA 13: Z-Image, Qwen-Image 2.1,
editing, style transfer, MOSS with and without layout, int8, bf16 and the GGUF; a real bundle file downloaded and
checked). ERNIE runs on the developer's machine but wasn't part of the fresh-setup test. **Apple Silicon** (M5 Pro,
24 GB, fresh copy through the setup offer, ~18.5 GB): Z-Image Turbo 1024x1024 in 51 s (76 s with loading), FLUX.2
[klein] edits in ~34 s and pictures from text in ~12 s (less reliable with fine structures such as spokes -- Z-Image
stays the default), BiRefNet cut-out 9-12 s; peak memory ~11.4 GB klein, ~13.4 GB Z-Image. MOSS-Image's GGUF ran without CUDA on a Linux CPU (one image in ~4 min at
256 px, 1 step -- the int8 file didn't finish one step there in 20 min), including its w4a8 text encoder; on a Mac (M5 Pro, 24 GB) turbo-4 at 1024 px took 26 s
(71 s with loading), German text with umlauts came out right, `layout` kept its boxes; peak ~11.4 GB, of it the 7.3 GB
text encoder -- with less memory ComfyUI would free the encoder before the main model, but a 16 GB Mac is not tried. Qwen-Image-Edit's fp8 text encoder is made for CUDA and may not work on a Mac. AMD: not tried.
On a Mac ComfyUI starts with `--fp32-vae`: Stable Audio 3's audio VAE gave only noise in bf16 on Metal; with fp32 a
sound effect of 4 s took 5 s there (peak ~3.3 GB).

## Video

The video models (`/v1/video/models`, `/v1/video/jobs`) are not among the downloads yet: their files go by hand into
ComfyUI's model folders (`diffusion_models/`, `unet/`, `text_encoders/`, `vae/`, `latent_upscale_models/`), with the
names `image_serve/video.py` lists per model. The catalog marks a model `available` once all its files are there.

**LTX-2.5 needs a Hugging Face account with its licence accepted.** Some of its files (the int8 text encoder among
them) come from `Lightricks/LTX-2.5`, and that repository is gated: sign in on Hugging Face, accept the LTX-2
Community License on the repository's page, create a token and download with it:

```bash
export HF_TOKEN=<your token>
hf download Lightricks/LTX-2.5 <file> --local-dir <ComfyUI models>/<folder>
# or curl -- with -f, so a refusal stops it instead of saving the error page under the model's name:
curl -fL -H "Authorization: Bearer $HF_TOKEN" -o <file> https://huggingface.co/Lightricks/LTX-2.5/resolve/main/<file>
```

Without a token, or before the licence is accepted, a plain `curl -L` gets an error page and saves it under the
file's name -- a few KB instead of gigabytes, and ComfyUI fails later with a confusing error. Check the sizes after
downloading.

**On a Mac with up to 24 GB** ComfyUI runs video jobs with `--disable-smart-memory`, so LTX's text encoder is freed
before the main model runs (kept together they pushed a 24 GB Mac into swap); for pictures it stays off. ComfyUI is
started again with the other setting when it is idle. LTX also offers `512x512`: on a 24 GB Mac (M5 Pro) 4 s with
sound took 267 s there, 768x768 14 min (past Metal's 16 GB limit).

## License

image-serve: AGPL-3.0, like ai-serve. ComfyUI (GPL-3.0) and ComfyUI-GGUF (Apache-2.0) are downloaded by `setup.sh`,
not shipped here.
