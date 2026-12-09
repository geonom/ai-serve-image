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
| LTX-2.5 video (unsloth's GGUF UD-Q3_K_XL + open text encoder) | text or picture -> video with sound (voices, ambience) | ~27.2 GB |
| LTX-2.5 video (the same as UD-Q4_K_XL / UD-Q2_K_XL; not tried yet) | the same with more / less memory | ~29.0 / ~24.8 GB |
| Wan 2.2 14B video (lightx2v 4-step, GGUF Q4_K_M) | picture -> video, no sound | ~24.5 GB |
| Wan 2.2 14B video (the same as Q3_K_M) | the same with less memory | ~19.9 GB |

Only one of the two MOSS-Image downloads is offered: int8 with an NVIDIA GPU (fast CUDA kernels), the GGUF without one
(int8 is unusably slow there). The GGUF is leejet's Q5_K of MOSS-Image-SFT (pinned to a commit of
`leejet/MOSS-Image-SFT-GGUF`); ComfyUI-GGUF learns it from `patches/comfyui-gguf-moss-image.patch`, applied by
`setup.sh` or by the download itself.

All image and Wan models are Apache-2.0; LTX-2.5 is under the LTX-2 Community License (free, also commercially, below
USD 10 million annual revenue). Each file is pinned by Hugging Face repo, size and sha256 (`image_serve/bundles.py`) and
checked while downloading. LTX's text encoder is built during the download from two open files (see [Video](#video));
the three LTX downloads share it, the VAEs and the upscaler, so a second one only adds its model file.

The download list says for each model what it is for (`tasks`: `image`, `edit`, `video`, `cutout`, `sfx`, `music`...),
whether it fits this machine (the largest NVIDIA card's memory, the share of a Mac's memory its GPU may use, or the RAM
without a GPU) and why, and suggests one model per task -- the first that fits, or the one already there. Pages tick
the suggested ones for their task; nothing is downloaded unasked. `./setup.sh` without `--models` sets up ComfyUI only.

## Install in ai-serve

From the dashboard (*Apps & Services → Plugins → Images, video, music (ComfyUI) → Install*: you see what its setup will do first), from
the Playground page that needs it, with the setup offer (`./ai-serve setup --offers image-comfyui`), or at the terminal:

```bash
./ai-serve plugin add https://github.com/geonom/ai-serve-image   # clones into plugins/, runs setup.sh after you confirm
```

Nothing more has to be done by hand: the plugin starts even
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

## Video

LTX-2.5 (`ltx-2.5-q3`, `-q4`, `-q2`: text or picture -> video with sound) and Wan 2.2 (`wan-2.2`, `wan-2.2-q3`:
picture -> video) are among the downloads -- one click, no Hugging Face account or token.

**LTX-2.5's text encoder is assembled from open files.** LTX needs Gemma 4 12B with LTX's text projection in one
file; Lightricks publish that only in their gated repository. The download builds the same thing from two ungated
ones: Comfy-Org's `gemma4_12b_int8_convrot.safetensors` (`Comfy-Org/gemma-4`, Apache-2.0, 12.1 GB, fetched whole)
plus the four `text_embedding_projection.*` tensors (2.3 GB) read by byte range out of unsloth's 26 GB bf16 encoder
(`unsloth/LTX-2.5-GGUF`, LTX-2 Community License) -- the safetensors header says where each tensor lies, so only
those bytes are fetched. Each part is checked by its own sha256 and the finished file
(`text_encoders/gemma4-12b-with-proj-ltx-2.5-open-int8-convrot.safetensors`, 14.4 GB) by its sha256; a mismatch
keeps nothing. The four projection tensors are byte-identical to those in Lightricks' gated int8 encoder. Measured on
an RTX 3090: LTX-2.5 Q3 with it, 5 s at 1024x576 with sound in 80 s, the spoken sentence word for word. The video
models (unsloth's distilled GGUFs), VAEs and latent upscaler come from `unsloth/LTX-2.5-GGUF` (pinned commit).

**Lightricks' own files with a token** stay an alternative -- needed for `ltx-2.5`, their int8 transformer (21.5 GB,
~20 s for 4 s on a 24 GB NVIDIA card, ~2.6x faster per step than GGUF); their gated encoder works for every LTX model
too (when both encoders are there, Lightricks' is used -- every LTX model ran with it). Step by step, which files for which machine, the Mac's
folder: [docs/ltx.md](docs/ltx.md). With a token, use `hf download` or `curl -f` -- without `-f`, a refused download
saves the error page under the model's name (a few KB instead of gigabytes) and ComfyUI fails later with a confusing
error.

Wan 2.2 5B Turbo goes by hand into `unet/` + `vae/` with the names `image_serve/video.py` lists (its authors publish
the distillation under CC BY-NC-SA 4.0 -- non-commercial). The catalog marks a model `available` once all its files
are there.

**On a Mac with up to 24 GB** ComfyUI runs video jobs with `--disable-smart-memory`, so LTX's text encoder is freed
before the main model runs (kept together they pushed a 24 GB Mac into swap); for pictures it stays off. ComfyUI is
started again with the other setting when it is idle. LTX also offers `512x512`, the practical size there (times
in [Status](#mac-apple-silicon)).

## Examples

Made on 2026-12-06 through ai-serve's gateway on a Linux machine with an RTX 3090. Kernweiß, a vegan cheesecake bakery, is made up (it is the company in the tasks of ai-serve's benchmark). Times are from request to answer, loading the model included where it wasn't loaded yet.

**Z-Image Turbo** -- *Product photo: a vegan blueberry cheesecake with one slice cut out, on a white marble counter in a
small bright bakery, soft morning light* (seed 7, 44.9 s with loading)

![A blueberry cheesecake with one slice cut out](docs/examples/zimage.webp)

**MOSS-Image turbo-4** -- *A delivery van parked in front of a small bakery, on its side in large letters: "KERNWEISS –
Vegane Käsekuchen"* (seed 11, 16.8 s). The asked-for lettering is right, with its ä; the signs in the background MOSS
made up itself. With a calmer background and the same seed, "Käsekuchen" once became "Käsescan".

![A delivery van with the lettering KERNWEISS – Vegane Käsekuchen](docs/examples/moss.webp)

**LTX-2.5 (int8, Lightricks' text encoder), video with sound** -- *A cheerful young baker with flour on her apron opens
the oven of a small, warm bakery in the early morning, lifts out a golden lemon and poppy seed cheesecake, turns to the
camera with a proud smile and says in German: "Frisch aus dem Ofen: Zitrone-Mohn!" The camera slowly pushes in. Soft
morning light through the window, steam rising from the cake. Sound: the oven door clunks, a tray slides, quiet bakery
ambience, a radio playing far away.* (8 s, 1280×704; seed 41, 112 s on an RTX 3090. Whisper heard "Frisch aus dem
Ofen, Zitronenmohn". The whole lemon beside the cake is the model's own idea.)

https://github.com/user-attachments/assets/d8ba0454-d193-4ed5-9db7-c4181fb1372e

(the file, made smaller: [video-baker.mp4](docs/examples/video-baker.mp4))

**LTX-2.5 (int8), video with sound** -- *Slow camera move along a cooling rack of freshly baked cheesecakes in a bakery
at dawn, steam rising; the quiet hum of fridges and a radio far away* (4 s, 960×544, made smaller here; seed 41, 59.5 s)

https://github.com/user-attachments/assets/4ae6a2a0-ef7b-434a-9539-dfddaba264b7

(the file: [video.mp4](docs/examples/video.mp4))

**Stable Audio 3 SFX** -- *a heavy industrial bakery oven door opens with a clunk, a tray slides out, the door shuts*
(4 s, seed 3, 19.3 s):

https://github.com/user-attachments/assets/b1a71566-3754-4dc8-8884-ef2301c47c5f

(as audio: [sfx.mp3](docs/examples/sfx.mp3))

**ACE-Step 1.5 Turbo, a song** -- "Cheesecake for Christmas", 2:30 made in 47.1 s (seed 24); an excerpt (0:28–1:00):

https://github.com/user-attachments/assets/9daff1e4-a585-49ad-9eb8-20f8b91ffad0

(as audio: [song-excerpt.mp3](docs/examples/song-excerpt.mp3)) Style: *warm 1980s soft rock Christmas song, steady mid-tempo
driving rhythm, electric piano, warm bass, gentle electric guitar, sleigh bells, raspy male baritone vocals, nostalgic,
cosy, on the road home at night*. The first lines of the lyrics:

```
[verse]
Oven door is closing, it is half past four
Twelve cheesecakes in the van and a dozen more
Lemon, poppy, blueberry, wrapped up nice and tight
Headlights on the snowy road, I'm driving through the night

[chorus]
Cheesecake for Christmas, rolling through the snow
Blinking stars above me, glittering below
Every little bakery waiting for my light
Cheesecake for Christmas, everything's alright
```

## Status

### Linux (NVIDIA)

Fresh setup with ComfyUI v0.42.4 and CUDA 13: Z-Image, Qwen-Image 2.1, editing, style transfer, MOSS with and
without `layout` (int8, bf16 and the GGUF), a real bundle file downloaded and checked. ERNIE, sound effects, music and
video (LTX-2.5, Wan 2.2) run on the developer's machine, but weren't part of the fresh-setup test. LTX's open text
encoder: built once by hand and run (LTX-2.5 Q3, RTX 3090); the download's assembly code reproduced that file's sha256
from the same parts -- a whole LTX download through the plugin has not run yet. MOSS's GGUF also
ran on a Linux CPU without CUDA (one picture in ~4 min at 256 px, 1 step; the int8 file didn't finish one step in 20
min). AMD: not tried.

### Mac (Apple Silicon)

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
- Video on a Mac with up to 24 GB runs with `--disable-smart-memory` (see [Video](#video)).
- The peaks show what ComfyUI keeps when there is room; with less memory it frees the text encoder before the main
  model. A 16 GB Mac is not tried.

## License

image-serve: AGPL-3.0, like ai-serve. ComfyUI (GPL-3.0) and ComfyUI-GGUF (Apache-2.0) are downloaded by `setup.sh`,
not shipped here.
