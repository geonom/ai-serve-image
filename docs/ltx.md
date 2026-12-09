# LTX-2.5: one click, or with your own Hugging Face token

LTX-2.5 turns text (or a start picture) into a video **with sound** -- voices, ambience.

**Licence:** LTX-2.x Community License -- free, also commercially, for anyone below USD 10 million annual revenue;
above that a paid licence (except non-commercial use). It also restricts some uses (its Attachment A) -- read it in
`unsloth/LTX-2.5-GGUF` (LICENSE) or on Lightricks' repository page.

## The one-click download (no account, no token)

In the Playground's "Create videos" or the dashboard's downloads, pick one of:

| Download | Video model | Size | Tried |
|---|---|---|---|
| `ltx-2.5-q3` | unsloth's UD-Q3_K_XL (12 GB) | ~27.2 GB | RTX 3090: 5 s at 1024×576 with sound in 80 s; RTX 4060 Ti 16 GB with Lightricks' encoder: 4 s in ~65 s; a 24 GB Mac, the same encoder: 4 s at 512×512 in ~4 min, 768×768 in ~14 min (slow, see "On a Mac") |
| `ltx-2.5-q4` | unsloth's UD-Q4_K_XL (14 GB) | ~29.0 GB | not yet |
| `ltx-2.5-q2` | unsloth's UD-Q2_K_XL (9.5 GB) | ~24.8 GB | not yet |

All three share the text encoder (14.4 GB), the video and audio VAEs and the latent upscaler (2.8 GB together), so a
second one only adds its model file. Everything is pinned by repository commit, size and sha256
(`image_serve/bundles.py`).

### How the text encoder is built

LTX needs Gemma 4 12B and LTX's text projection in one file. Lightricks publish that int8 file only in their gated
repository. The download builds the same kind of file from two open ones:

1. **Comfy-Org's Gemma 4 12B int8** -- `Comfy-Org/gemma-4`, `text_encoders/gemma4_12b_int8_convrot.safetensors`
   (12.1 GB, Apache-2.0, ungated), downloaded whole and checked by its sha256.
2. **LTX's projection** -- the four `text_embedding_projection.*` tensors (2.3 GB, bf16) out of unsloth's
   `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` (`unsloth/LTX-2.5-GGUF`, 26 GB, LTX-2 Community
   License, ungated). Only those bytes are fetched: the file's safetensors header says where each tensor lies, and
   each one is fetched by HTTP byte range and checked by its own sha256. They are byte-identical to the projection in
   Lightricks' gated int8 encoder.

The result -- Gemma's tensors and metadata with the four tensors appended -- is written next to its target, checked
against its sha256 and only then moved into place as
`text_encoders/gemma4-12b-with-proj-ltx-2.5-open-int8-convrot.safetensors`. A mismatch or a broken connection keeps
nothing; a new click starts that file again (no resume).

Measured with it (RTX 3090, LTX-2.5 Q3): 5 s at 1024×576 with sound in 80 s; Whisper heard the prompt's spoken sentence
word for word. On a Mac the open encoder hasn't run yet (the Mac runs used Lightricks' encoder).

## With your own Hugging Face token (Lightricks' files)

Needed for `ltx-2.5`: Lightricks' int8 transformer (21.5 GB), the fastest LTX on a 24 GB NVIDIA card (4 s at 1024×576
in ~20 s on an RTX 3090, ~2.6x faster per step than GGUF). Every LTX model uses ai-serve-image's own text encoder, the
one a one-click download builds (above) -- unless you choose Lightricks' gated encoder (below, "Lightricks' text
encoder"). A file of either name lying somewhere else is never taken instead.

| Machine | Model | Download | Measured |
|---|---|---|---|
| NVIDIA, 24 GB | `ltx-2.5` (int8) | ~39 GB (21.5 GB with a one-click LTX download already there) | 4 s at 1024×576 in ~20 s (RTX 3090) |

### 1. Account, licence, token

1. Sign in (or sign up) at https://huggingface.co.
2. Open https://huggingface.co/Lightricks/LTX-2.5 and accept the licence at the top of the page.
3. Create a token at https://huggingface.co/settings/tokens -- type "Read" is enough.

### 2. Download

You need Hugging Face's command line tool once: `uv tool install huggingface_hub` (or `pip install -U
huggingface_hub`). Then sign in with the token -- it is stored in your home folder, not in ai-serve:

```bash
hf auth login
```

Go to ComfyUI's model folder of ai-serve-image:

```bash
# the Mac app:
cd ~/Library/Application\ Support/ai-serve/plugins/ai-serve-image/ComfyUI/models
# an ai-serve folder (./install.sh or a checkout):
cd <ai-serve>/plugins/ai-serve-image/ComfyUI/models
```

Lightricks' int8 model:

```bash
hf download Lightricks/LTX-2.5 diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors --local-dir .
```

### Lightricks' text encoder (optional)

In an A/B on an RTX 3090 (LTX-2.5 int8, the same request with two seeds, only the encoder differing) Lightricks'
encoder followed the prompt more closely than the open one: the spoken German line came out word for word in both
runs (the open encoder dropped or garbled a word in both), and details the prompt named (lemon, poppy seeds) were in
the picture. Two seeds of one prompt -- a hint, not a measurement of how often. To use it:

```bash
hf download Lightricks/LTX-2.5 text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors --local-dir /tmp/ltx
cd <ai-serve>/plugins/ai-serve-image
.venv/bin/python -m image_serve.bundles adopt-lightricks-encoder /tmp/ltx/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
echo "LTX_TEXT_ENCODER=lightricks" >> .env      # then restart ai-serve-image (Apps & Services)
```

`adopt-lightricks-encoder` checks the file's size and sha256 against the file every LTX run here used, then puts it
(a hard link on the same disk, else a copy) into `models/text_encoders/ai-serve-image/` -- the only place that setting
reads; a file that differs is refused. Without the file there, LTX models count as not installed: no fallback to the
open encoder.

The parts every LTX model needs -- the text encoder, the VAEs and the upscaler -- come with any one-click LTX download
above; do one of those first (the smallest, `ltx-2.5-q2`, adds a 9.5 GB model file of its own).

`hf download` resumes an interrupted download when you run it again.

### 3. Check

In the Playground's "Create videos" (or `GET /v1/video/models` of ai-serve), LTX-2.5 now shows as available. If it
doesn't: the names and folders above must match exactly (`image_serve/video.py` lists them per model).

A refused download (no token, licence not accepted) shows an error in `hf download`. Downloading with plain `curl`
instead saves the error page under the model's name -- a few KB instead of gigabytes -- and ComfyUI fails later with
a confusing message; check the sizes if you went that way.

## On a Mac

ai-serve-image runs video jobs there with ComfyUI's `--disable-smart-memory`, so the text encoder is freed before the
video model runs (kept together they pushed a 24 GB Mac into swap). Use `512x512`; larger sizes go past the 16 GB the
Mac lets its GPU use and get slow. On a 24 GB Mac LTX needs more than the ~16 GB the GPU may use (a peak of ~18.5 GB
measured): it runs, but slowly, since the rest swaps (4 s: 512×512 in ~4 min, 768×768 in ~14 min), so it is offered as slow
and never ticked. A Mac with 32 GB or more, or a raised limit (`sudo sysctl iogpu.wired_limit_mb=<MB>`, until the next
restart), avoids the swapping. The open text encoder is new there (the measured runs used Lightricks' file).

Other video paths for Macs that were looked at, and why they aren't built: [video-on-a-mac.md](video-on-a-mac.md).
