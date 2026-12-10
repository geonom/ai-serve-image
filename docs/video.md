# Video

Back to the [README](../README.md).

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
folder: [ltx.md](ltx.md). With a token, use `hf download` or `curl -f` -- without `-f`, a refused download
saves the error page under the model's name (a few KB instead of gigabytes) and ComfyUI fails later with a confusing
error.

Wan 2.2 5B Turbo goes by hand into `unet/` + `vae/` with the names `image_serve/video.py` lists (its authors publish
the distillation under CC BY-NC-SA 4.0 -- non-commercial). The catalog marks a model `available` once all its files
are there.

**On a Mac with up to 24 GB** ComfyUI runs video jobs with `--disable-smart-memory`, so LTX's text encoder is freed
before the main model runs (kept together they pushed a 24 GB Mac into swap); for pictures it stays off. ComfyUI is
started again with the other setting when it is idle. LTX also offers `512x512`, the practical size there (times
in [Status](status.md#mac-apple-silicon)).
