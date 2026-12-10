# Installing

The short version is in the [README](../README.md#install).

## In ai-serve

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
