"""Model bundles image-serve can download on request (plugin contract endpoint `install`, ai-serve-ui docs/plugins.md).

A catalog model needs several files: the diffusion model, its text encoder, its VAE (and for Qwen-Image-Edit the
Lightning LoRA its workflow uses). Each file is pinned here by Hugging Face repo, path, size and sha256 -- the same
files this plugin was tested with (2026-10-22, sha256 compared with the files on the owner's machine). A download
streams to a temp file next to its target, hashes while writing, and is moved into place only when the hash matches;
nothing from the request but the bundle id is used. All models here: Apache-2.0 (Wan 2.2 video too), BiRefNet and
ACE-Step MIT, Stable Audio 3 the Stability AI Community License. Which one fits this machine and which is suggested
per task: offers.py. A bundle with `needs` only makes
sense on top of that one (and only where ComfyUI supports MOSS -- see app.py).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class BundleFile:
    bundle: str
    repo: str
    path: str          # in the repo
    dir: str           # under the models root (ComfyUI's unet/, text_encoders/, vae/, loras/...)
    name: str          # saved as
    size: int
    sha256: str
    rev: str = "main"  # a commit for repos that aren't the model's own (a changed file there fails the hash anyway)

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{urllib.parse.quote(self.path)}"

    def target(self, root: str) -> str:
        return os.path.join(root, self.dir, self.name)


# MOSS's files besides the main model, shared by `moss` and `moss-gguf`
_MOSS_SHARED: Tuple[BundleFile, ...] = (
    BundleFile("moss", "Comfy-Org/MOSS-Image", "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors", "text_encoders",
               "qwen3.5_9b_w4a8_gptq.safetensors", 7343591088, "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c"),
    BundleFile("moss", "Comfy-Org/Flux-2-Dev", "split_files/vae/flux2-vae.safetensors", "vae",
               "flux2-vae.safetensors", 336213556, "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5"),
    BundleFile("moss", "akhaliq/MOSS-Image-SFT-4-steps", "moss_image_sft_4step_v2.0.safetensors", "loras/MOSS",
               "moss_image_sft_4step_v2.0.safetensors", 1189176752, "154c7f1455c3bf9925945c2f1ea2e4f09d0d0c67256081384a094b2b585f913f"),
    BundleFile("moss", "lodestones/MOSS-Image-SFT-8-steps-dmd", "lora.safetensors", "loras/MOSS",
               "moss-sft-8step-dmd-lodestones.safetensors", 1189176800, "4abb14e39c1a59018907581e609f43616ec6810126144ec2b1d2e6f8969628fe"),
)

FILES: Tuple[BundleFile, ...] = (
    BundleFile("z-image-turbo", "jayn7/Z-Image-Turbo-GGUF", "z_image_turbo-Q6_K.gguf", "unet",
               "z_image_turbo-Q6_K.gguf", 5910505536, "fc137d87b49e06fdd5230d67d6c8cfa42a9e1fd38b65ccd355882450c3eb1c82"),
    BundleFile("z-image-turbo", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-UD-Q6_K_XL.gguf", "text_encoders",
               "Qwen3-4B-UD-Q6_K_XL.gguf", 3658223392, "ac0767b5e9c9f16efe57ce422253a33747970c166c3131c4d4d59d20511f07e1"),
    BundleFile("z-image-turbo", "Tongyi-MAI/Z-Image-Turbo", "vae/diffusion_pytorch_model.safetensors", "vae",
               "z-image-turbo-vae.safetensors", 167666902, "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"),
    BundleFile("qwen-edit-2511", "unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q2_K.gguf", "unet",
               "qwen-image-edit-2511-Q2_K.gguf", 7468022368, "a3d09042b64657970654941aa08d895de29b4d98edf3632a89e70d4d6e23c47c",
               # unsloth replaced the quants on main on 2026-10-29 ("Better quants": other size and hash) -- this is the
               # tested file, at the commit that has it (found 2026-12-03 by checking every pin's headers)
               rev="0d33d9692b4b26212297240d87b0d4719aa4fd06"),
    BundleFile("qwen-edit-2511", "Comfy-Org/Qwen-Image", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders",
               "qwen_2.5_vl_7b_fp8_scaled.safetensors", 9384670680, "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4"),
    BundleFile("qwen-edit-2511", "Comfy-Org/Qwen-Image", "split_files/vae/qwen_image_vae.safetensors", "vae",
               "qwen_image_vae.safetensors", 253806246, "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
    BundleFile("qwen-edit-2511", "lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "loras/Qwen Image",
               "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", 849608296, "22226e8d05d354bb356627d428809f5afd7819399b077238a2b70a82883a904f"),
    BundleFile("ernie-turbo", "unsloth/ERNIE-Image-Turbo-GGUF", "ernie-image-turbo-Q6_K.gguf", "unet",
               "ernie-image-turbo-Q6_K.gguf", 6790267584, "ce2986e3ae22296efce52514bc01401138742bc3594ab16ad269a3b4d92ab4f7"),
    BundleFile("ernie-turbo", "Comfy-Org/ERNIE-Image", "text_encoders/ministral-3-3b.safetensors", "text_encoders",
               "ministral-3-3b.safetensors", 7717637511, "49a750a128863854eac7d85e1a277a7b44bf6ec3646405b84686dfeeca3708ca"),
    BundleFile("ernie-turbo", "baidu/ERNIE-Image-Turbo", "vae/diffusion_pytorch_model.safetensors", "vae",
               "vae_ernie_turbo.safetensors", 168120878, "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04"),
    # MOSS-Image (OpenMOSS, Apache-2.0; ComfyUI >= v0.42): main model int8 (bf16 optional), Qwen3.5 text encoder,
    # FLUX.2's VAE (Apache-2.0 per black-forest-labs/FLUX.2-VAE; ComfyUI's single-file copy), the two turbo LoRAs
    BundleFile("moss", "Comfy-Org/MOSS-Image", "diffusion_models/moss_image_sft_int8_convrot.safetensors", "diffusion_models",
               "moss_image_sft_int8_convrot.safetensors", 5413698958, "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f"),
    *_MOSS_SHARED,
    # MOSS-Image for machines without an NVIDIA GPU (int8 needs CUDA kernels): leejet's Q5_K GGUF of the SFT model
    # (Apache-2.0; leejet = stable-diffusion.cpp's author; QKV fused like ComfyUI's own MOSS model, so ComfyUI-GGUF
    # loads it with patches/comfyui-gguf-moss-image.patch) + the same text encoder, VAE and turbo LoRAs as `moss`
    BundleFile("moss-gguf", "leejet/MOSS-Image-SFT-GGUF", "MOSS-Image-SFT-Q5_K.gguf", "diffusion_models",
               "MOSS-Image-SFT-Q5_K.gguf", 3921943392, "0f4400bafdf52f08d4ad7d2554564fd41a07964f4e4e98ff13045cd1d212720a",
               rev="238daf423f0de65316207453591f275407aac9a7"),
    *(BundleFile("moss-gguf", f.repo, f.path, f.dir, f.name, f.size, f.sha256) for f in _MOSS_SHARED),
    BundleFile("birefnet", "Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", "background_removal",
               "birefnet.safetensors", 444473596, "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154",
               rev="25511f8787e51912e1480706b4e47b8f467fbf72"),
    # FLUX.2 [klein] 4B: unsloth's GGUF (Apache-2.0, pinned commit) + the Qwen3-4B text encoder Z-Image Turbo uses
    # (same model; ComfyUI reads other layers of it for flux2) + FLUX.2's VAE (the one MOSS uses)
    BundleFile("flux2-klein-4b", "unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf", "unet",
               "flux-2-klein-4b-Q8_0.gguf", 4300644928, "24a812e8f9b640e21c784164ea48571d8017ca22873696f4badeeabb006d509c",
               rev="0084d1df98e2e2137fe776d55170bc4792ec1d66"),
    BundleFile("flux2-klein-4b", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-UD-Q6_K_XL.gguf", "text_encoders",
               "Qwen3-4B-UD-Q6_K_XL.gguf", 3658223392, "ac0767b5e9c9f16efe57ce422253a33747970c166c3131c4d4d59d20511f07e1"),
    BundleFile("flux2-klein-4b", "Comfy-Org/Flux-2-Dev", "split_files/vae/flux2-vae.safetensors", "vae",
               "flux2-vae.safetensors", 336213556, "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5"),
    BundleFile("moss-bf16", "Comfy-Org/MOSS-Image", "diffusion_models/moss_image_sft_bf16.safetensors", "diffusion_models",
               "moss_image_sft_bf16.safetensors", 10164655808, "f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f"),
    # Sound effects (2026-10-30): Stable Audio 3 Small SFX + its T5Gemma text encoder, ComfyUI's single-file copies
    # (Stability AI Community License: free below $1M annual revenue; outputs are yours)
    BundleFile("sa3-sfx", "Comfy-Org/stable-audio-3", "checkpoints/stable_audio_3_small_sfx.safetensors", "checkpoints",
               "stable_audio_3_small_sfx.safetensors", 2270384940, "ed9cf1b6172f1a8c2921a9560c21109ff3239524563ced9dce6dcdef41e2f515",
               rev="75aad8836271cb5a5123fb58304fae5d3bb4b0f9"),
    BundleFile("sa3-sfx", "Comfy-Org/stable-audio-3", "text_encoders/t5gemma_b_b_ul2.safetensors", "text_encoders",
               "t5gemma_b_b_ul2.safetensors", 1187264003, "1e1eba25be8872edb0d3c6335c6658fd6388e7b14b60da6e454e404cfcd8150e",
               rev="75aad8836271cb5a5123fb58304fae5d3bb4b0f9"),
    # Music with vocals and lyrics (2026-10-30): ACE-Step 1.5 Turbo, ComfyUI's split files (repo Apache-2.0,
    # upstream ACE-Step MIT)
    *(BundleFile("ace-step", "Comfy-Org/ACE-Step-1.5", f"split_files/{d}/{n}", d, n, size, sha,
                 rev="371bb1680f8c88d8c1083f6ffb6330d3d55bff76") for d, n, size, sha in (
        ("diffusion_models", "acestep_v1.5_turbo.safetensors", 4787825604,
         "3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7"),
        ("text_encoders", "qwen_0.6b_ace15.safetensors", 1191588248,
         "fd4590c82153b8ddb67e15a2e7aaa8afa8b83a858c8a9b82a4831063156aa7a7"),
        ("text_encoders", "qwen_1.7b_ace15.safetensors", 3708523360,
         "ed63e9247d1f55f3ace04fa11e95b085fc82d459c82c5626f0b2e37b91ebd710"),
        ("vae", "ace_1.5_vae.safetensors", 337431732,
         "6de92e3a862acd287e08b024ac90f0783a8635451b728721a33ff03565bcb2bb"))),
    # Wan 2.2 I2V A14B, lightx2v's 4-step distill (260412) as Abiray's GGUF (Apache-2.0, pinned commit) -- high- and
    # low-noise experts -- plus Comfy-Org's umT5 fp8 encoder and Wan 2.1 VAE (Apache-2.0, pinned commit). Checked
    # 2026-12-08 against this machine's files: identical, except the Q4 high-noise file here is 35 bytes shorter (an
    # older upload; HF's has a trailing marker line "Wan2.2_LightX2V_bypass_..." -- weights the same)
    *(BundleFile(b, "Abiray/Wan2.2-LightX2V-260412-4STEP-GGUF",
                 f"{half}_noise_260412/wan2.2_i2v_A14b_{half}_noise_lightx2v_4step_720p_260412-{q}.gguf", "unet",
                 f"wan2.2_i2v_A14b_{half}_noise_lightx2v_4step_720p_260412-{q}.gguf", size, sha,
                 rev="907bf4a2f422543d344982afb51ff6d14255c8d2") for b, half, q, size, sha in (
        ("wan-2.2", "high", "Q4_K_M", 9661569699, "93b4308a129e1d4b6705bc324d1ccb489373d02de7d7e34577f6dcf50b0c4238"),
        ("wan-2.2", "low", "Q4_K_M", 9661569699, "51de4912be4772b5949b34391c3c4835da7d0270ef8a8e48805613af97167457"),
        ("wan-2.2-q3", "high", "Q3_K_M", 7185947299, "39505307a7838f4c9d7341e7c2bc04c311c46d1ba4a677bbab9ac461e13f2c0a"),
        ("wan-2.2-q3", "low", "Q3_K_M", 7185947299, "e7e0b020c04c49ba4b1e3f6830f6f384a774a515c4bac5dd3cc6b4da3aab7d7c"))),
    *(BundleFile(b, "Comfy-Org/Wan-2.2", f"split_files/{d}/{n}", d, n, size, sha,
                 rev="5df3a4a3ed0628002308022198249dbbbd045d09")
      for b in ("wan-2.2", "wan-2.2-q3") for d, n, size, sha in (
        ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6735906897,
         "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
        ("vae", "wan_2.1_vae.safetensors", 253815318,
         "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"))),
)

# Per bundle: what it's for (`tasks`, the plugin contract's words) and roughly how much GPU memory (unified memory on a
# Mac, RAM without a GPU) it needs to run (`need_mb`: the largest model file ComfyUI holds at once + ~1.5 GB for
# sampling, or a measured peak); `runs_on` limits it to kinds of machines (offers.KINDS), `untried_on` says where it
# hasn't run yet. The order is the preference per task: offers.decide() suggests the first that fits.
BUNDLES: Dict[str, Dict[str, Any]] = {
    "z-image-turbo": {"label": "Z-Image Turbo", "license": "Apache-2.0",
                      "description": "Fast, photorealistic images from text -- the default image model",
                      "tasks": ("image",), "need_mb": 8000},                 # 5.6 GB model; Mac peak 13.4 GB keeps all
    "qwen-edit-2511": {"label": "Qwen-Image-Edit 2511", "license": "Apache-2.0",
                       "description": "Edit images by instruction and transfer a style (with the 4-step Lightning LoRA)",
                       "tasks": ("edit", "style"), "need_mb": 10500,          # 8.7 GB fp8 encoder
                       "runs_on": ("nvidia", "cpu"), "runs_on_why": "its fp8 text encoder doesn't run on Apple's GPU"},
    "ernie-turbo": {"label": "ERNIE-Image Turbo", "license": "Apache-2.0",
                    "description": "Fast images from text, a bit more illustrative",
                    "tasks": ("image",), "need_mb": 9000, "untried_on": ("apple",)},   # 7.2 GB encoder
    "birefnet": {"label": "BiRefNet", "license": "MIT",
                 "description": "Remove the background of an image (cut-out figures with transparency)",
                 "tasks": ("cutout",), "need_mb": 1500},                      # ~1 GB VRAM measured
    "flux2-klein-4b": {"label": "FLUX.2 [klein] 4B", "license": "Apache-2.0",
                       "description": "Edit images from up to four reference images in 4 steps (small and fast)",
                       "tasks": ("edit",), "need_mb": 8500},                  # ~8.5 GB measured on the 3090
    "moss": {"label": "MOSS-Image", "license": "Apache-2.0",
             "description": "Text in images, long prompts, things placed where you draw them; with the 4- and 8-step turbo LoRAs",
             "tasks": ("image", "text_in_image"), "need_mb": 9000,          # 6.8 GB w4a8 encoder, 5 GB int8 model
             "runs_on": ("nvidia",), "runs_on_why": "needs an NVIDIA GPU (int8 kernels); MOSS-Image (GGUF) is the one for this machine"},
    "moss-gguf": {"label": "MOSS-Image (GGUF)", "license": "Apache-2.0",
                  "description": "MOSS-Image for Macs and machines without an NVIDIA GPU: a Q5 main model (3.7 GB) "
                                 "instead of int8, with the 4- and 8-step turbo LoRAs",
                  "tasks": ("image", "text_in_image"), "need_mb": 12000,    # Mac peak ~11.4 GB
                  "runs_on": ("apple", "cpu"), "runs_on_why": "for machines without an NVIDIA GPU; MOSS-Image (int8) is the faster one here"},
    "sa3-sfx": {"label": "Stable Audio 3 Small SFX", "license": "Stability AI Community License",
                "description": "Sound effects and ambiences from a description (rain on a tin roof, a creaking door), "
                               "up to two minutes",
                "tasks": ("sfx",), "need_mb": 3500},                          # Mac peak ~3.3 GB
    "ace-step": {"label": "ACE-Step 1.5 Turbo", "license": "MIT",
                 "description": "Songs and background music from a description, with or without lyrics (in many "
                                "languages, German too)",
                 "tasks": ("music",), "need_mb": 6500, "untried_on": ("apple",)},   # 4.5 GB DiT
    "moss-bf16": {"label": "MOSS-Image bf16 main model", "license": "Apache-2.0", "needs": "moss",
                  "description": "The full-precision main model (10 GB) for the bf16 MOSS variants; needs MOSS-Image",
                  "tasks": ("image", "text_in_image"), "need_mb": 11500},     # 9.5 GB model
    # Video (2026-12-08; licences checked that day: Wan 2.2 -> lightx2v's 4-step distill -> Abiray's GGUF, all
    # Apache-2.0). Picture -> video, no sound. LTX-2.5 isn't offered: its int8 text encoder is only in Lightricks'
    # gated repo (token + accepting terms).
    "wan-2.2": {"label": "Wan 2.2 14B video (4 steps, Q4)", "license": "Apache-2.0",
                "description": "Picture -> video: animates a start picture following the prompt, 5 s at 832x480 in "
                               "about 2 min on a 3090; no sound",
                "tasks": ("video", "image_to_video"), "need_mb": 12000,        # 9 GB per expert; ran on a 16 GB card
                "untried_on": ("apple",)},
    "wan-2.2-q3": {"label": "Wan 2.2 14B video (4 steps, Q3)", "license": "Apache-2.0",
                   "description": "The same as smaller files (6.7 GB per half) for cards with less memory; no sound",
                   "tasks": ("video", "image_to_video"), "need_mb": 10000, "untried_on": ("apple",)},
}


def files_of(bundle: str) -> List[BundleFile]:
    return [f for f in FILES if f.bundle == bundle]


def size_mb(bundle: str) -> int:
    return sum(f.size for f in files_of(bundle)) >> 20


def present(bundle: str, root: str) -> bool:
    """Every file of the bundle is there with its size (also files that were already on disk, e.g. moved in by hand)."""
    fs = files_of(bundle)
    return bool(fs) and all(os.path.isfile(f.target(root)) and os.path.getsize(f.target(root)) == f.size for f in fs)


def download(bundle: str, root: str, progress: Optional[Callable[[int], None]] = None,
             opener: Callable[[str], object] = None) -> None:
    """Fetch the missing files of a bundle, each checked against its pinned sha256. Raises on any mismatch -- the
    bad temp file is removed, nothing half-done is left under the real name."""
    opener = opener or (lambda url: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "image-serve"}), timeout=60))
    for f in files_of(bundle):
        dest = f.target(root)
        if os.path.isfile(dest) and os.path.getsize(dest) == f.size:
            if progress:
                progress(f.size)
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        h = hashlib.sha256()
        with opener(f.url) as r, tempfile.NamedTemporaryFile(dir=os.path.dirname(dest), delete=False, prefix=".part-") as out:
            tmp = out.name
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                if progress:
                    progress(len(chunk))
        if h.hexdigest() != f.sha256:
            os.unlink(tmp)
            raise ValueError(f"{f.name}: checksum mismatch -- not installed")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)


def main(argv=None) -> int:
    """python -m image_serve.bundles <bundle> ... : download bundles into the models root (setup.sh --models)."""
    import sys
    from image_serve.config import COMFYUI_MODELS_ROOT
    names = list(argv if argv is not None else sys.argv[1:])
    unknown = [n for n in names if n not in BUNDLES]
    if unknown or not names:
        print(f"bundles: {', '.join(BUNDLES)}", file=sys.stderr)
        return 2
    # on a terminal one line updated in place; into a log (setup through ai-serve, a test report) a line every few
    # seconds -- \r doesn't overwrite there, a 423 MB model left 424 lines (Mac test 2026-12-03); a line per 10 % was
    # too few: "1 / 9285 MB" stood for minutes (owner 2026-12-08)
    live = sys.stdout.isatty()
    for n in names:
        total, done, last = size_mb(n), [0], [time.monotonic()]

        def progress(k: int) -> None:
            done[0] += k
            mb = done[0] >> 20
            if live:
                print(f"\r  {BUNDLES[n]['label']}: {mb} / {total} MB", end="", flush=True)
            elif time.monotonic() - last[0] >= 3:
                last[0] = time.monotonic()
                print(f"  {BUNDLES[n]['label']}: {mb} / {total} MB", flush=True)
        download(n, COMFYUI_MODELS_ROOT, progress)
        if not live:
            print(f"  {BUNDLES[n]['label']}: {done[0] >> 20} / {total} MB", flush=True)
        print(f"{chr(13) if live else ''}  {BUNDLES[n]['label']}: ok ({total} MB)          ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
