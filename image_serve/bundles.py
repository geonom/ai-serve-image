"""Model bundles image-serve can download on request (plugin contract endpoint `install`, ai-serve-ui docs/plugins.md).

A catalog model needs several files: the diffusion model, its text encoder, its VAE (and for Qwen-Image-Edit the
Lightning LoRA its workflow uses). Each file is pinned here by Hugging Face repo, path, size and sha256 -- the same
files this plugin was tested with (2026-10-22, sha256 compared with the files on the owner's machine). A download
streams to a temp file next to its target, hashes while writing, and is moved into place only when the hash matches;
nothing from the request but the bundle id is used. All models here: Apache-2.0 (Wan 2.2 video too), BiRefNet and
ACE-Step MIT, Stable Audio 3 the Stability AI Community License, LTX-2.5 the LTX-2 Community License. Which one fits
this machine and which is suggested per task: offers.py. A bundle with `needs` only makes
sense on top of that one (and only where ComfyUI supports MOSS -- see app.py).

Some files exist nowhere as one open download and are *assembled* here (AssembledFile, 2026-12-08): LTX-2.5's text
encoder is Comfy-Org's Gemma 4 12B int8 (Apache-2.0, ungated) plus LTX's four projection tensors, read by HTTP byte
range out of unsloth's 26 GB ungated bf16 encoder (only ~2.3 GB of it). The base file is checked by its sha256 while it
streams, each tensor by its own, the written file by its own; any mismatch or error removes the temp file, so nothing
half-done or wrong is ever left under the real name (as for whole files). Neither kind resumes: an interrupted
download starts that file again.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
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


@dataclass(frozen=True)
class Remote:
    """A file in a Hugging Face repo, read in parts (byte ranges)."""
    repo: str
    path: str
    rev: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{urllib.parse.quote(self.path)}"


@dataclass(frozen=True)
class Tensor:
    name: str
    size: int          # bytes of its data
    sha256: str        # of its data


@dataclass(frozen=True)
class AssembledFile:
    """One safetensors file written here: `base`'s header entries, metadata and data (whole download, checked by its
    sha256), then `tensors` appended -- each read by byte range from `source` (located through that file's own
    header) and checked by its sha256; dtype and shape come from that header. The new header is the base's entries,
    the added ones in this order with offsets after the base's last tensor, then `__metadata__`; compact JSON padded
    with spaces to 8 bytes. The result must match `sha256`. `instead`: other files (dir, name, size) that serve the
    same purpose -- when one of them is here, nothing is built (e.g. Lightricks' own encoder, fetched with a token)."""
    bundle: str
    dir: str
    name: str
    size: int
    sha256: str
    base: "BundleFile"
    source: Remote
    tensors: Tuple[Tensor, ...]
    instead: Tuple[Tuple[str, str, int], ...] = ()

    @property
    def download_size(self) -> int:
        return self.base.size + sum(t.size for t in self.tensors)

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
    # LTX-2.5 (2026-12-08; LTX-2 Community License: free, also commercially, below USD 10M annual revenue): unsloth's
    # ungated repo (pinned commit; VAEs and upscaler unmodified copies of Lightricks' files per its NOTICE) -- the
    # distilled GGUF saved under unet/ -- plus the assembled open text encoder (LTX_ENCODER below)
    *(BundleFile(b, "unsloth/LTX-2.5-GGUF", f"distilled/{n}", "unet", n, size, sha,
                 rev="ac3c540c6025903784336e99b2dc179385c4c3b7") for b, n, size, sha in (
        ("ltx-2.5-q4", "ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", 14000234880,
         "55442750eb0013d94fffaa4dadb577c5f4dc07107ec04389d41444f6e517d980"),
        ("ltx-2.5-q3", "ltx-2.5-22b-distilled-UD-Q3_K_XL.gguf", 12000207232,
         "252fef358340eba8d8a0427641b56e1d034ad1f4f8c307a507b7b265a0f8ff22"),
        ("ltx-2.5-q2", "ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf", 9500270976,
         "d6fdc7e117f1a9780bdbe15c898d63c12a7d747847f54b276b69a6be5ce3c57d"))),
    *(BundleFile(b, "unsloth/LTX-2.5-GGUF", f"{d}/{n}", d, n, size, sha, rev="ac3c540c6025903784336e99b2dc179385c4c3b7")
      for b in ("ltx-2.5-q4", "ltx-2.5-q3", "ltx-2.5-q2") for d, n, size, sha in (
        ("vae", "ltx-2.5-video-vae-conv-bf16.safetensors", 1452269922,
         "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
        ("vae", "ltx-2.5-audio-vae-bf16.safetensors", 364866540,
         "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"),
        ("latent_upscale_models", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", 995778752,
         "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8"))),
)

# LTX-2.5's text encoder from open files only (built and run on the 3090 2026-12-08: LTX-2.5 Q3, 5 s 1024x576 with
# sound in 80 s, the spoken sentence word for word): Comfy-Org's Gemma 4 12B int8 (Apache-2.0, ungated) + the four
# LTX projection tensors from unsloth's ungated bf16 with-proj encoder (byte-identical to those in Lightricks' gated
# int8 file). Lightricks' own file (token route, docs/ltx.md) serves as well -- then nothing is built.
LTX_ENCODER_NAME = "gemma4-12b-with-proj-ltx-2.5-open-int8-convrot.safetensors"


def _ltx_encoder(bundle: str) -> AssembledFile:
    return AssembledFile(
        bundle, "text_encoders", LTX_ENCODER_NAME, 14367357514,
        "51315effac9ab8068852b8041615434347dee0399bb0c008390cb51880dc9128",
        base=BundleFile(bundle, "Comfy-Org/gemma-4", "text_encoders/gemma4_12b_int8_convrot.safetensors", "text_encoders",
                        "gemma4_12b_int8_convrot.safetensors", 12055234634,
                        "bf77dc0b435c487a638909d8f2ccf5a7e4c9838e7bc56545ea6e251a603c5793",
                        rev="63d0f7c476756b88910170c1df75e2384ea1af31"),
        source=Remote("unsloth/LTX-2.5-GGUF", "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
                      "ac3c540c6025903784336e99b2dc179385c4c3b7"),
        tensors=(
            Tensor("text_embedding_projection.audio_aggregate_embed.bias", 4096,
                   "570ecf6ca4b99a93da9369bae90f7715ea4e49578bbb24cfff4a2e07a12b52ea"),
            Tensor("text_embedding_projection.audio_aggregate_embed.weight", 770703360,
                   "a8c597099afc4b5ed9f9087327000532b5a36d39a2d566053c8440a814efe872"),
            Tensor("text_embedding_projection.video_aggregate_embed.bias", 8192,
                   "ab66b4759c09baab4532b2a81f22ed2b6bbbef38f9e3df01f94dc452cfa8990e"),
            Tensor("text_embedding_projection.video_aggregate_embed.weight", 1541406720,
                   "9466bea962edd047bf8782329263ec357e72677fcfb94c0f2191e32dcdf254b1")),
        )


ASSEMBLED: Tuple[AssembledFile, ...] = tuple(_ltx_encoder(b) for b in ("ltx-2.5-q4", "ltx-2.5-q3", "ltx-2.5-q2"))

LTX_LICENSE = "LTX-2 Community License (free below $10M revenue)"

# Per bundle: what it's for (`tasks`, the plugin contract's words) and roughly how much GPU memory (unified memory on a
# Mac, RAM without a GPU) it needs to run (`need_mb`: the largest model file ComfyUI holds at once + ~1.5 GB for
# sampling, or a measured peak); `runs_on` limits it to kinds of machines (offers.KINDS), `untried_on` says where it
# hasn't run yet, `note` adds a word per kind of machine. The order is the preference per task: offers.decide() suggests the first that fits.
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
    # Video (2026-12-08; licences checked that day). LTX-2.5 first: text or picture -> video with sound, the plugin's
    # default video model. Its int8 text encoder used to be only in Lightricks' gated repo; now assembled from open
    # files (ASSEMBLED). need_mb: the GGUF + ~2 GB (ComfyUI frees the 14 GB encoder before the video model when
    # short; Q3 ran on a 16 GB 4060 Ti). Q4 and Q2 never ran anywhere yet -- offered, never ticked.
    "ltx-2.5-q4": {"label": "LTX-2.5 video (Q4)", "license": LTX_LICENSE,
                   "description": "Text or picture -> video with sound (voices, ambience); unsloth's Q4 (14 GB), "
                                  "the open text encoder built from Comfy-Org's Gemma 4 + LTX's projection",
                   "tasks": ("video", "text_to_video", "image_to_video"), "need_mb": 16000, "need_mb_apple": 20500, "slow_over_on": ("apple",),
                   "untried_on": ("nvidia", "apple")},
    "ltx-2.5-q3": {"label": "LTX-2.5 video (Q3)", "license": LTX_LICENSE,
                   "description": "Text or picture -> video with sound (voices, ambience); unsloth's Q3 (12 GB): 5 s "
                                  "at 1024x576 in 80 s on a 3090, 4 s in ~65 s on a 16 GB 4060 Ti",
                   "tasks": ("video", "text_to_video", "image_to_video"), "need_mb": 14000,
                   # measured on a 24 GB Mac (6.12.): a peak of ~18.5 GB (the GPU manager's learned need), past the
                   # ~16 GB such a Mac lets its GPU use -- it refused LTX there from then on (owner's test 2026-12-08)
                   "need_mb_apple": 18600, "slow_over_on": ("apple",),
                   "note": {"apple": "24 GB Mac: 4 s at 512x512 ~4 min, 768x768 ~14 min"}},
    "ltx-2.5-q2": {"label": "LTX-2.5 video (Q2)", "license": LTX_LICENSE,
                   "description": "The same as unsloth's Q2 (9.5 GB) for cards with less memory; with sound",
                   "tasks": ("video", "text_to_video", "image_to_video"), "need_mb": 11500, "need_mb_apple": 16500, "slow_over_on": ("apple",),
                   "untried_on": ("nvidia", "apple")},
    # Wan 2.2: lightx2v's 4-step distill -> Abiray's GGUF, all Apache-2.0. Picture -> video, no sound.
    "wan-2.2": {"label": "Wan 2.2 14B video (4 steps, Q4)", "license": "Apache-2.0",
                "description": "Picture -> video: animates a start picture following the prompt, 5 s at 832x480 in "
                               "about 2 min on a 3090; no sound",
                "tasks": ("video", "image_to_video"), "need_mb": 12000,        # 9 GB per expert; ran on a 16 GB card
                "untried_on": ("apple",)},
    "wan-2.2-q3": {"label": "Wan 2.2 14B video (4 steps, Q3)", "license": "Apache-2.0",
                   "description": "The same as smaller files (6.7 GB per half) for cards with less memory; no sound",
                   "tasks": ("video", "image_to_video"), "need_mb": 10000, "untried_on": ("apple",)},
}


def files_of(bundle: str) -> List[Any]:
    """The bundle's files: BundleFile (one download) and AssembledFile (built here) alike -- both have dir, name,
    size, sha256, target()."""
    return [f for f in FILES if f.bundle == bundle] + [f for f in ASSEMBLED if f.bundle == bundle]


def size_mb(bundle: str) -> int:
    return sum(f.size for f in files_of(bundle)) >> 20


def _here(f: Any, root: str) -> bool:
    """The file is there with its size -- or, for an assembled one, a file that serves instead of it."""
    others = [(d, n, size) for d, n, size in getattr(f, "instead", ())]
    for d, n, size in [(f.dir, f.name, f.size)] + others:
        p = os.path.join(root, d, n)
        if os.path.isfile(p) and os.path.getsize(p) == size:
            return True
    return False


def present(bundle: str, root: str) -> bool:
    """Every file of the bundle is there with its size (also files that were already on disk, e.g. moved in by hand)."""
    fs = files_of(bundle)
    return bool(fs) and all(_here(f, root) for f in fs)


def _default_opener(url: str, span: Optional[Tuple[int, int]] = None):
    """GET `url`; with `span` (first, last byte -- inclusive) only those bytes, and the server must say 206."""
    headers = {"User-Agent": "image-serve"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    if span and getattr(r, "status", None) != 206:
        r.close()
        raise ValueError(f"{url}: the server ignored the byte range")
    return r


def _read(r, n: int, sink: Callable[[bytes], None]) -> None:
    """Exactly n bytes from r into sink, in chunks; fewer = an error."""
    left = n
    while left:
        chunk = r.read(min(left, 1 << 20))
        if not chunk:
            raise ValueError(f"the download ended {left} bytes early")
        sink(chunk)
        left -= len(chunk)


MAX_HEADER = 100 << 20      # safetensors' own limit for the JSON header


def _header(data: bytes, what: str) -> Dict[str, Any]:
    try:
        h = json.loads(data)
    except ValueError:
        raise ValueError(f"{what}: not a safetensors header")
    if not isinstance(h, dict):
        raise ValueError(f"{what}: not a safetensors header")
    return h


def _span(entry: Any, what: str) -> Tuple[int, int]:
    off = entry.get("data_offsets") if isinstance(entry, dict) else None
    if not (isinstance(off, list) and len(off) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in off)
            and 0 <= off[0] <= off[1]):
        raise ValueError(f"{what}: no valid data_offsets")
    return off[0], off[1]


def _fetch(f: BundleFile, root: str, progress: Callable[[int], None], opener: Callable) -> None:
    dest = f.target(root)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    h = hashlib.sha256()
    out = tempfile.NamedTemporaryFile(dir=os.path.dirname(dest), delete=False, prefix=".part-")
    try:
        with opener(f.url) as r, out:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                progress(len(chunk))
        if h.hexdigest() != f.sha256:
            raise ValueError(f"{f.name}: checksum mismatch -- not installed")
        os.chmod(out.name, 0o644)
        os.replace(out.name, dest)
    except BaseException:
        out.close()
        if os.path.exists(out.name):
            os.unlink(out.name)
        raise


def _assemble(f: AssembledFile, root: str, progress: Callable[[int], None], opener: Callable) -> None:
    """Build f (see AssembledFile) in a temp file next to its target; moved into place only when every part and the
    whole matched their sha256."""
    src, base = f.source.path.rsplit("/", 1)[-1], f.base.path.rsplit("/", 1)[-1]

    def ranged(a: int, b: int, sink: Callable[[bytes], None]) -> None:
        with opener(f.source.url, (a, b)) as r:
            _read(r, b - a + 1, lambda c: (sink(c), progress(len(c))))

    # 1. where the tensors lie in the remote file: its own header (8 bytes length, then JSON)
    buf = bytearray()
    ranged(0, 7, buf.extend)
    n = struct.unpack("<Q", bytes(buf))[0]
    if not 0 < n <= MAX_HEADER:
        raise ValueError(f"{src}: not a safetensors file")
    buf = bytearray()
    ranged(8, 7 + n, buf.extend)
    remote = _header(bytes(buf), src)
    parts = []
    for t in f.tensors:
        e = remote.get(t.name)
        if not isinstance(e, dict):
            raise ValueError(f"{src}: has no tensor {t.name}")
        a, b = _span(e, f"{src} {t.name}")
        if b - a != t.size or not isinstance(e.get("dtype"), str) or not isinstance(e.get("shape"), list):
            raise ValueError(f"{src}: {t.name} is not the pinned tensor")
        parts.append((t, e["dtype"], e["shape"], 8 + n + a, 8 + n + b - 1))

    dest = f.target(root)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    out = tempfile.NamedTemporaryFile(dir=os.path.dirname(dest), delete=False, prefix=".part-")
    whole = hashlib.sha256()

    def write(chunk: bytes) -> None:
        out.write(chunk)
        whole.update(chunk)
    try:
        with out:
            # 2. the base file, whole: its header (extended) and its tensors' data
            base_hash = hashlib.sha256()
            with opener(f.base.url) as r:
                def take(k: int) -> bytes:
                    got = bytearray()
                    _read(r, k, got.extend)
                    base_hash.update(got)
                    progress(k)
                    return bytes(got)
                bn = struct.unpack("<Q", take(8))[0]
                if not 0 < bn <= MAX_HEADER:
                    raise ValueError(f"{base}: not a safetensors file")
                hdr = _header(take(bn), base)
                meta = hdr.pop("__metadata__", None)
                end = max((_span(v, f"{base} {k}")[1] for k, v in hdr.items()), default=0)
                pos = end
                for t, dtype, shape, _, _ in parts:
                    if t.name in hdr:
                        raise ValueError(f"{base}: already has {t.name}")
                    hdr[t.name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + t.size]}
                    pos += t.size
                if meta:
                    hdr["__metadata__"] = meta
                hb = json.dumps(hdr, separators=(",", ":")).encode()
                hb += b" " * ((8 - len(hb) % 8) % 8)
                write(struct.pack("<Q", len(hb)))
                write(hb)
                copied = 0
                while True:                        # the rest streams; only the tensors' data goes into the output
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    base_hash.update(chunk)
                    progress(len(chunk))
                    if copied < end:
                        piece = chunk[:end - copied]
                        write(piece)
                        copied += len(piece)
            if copied < end or base_hash.hexdigest() != f.base.sha256:
                raise ValueError(f"{base}: checksum mismatch -- not installed")
            # 3. each tensor by its byte range, checked by its own sha256
            for t, _, _, a, b in parts:
                h = hashlib.sha256()
                ranged(a, b, lambda c: (h.update(c), write(c)))
                if h.hexdigest() != t.sha256:
                    raise ValueError(f"{src}: {t.name} differs from the pinned one -- not installed")
        if whole.hexdigest() != f.sha256:
            raise ValueError(f"{f.name}: checksum mismatch after building -- not installed")
        os.chmod(out.name, 0o644)
        os.replace(out.name, dest)
    except BaseException:
        out.close()
        if os.path.exists(out.name):
            os.unlink(out.name)
        raise


def download(bundle: str, root: str, progress: Optional[Callable[[int], None]] = None,
             opener: Callable[..., object] = None) -> None:
    """Fetch the missing files of a bundle, each checked against its pinned sha256 (assembled ones: every part and
    the result). Raises on any mismatch or error -- the temp file is removed, nothing half-done is left under the
    real name. `opener(url)` / `opener(url, (first, last))` returns a readable context manager. `progress` gets every
    downloaded byte (and a file's size when it is already here)."""
    opener = opener or _default_opener
    tick = progress or (lambda n: None)
    for f in files_of(bundle):
        if _here(f, root):
            tick(f.size)
            continue
        if isinstance(f, AssembledFile):
            _assemble(f, root, tick, opener)
        else:
            _fetch(f, root, tick, opener)


# Lightricks' gated int8 text encoder (Lightricks/LTX-2.5, text_encoders/), for LTX_TEXT_ENCODER=lightricks: its size and
# sha256 as computed here on 2026-12-09 from the file every LTX run used until then (the gated repository's listing
# needs a token; the file is the one `hf download Lightricks/LTX-2.5 ...` gave on 2026-11-13).
LTX_LIGHTRICKS_SIZE = 15372969374
LTX_LIGHTRICKS_SHA256 = "6ce688a0aa98a5fa36a9f1e6c3f42152a498cc2b53ee8c15674c64244f91487f"


def adopt_lightricks_encoder(src: str, models_root: str) -> str:
    """Check Lightricks' encoder file against its pinned size and sha256, then link it (a hard link: no second copy;
    a copy across file systems) into text_encoders/ai-serve-image/ -- the one place LTX_TEXT_ENCODER=lightricks reads.
    A file that differs is refused and nothing is placed. Returns the place."""
    from image_serve.video import LTX_TE_LIGHTRICKS
    if not os.path.isfile(src) or os.path.getsize(src) != LTX_LIGHTRICKS_SIZE:
        raise ValueError(f"{src}: not Lightricks' encoder (expected {LTX_LIGHTRICKS_SIZE} bytes)")
    h = hashlib.sha256()
    with open(src, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != LTX_LIGHTRICKS_SHA256:
        raise ValueError(f"{src}: sha256 differs from Lightricks' encoder -- not placed")
    dest_dir = os.path.join(models_root, "text_encoders", "ai-serve-image")
    dest = os.path.join(dest_dir, LTX_TE_LIGHTRICKS)
    os.makedirs(dest_dir, exist_ok=True)
    if os.path.exists(dest):
        if os.path.samefile(src, dest):
            return dest
        raise ValueError(f"{dest} exists already -- remove it first")
    try:
        os.link(src, dest)
    except OSError:
        import shutil
        shutil.copyfile(src, dest + ".part")
        os.replace(dest + ".part", dest)
    return dest


def main(argv=None) -> int:
    """python -m image_serve.bundles <bundle> ... : download bundles into the models root (setup.sh --models)."""
    import sys
    from image_serve.config import COMFYUI_MODELS_ROOT
    names = list(argv if argv is not None else sys.argv[1:])
    if names[:1] == ["adopt-lightricks-encoder"]:
        if len(names) != 2:
            print("bundles adopt-lightricks-encoder <Lightricks' gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot."
                  "safetensors>", file=sys.stderr)
            return 2
        try:
            print(f"placed: {adopt_lightricks_encoder(names[1], COMFYUI_MODELS_ROOT)} -- set LTX_TEXT_ENCODER=lightricks "
                  f"in .env and restart image-serve")
        except ValueError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 1
        return 0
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
