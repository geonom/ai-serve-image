"""ComfyUI's start flags per kind of machine. Apple Silicon: every VAE in fp32 (Stable Audio 3's audio VAE gave only
noise in bf16 on Metal); a video job on a Mac with up to 24 GB also frees each model after use (LTX's encoder and
model together pushed a 24 GB Mac into swap). Elsewhere nothing is added, so nothing is ever restarted for it."""
from image_serve import comfy, video


def test_apple_silicon_gets_fp32_vae():
    assert comfy.platform_args("Darwin", "arm64", 24) == ["--fp32-vae"]


def test_video_on_a_small_mac_frees_models_after_use():
    assert comfy.platform_args("Darwin", "arm64", 24, video=True) == ["--fp32-vae", "--disable-smart-memory"]
    assert comfy.platform_args("Darwin", "arm64", 16, video=True) == ["--fp32-vae", "--disable-smart-memory"]
    assert comfy.platform_args("Darwin", "arm64", 64, video=True) == ["--fp32-vae"]


def test_other_machines_get_nothing_extra():
    assert comfy.platform_args("Linux", "x86_64", 96, video=True) == []
    assert comfy.platform_args("Darwin", "x86_64", 16) == []      # an Intel Mac: not measured, left as it was
    assert comfy.platform_args("Windows", "AMD64", 16, video=True) == []


def test_restart_only_when_a_memory_flag_changes():
    run = ["python", "main.py", "--fp32-vae"]
    assert comfy.mode_differs(run, ["--fp32-vae", "--disable-smart-memory"])
    assert comfy.mode_differs(run + ["--disable-smart-memory"], ["--fp32-vae"])
    assert not comfy.mode_differs(run, ["--fp32-vae"])
    assert not comfy.mode_differs(["python", "main.py"], [])                  # Linux: never


def test_ltx_offers_512_square():
    assert all("512x512" in m.resolutions and "512x512" not in video.TWO_STAGE
               for m in video.CATALOG if m.family == "ltx-2.5")
