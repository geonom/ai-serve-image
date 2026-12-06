"""ComfyUI's start flags per kind of machine: on Apple Silicon every VAE runs in fp32 (Stable Audio 3's audio VAE
gave only noise in bf16 on Metal); elsewhere nothing is added."""
from image_serve import comfy


def test_apple_silicon_gets_fp32_vae():
    assert comfy.platform_args("Darwin", "arm64") == ["--fp32-vae"]


def test_other_machines_get_nothing_extra():
    assert comfy.platform_args("Linux", "x86_64") == []
    assert comfy.platform_args("Darwin", "x86_64") == []      # an Intel Mac: not measured, left as it was
    assert comfy.platform_args("Windows", "AMD64") == []
