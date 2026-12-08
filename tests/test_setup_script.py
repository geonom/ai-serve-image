"""setup.sh without --models sets up ComfyUI and its Python only -- no model (owner's Mac test 2026-12-08: a click on
the video page ran it with --models z-image-turbo and fetched 9.3 GB of an image model). Checked with --dry-run in an
empty copy: nothing is installed or downloaded."""
import shutil
import subprocess

import pytest

from image_serve.config import HERE


def _dry(tmp_path, *args):
    shutil.copy(HERE / "setup.sh", tmp_path / "setup.sh")
    r = subprocess.run(["bash", str(tmp_path / "setup.sh"), "--dry-run", *args], capture_output=True, text=True,
                       timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_without_models_only_comfyui_is_set_up(tmp_path):
    out = _dry(tmp_path)
    assert "git clone" in out and "ComfyUI" in out
    assert "image_serve.bundles" not in out and "== models" not in out


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_models_only_when_named(tmp_path):
    out = _dry(tmp_path, "--models", "wan-2.2-q3")
    assert "image_serve.bundles wan-2.2-q3" in out
