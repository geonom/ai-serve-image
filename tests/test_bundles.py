"""Model bundles (image_serve/bundles.py) and the install endpoint: pinned files, checked by sha256 while downloading,
nothing kept on a mismatch; only a known bundle id starts a download, once."""
import hashlib
import io
import time

import pytest
from fastapi.testclient import TestClient

from image_serve import bundles


def test_every_model_bundle_is_pinned():
    for b in bundles.BUNDLES:
        fs = bundles.files_of(b)
        assert fs and all(len(f.sha256) == 64 and f.size > 0 and f.url.startswith("https://huggingface.co/") for f in fs)
    assert bundles.size_mb("z-image-turbo") > 9000            # model + text encoder + VAE


def _fake(content: bytes):
    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): self.close()
    return lambda url: R(content)


def test_download_checks_the_hash(tmp_path, monkeypatch):
    data = b"model bytes"
    f = bundles.BundleFile("t", "o/r", "m.gguf", "unet", "m.gguf", len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(bundles, "FILES", (f,))
    got = []
    bundles.download("t", str(tmp_path), got.append, opener=_fake(data))
    assert (tmp_path / "unet" / "m.gguf").read_bytes() == data and sum(got) == len(data)
    assert bundles.present("t", str(tmp_path))


def test_a_wrong_file_is_never_kept(tmp_path, monkeypatch):
    f = bundles.BundleFile("t", "o/r", "m.gguf", "unet", "m.gguf", 5, hashlib.sha256(b"right").hexdigest())
    monkeypatch.setattr(bundles, "FILES", (f,))
    with pytest.raises(ValueError):
        bundles.download("t", str(tmp_path), opener=_fake(b"wrong"))
    assert list((tmp_path / "unet").iterdir()) == []


def test_install_endpoint(monkeypatch):
    from image_serve import app as plugin
    started = []
    monkeypatch.setattr(bundles, "present", lambda b, root: b == "z-image-turbo")
    monkeypatch.setattr(plugin, "_run_install", lambda b: started.append(b))
    monkeypatch.setattr(plugin, "_install", {})
    c = TestClient(plugin.app)
    items = {i["id"]: i for i in c.get("/plugin/install").json()["items"]}
    assert items["z-image-turbo"]["state"] == "installed" and items["qwen-edit-2511"]["state"] == "missing"
    assert items["qwen-edit-2511"]["size_mb"] > 15000 and items["qwen-edit-2511"]["license"] == "Apache-2.0"
    assert c.post("/plugin/install", json={"id": "../etc"}).status_code == 404
    assert c.post("/plugin/install", json={"id": "z-image-turbo"}).json()["state"] == "installed"   # nothing to do
    assert c.post("/plugin/install", json={"id": "qwen-edit-2511"}).json()["state"] == "downloading"
    c.post("/plugin/install", json={"id": "qwen-edit-2511"})          # already running
    time.sleep(0.1)
    assert started == ["qwen-edit-2511"]


def test_install_items_say_what_they_are_for_and_what_is_suggested_here(monkeypatch):
    # owner's Mac test 2026-12-08: the video page's install fetched an image model -- items now carry tasks, and the
    # plugin ticks one per task that fits this machine (a 10 GB card here)
    from image_serve import app as plugin, config
    from image_serve.offers import Machine
    monkeypatch.setattr(bundles, "present", lambda b, root: False)
    monkeypatch.setattr(config, "machine", lambda: Machine("nvidia", 10 * 1024))
    monkeypatch.setattr(plugin, "_install", {})
    items = {i["id"]: i for i in TestClient(plugin.app).get("/plugin/install").json()["items"]}
    assert items["wan-2.2"]["tasks"] == ["video", "image_to_video"] and items["wan-2.2"]["fits"] is False
    assert items["wan-2.2"]["why"] == "needs ~12 GB, this GPU has 10" and not items["wan-2.2"]["suggested"]
    assert items["wan-2.2-q3"]["suggested"] and items["wan-2.2-q3"]["license"] == "Apache-2.0"
    video = [i for i in items.values() if "video" in i["tasks"] and i["suggested"]]
    assert [i["id"] for i in video] == ["wan-2.2-q3"]                 # one per task, never everything
    assert items["z-image-turbo"]["suggested"] and "video" not in items["z-image-turbo"]["tasks"]
    assert items["comfyui"]["suggested"] and items["comfyui"]["tasks"] == []
    one = TestClient(plugin.app).post("/plugin/install", json={"id": "birefnet"})
    assert one.status_code == 202 and one.json()["tasks"] == ["cutout"]


def test_video_bundles_are_the_catalogs_files():
    # a downloaded bundle must make its catalog row available: same folders and names as video.CATALOG
    from image_serve import video
    for m in ("wan-2.2", "wan-2.2-q3"):
        row = video.resolve(m)
        assert {(f.dir, f.name) for f in bundles.files_of(m)} == set(row.files)


def test_without_comfyui_it_is_offered_and_models_wait_for_it(monkeypatch):
    from image_serve import app as plugin, catalog, config
    monkeypatch.setattr(config, "comfy_ready", lambda: False)
    monkeypatch.setattr(plugin, "_install", {})
    started = []
    monkeypatch.setattr(plugin, "_run_comfy_setup", lambda: started.append("comfyui"))
    c = TestClient(plugin.app)
    items = {i["id"]: i for i in c.get("/plugin/install").json()["items"]}
    assert items["comfyui"]["state"] == "missing" and items["comfyui"]["license"] == "GPL-3.0"
    assert all(r["available"] is False for r in catalog.listing(task="all"))   # files alone can't run
    assert c.post("/plugin/install", json={"id": "comfyui"}).json()["state"] == "downloading"
    time.sleep(0.1)
    assert started == ["comfyui"]


def test_a_model_download_sets_up_comfyui_first(monkeypatch):
    from image_serve import app as plugin, config
    order = []
    monkeypatch.setattr(config, "comfy_ready", lambda: "setup" in order)
    monkeypatch.setattr(plugin, "_setup_comfy", lambda: order.append("setup"))
    monkeypatch.setattr(bundles, "download", lambda b, root, progress=None: order.append(f"download {b}"))
    monkeypatch.setattr(plugin, "_install", {"z-image-turbo": {"state": "downloading", "done": 0}})
    plugin._run_install("z-image-turbo")
    assert order == ["setup", "download z-image-turbo"] and plugin._install["z-image-turbo"]["state"] == "installed"


def test_a_bundle_never_needs_itself():
    for b, info in bundles.BUNDLES.items():
        assert info.get("needs") in (None, *[x for x in bundles.BUNDLES if x != b])


def test_into_a_log_the_progress_shows_every_few_seconds_not_every_ten_percent(monkeypatch, capsys):
    # owner 2026-12-08: setup through ai-serve showed "Z-Image Turbo: 1 / 9285 MB" for minutes -- into a log a line
    # came only every 10 % (928 MB). Now a line every few seconds (and at the end), still not one per chunk.
    import sys
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    name = next(iter(bundles.BUNDLES))
    monkeypatch.setattr(bundles, "size_mb", lambda n: 9285)
    clock = [0.0]
    monkeypatch.setattr(bundles.time, "monotonic", lambda: clock[0])

    def download(n, root, progress):
        for _ in range(60):                 # 60 chunks of 1 MB, 1 s apart
            clock[0] += 1.0
            progress(1 << 20)
    monkeypatch.setattr(bundles, "download", download)
    assert bundles.main([name]) == 0
    lines = [l for l in capsys.readouterr().out.splitlines() if "/ 9285 MB" in l]
    assert 10 <= len(lines) <= 25                                       # about every 3 s, not 60 and not 1
    assert lines[-1].strip().endswith("60 / 9285 MB")                   # the last count is there
