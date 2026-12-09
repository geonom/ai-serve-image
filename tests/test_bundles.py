"""Model bundles (image_serve/bundles.py) and the install endpoint: pinned files, checked by sha256 while downloading,
nothing kept on a mismatch; only a known bundle id starts a download, once."""
import hashlib
import io
import os
import time

import pytest
from fastapi.testclient import TestClient

from image_serve import bundles


def test_every_model_bundle_is_pinned():
    for b in bundles.BUNDLES:
        fs = bundles.files_of(b)
        assert fs
        for f in fs:
            assert len(f.sha256) == 64 and f.size > 0
            parts = [f.base, f.source] if isinstance(f, bundles.AssembledFile) else [f]
            assert all(p.url.startswith("https://huggingface.co/") for p in parts)
            if isinstance(f, bundles.AssembledFile):
                assert f.tensors and all(len(t.sha256) == 64 and t.size > 0 for t in f.tensors)
                assert len(f.base.rev) == 40 and len(f.source.rev) == 40           # pinned commits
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
    # a downloaded bundle must make its catalog row available: same folders and names as video.CATALOG (LTX: plus
    # the latent upscaler its 2-stage sizes use)
    from image_serve import video
    for m in ("wan-2.2", "wan-2.2-q3", "ltx-2.5-q4", "ltx-2.5-q3", "ltx-2.5-q2"):
        row = video.resolve(m)
        extra = {("latent_upscale_models", video.UPSCALER)} if m.startswith("ltx") else set()
        assert {(f.dir, f.name) for f in bundles.files_of(m)} == set(row.files) | extra
    # the encoder is always the plugin's own (owner 2026-12-09): no other file "serves instead" of it
    enc = next(f for f in bundles.files_of("ltx-2.5-q3") if isinstance(f, bundles.AssembledFile))
    assert enc.name == video.LTX_TE_OPEN and not enc.instead


def test_ltx_bundles_bring_the_open_encoder_and_say_their_licence():
    for b in ("ltx-2.5-q4", "ltx-2.5-q3", "ltx-2.5-q2"):
        info = bundles.BUNDLES[b]
        assert info["tasks"] == ("video", "text_to_video", "image_to_video")
        assert len(info["license"]) <= 60 and "$10M" in info["license"]      # the gateway cuts at 60
        assert len(info["description"]) <= 300
    # GiB: the encoder (14.4 GB) + VAEs + upscaler (2.8 GB) + the GGUF (14 / 12 / 9.5 GB)
    assert [bundles.size_mb(b) // 1024 for b in ("ltx-2.5-q4", "ltx-2.5-q3", "ltx-2.5-q2")] == [29, 27, 24]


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


# ------------------------------------------------------------------ assembled files (LTX-2.5's open text encoder)

import json
import struct


def _safetensors(tensors, meta=None) -> bytes:
    """A small safetensors file: {name: bytes} in that order (dtype U8, shape [len])."""
    hdr, pos = {}, 0
    for name, data in tensors.items():
        hdr[name] = {"dtype": "U8", "shape": [len(data)], "data_offsets": [pos, pos + len(data)]}
        pos += len(data)
    if meta:
        hdr["__metadata__"] = meta
    hb = json.dumps(hdr).encode()
    return struct.pack("<Q", len(hb)) + hb + b"".join(tensors.values())


BASE = _safetensors({"model.a": b"A" * 100, "model.b": b"B" * 37}, meta={"format": "pt"})
REMOTE = _safetensors({"model.a": b"a" * 5000, "proj.bias": b"\x01" * 64, "model.z": b"z" * 3000,
                       "proj.weight": b"\x02" * 999})


def _expected() -> bytes:
    """What the result must be, written out by hand: the base's entries, the two tensors after its last one, then
    the metadata; compact JSON padded to 8 bytes; the base's data, then the tensors'."""
    hdr = {"model.a": {"dtype": "U8", "shape": [100], "data_offsets": [0, 100]},
           "model.b": {"dtype": "U8", "shape": [37], "data_offsets": [100, 137]},
           "proj.bias": {"dtype": "U8", "shape": [64], "data_offsets": [137, 201]},
           "proj.weight": {"dtype": "U8", "shape": [999], "data_offsets": [201, 1200]},
           "__metadata__": {"format": "pt"}}
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return struct.pack("<Q", len(hb)) + hb + b"A" * 100 + b"B" * 37 + b"\x01" * 64 + b"\x02" * 999


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _assembled(**change):
    f = dict(bundle="t", dir="text_encoders", name="enc.safetensors", size=len(_expected()), sha256=_sha(_expected()),
             base=bundles.BundleFile("t", "o/base", "base.safetensors", "", "", len(BASE), _sha(BASE), rev="b" * 40),
             source=bundles.Remote("o/remote", "dir/remote.safetensors", "r" * 40),
             tensors=(bundles.Tensor("proj.bias", 64, _sha(b"\x01" * 64)),
                      bundles.Tensor("proj.weight", 999, _sha(b"\x02" * 999))),
             instead=(("text_encoders", "gated.safetensors", 4),))
    f.update(change)
    return bundles.AssembledFile(**f)


class _Server:
    """Fake Hugging Face: whole files and byte ranges (inclusive, like HTTP Range); records what was asked."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def __call__(self, url, span=None):
        self.asked.append((url.rsplit("/", 1)[-1], span))
        data = self.files[url]
        if span:
            data = data[span[0]:span[1] + 1]

        class R(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): self.close()
        return R(data)


def _server(f, base=BASE, remote=REMOTE):
    return _Server({f.base.url: base, f.source.url: remote})


def _install(monkeypatch, f):
    monkeypatch.setattr(bundles, "FILES", ())
    monkeypatch.setattr(bundles, "ASSEMBLED", (f,))


def test_an_assembled_file_is_built_from_the_base_and_ranges_of_the_remote_file(tmp_path, monkeypatch):
    f = _assembled()
    _install(monkeypatch, f)
    srv, got = _server(f), []
    bundles.download("t", str(tmp_path), got.append, opener=srv)
    assert (tmp_path / "text_encoders" / "enc.safetensors").read_bytes() == _expected()
    assert os.listdir(tmp_path / "text_encoders") == ["enc.safetensors"]
    # the remote file is never fetched whole: its header (length, JSON), then exactly each tensor's bytes
    n = struct.unpack("<Q", REMOTE[:8])[0]
    hdr = json.loads(REMOTE[8:8 + n])
    spans = [s for name, s in srv.asked if name == "remote.safetensors"]
    assert spans == [(0, 7), (8, 7 + n)] + [(8 + n + hdr[t]["data_offsets"][0], 8 + n + hdr[t]["data_offsets"][1] - 1)
                                             for t in ("proj.bias", "proj.weight")]
    assert ("base.safetensors", None) in srv.asked
    assert sum(got) == 8 + n + len(BASE) + 64 + 999                      # every downloaded byte counted
    assert bundles._here(f, str(tmp_path))


def test_a_wrong_tensor_is_refused_and_nothing_is_left(tmp_path, monkeypatch):
    f = _assembled()
    _install(monkeypatch, f)
    forged = REMOTE.replace(b"\x02" * 999, b"\x03" * 999)               # same size, other bytes
    with pytest.raises(ValueError, match="proj.weight differs"):
        bundles.download("t", str(tmp_path), opener=_server(f, remote=forged))
    assert os.listdir(tmp_path / "text_encoders") == []


def test_a_tensor_of_another_size_or_a_missing_one_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    for tensors, msg in (((bundles.Tensor("proj.bias", 65, "0" * 64),), "not the pinned tensor"),
                         ((bundles.Tensor("proj.gone", 64, "0" * 64),), "has no tensor proj.gone")):
        f = _assembled(tensors=tensors)
        _install(monkeypatch, f)
        srv = _server(f)
        with pytest.raises(ValueError, match=msg):
            bundles.download("t", str(tmp_path), opener=srv)
        assert all(name == "remote.safetensors" for name, _ in srv.asked)   # the 12 GB base never started
        assert not (tmp_path / "text_encoders").exists() or os.listdir(tmp_path / "text_encoders") == []


def test_a_wrong_base_file_is_refused(tmp_path, monkeypatch):
    f = _assembled()
    _install(monkeypatch, f)
    other = _safetensors({"model.a": b"X" * 100, "model.b": b"B" * 37}, meta={"format": "pt"})
    with pytest.raises(ValueError, match="base.safetensors: checksum mismatch"):
        bundles.download("t", str(tmp_path), opener=_server(f, base=other))
    assert os.listdir(tmp_path / "text_encoders") == []


def test_a_result_that_differs_from_the_pinned_one_is_not_kept(tmp_path, monkeypatch):
    f = _assembled(sha256="0" * 64)
    _install(monkeypatch, f)
    with pytest.raises(ValueError, match="after building"):
        bundles.download("t", str(tmp_path), opener=_server(f))
    assert os.listdir(tmp_path / "text_encoders") == []


def test_a_broken_connection_leaves_nothing_behind(tmp_path, monkeypatch):
    f = _assembled()
    _install(monkeypatch, f)
    srv = _server(f)

    def flaky(url, span=None):
        if span and span[0] > 8 + 1000:                                  # the first tensor's range
            raise OSError("connection reset")
        return srv(url, span)
    with pytest.raises(OSError):
        bundles.download("t", str(tmp_path), opener=flaky)
    assert os.listdir(tmp_path / "text_encoders") == []


def test_a_short_range_is_an_error_not_a_shorter_file(tmp_path, monkeypatch):
    f = _assembled()
    _install(monkeypatch, f)
    srv = _server(f)

    def short(url, span=None):
        r = srv(url, span)
        if span and span[1] - span[0] == 998:
            r = type(r)(r.read()[:500])
        return r
    with pytest.raises(ValueError, match="ended 499 bytes early"):
        bundles.download("t", str(tmp_path), opener=short)
    assert os.listdir(tmp_path / "text_encoders") == []


def test_a_file_that_serves_instead_means_nothing_is_built(tmp_path, monkeypatch):
    # Lightricks' own encoder (the token route) is there: the open one isn't built on top
    f = _assembled()
    _install(monkeypatch, f)
    (tmp_path / "text_encoders").mkdir()
    (tmp_path / "text_encoders" / "gated.safetensors").write_bytes(b"1234")
    srv, got = _server(f), []
    bundles.download("t", str(tmp_path), got.append, opener=srv)
    assert srv.asked == [] and sum(got) == f.size and bundles._here(f, str(tmp_path))
    (tmp_path / "text_encoders" / "gated.safetensors").write_bytes(b"12")   # a cut-off copy doesn't count
    assert not bundles._here(f, str(tmp_path))


def test_a_failed_whole_file_download_leaves_nothing_behind(tmp_path, monkeypatch):
    f = bundles.BundleFile("t", "o/r", "m.gguf", "unet", "m.gguf", 10, _sha(b"0123456789"))
    monkeypatch.setattr(bundles, "FILES", (f,))

    class Broken(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): self.close()
        def read(self, n=-1):
            raise OSError("connection reset")
    with pytest.raises(OSError):
        bundles.download("t", str(tmp_path), opener=lambda url: Broken())
    assert os.listdir(tmp_path / "unet") == []


def test_lightricks_encoder_is_adopted_only_when_size_and_sha256_match(tmp_path, monkeypatch):
    """`python -m image_serve.bundles adopt-lightricks-encoder <file>`: checks Lightricks' file against its pinned
    size and sha256, then links it into text_encoders/ai-serve-image/ (the place LTX_TEXT_ENCODER=lightricks reads);
    a file that differs is refused and nothing is placed (2026-12-09: another account's broken 22 GB file had that name)."""
    import hashlib
    from image_serve import video
    good = tmp_path / "good.safetensors"
    good.write_bytes(b"lightricks encoder bytes")
    monkeypatch.setattr(bundles, "LTX_LIGHTRICKS_SIZE", len(good.read_bytes()))
    monkeypatch.setattr(bundles, "LTX_LIGHTRICKS_SHA256", hashlib.sha256(good.read_bytes()).hexdigest())
    root = tmp_path / "models"
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"lightricks encoder byteZ")                               # same size, other bytes
    with pytest.raises(ValueError):
        bundles.adopt_lightricks_encoder(str(bad), str(root))
    dest = root / "text_encoders" / "ai-serve-image" / video.LTX_TE_LIGHTRICKS
    assert not dest.exists()
    bundles.adopt_lightricks_encoder(str(good), str(root))
    assert dest.read_bytes() == good.read_bytes() and good.exists()           # linked, the original stays
    assert dest.stat().st_ino == good.stat().st_ino
