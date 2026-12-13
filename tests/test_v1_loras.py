"""LoRAs through /v1/images (2026-12-11, owner: the assistant still used /api/comfyui for pictures because /v1/images
knew no LoRAs). GET /v1/images/loras lists them with the models each fits; generations and edits take
`loras: [{name, strength}]` for models whose catalog row says `loras: true`. Refused before anything is queued: a
model without a LoRA node, a name that isn't in the listing, a LoRA made for another base model, more than four."""
import json
import struct
import zlib

import pytest
from fastapi.testclient import TestClient

from image_serve import app as app_mod
from image_serve import catalog, comfy

LORAS = [
    {"name": "z-image-turbo/pen.safetensors", "base_model": "z-image-turbo", "trigger_words": "pen drawing"},
    {"name": "z-image-turbo/ink.safetensors", "base_model": "z-image-turbo"},
    {"name": "Qwen Image/light.safetensors", "base_model": "qwen-image"},
    {"name": "loose.safetensors"},                                       # no sidecar: base unknown
    {"name": "ltx-2.5/cam.safetensors", "base_model": "ltx-2.5"},        # a video LoRA
]


def _png(w=8, h=8):
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))


# --- pure rules ---------------------------------------------------------------------------------------------------

def test_rows_say_which_models_take_loras():
    rows = {r["id"]: r for r in catalog.listing(task="all")}
    assert rows["z-image-turbo"]["loras"] is True and rows["ernie-turbo"]["loras"] is True
    assert rows["qwen-edit-2511"]["loras"] is True
    assert rows["flux2-klein-4b"]["loras"] is False and rows["ideogram-4"]["loras"] is False
    assert rows["birefnet"]["loras"] is False


def test_fits_by_base_model():
    z = catalog.resolve("z-image-turbo")
    assert catalog.lora_models(LORAS[0]) == ["z-image-turbo"]
    assert catalog.lora_models(LORAS[2]) == ["qwen-edit-2511", "qwen-edit-2511-q3"]
    assert catalog.lora_models(LORAS[3]) == [] and catalog.lora_models(LORAS[4]) == []
    assert catalog.check_loras(z, [{"name": "z-image-turbo/pen.safetensors", "strength": 0.8}], LORAS) == \
        [{"name": "z-image-turbo/pen.safetensors", "strength": 0.8}]
    # strength defaults to 1; a LoRA without a known base is the caller's risk, as on /api/comfyui
    assert catalog.check_loras(z, [{"name": "loose.safetensors"}], LORAS) == [{"name": "loose.safetensors", "strength": 1.0}]


@pytest.mark.parametrize("model,loras,words", [
    ("flux2-klein-4b", [{"name": "loose.safetensors"}], "takes no LoRAs"),
    ("z-image-turbo", [{"name": "missing.safetensors"}], "unknown LoRA"),
    ("z-image-turbo", [{"name": "../../etc/passwd"}], "unknown LoRA"),
    ("z-image-turbo", [{"name": "Qwen Image/light.safetensors"}], "made for qwen-image"),
    ("z-image-turbo", [{"name": "loose.safetensors", "strength": 3}], "strength"),
    ("z-image-turbo", [{"name": "loose.safetensors"}] * 5, "at most 4"),
    ("z-image-turbo", [{"strength": 1}], "name"),
    ("z-image-turbo", ["loose.safetensors"], "name"),
])
def test_refusals(model, loras, words):
    with pytest.raises(catalog.CatalogError, match=words):
        catalog.check_loras(catalog.resolve(model), loras, LORAS)


# --- endpoints ----------------------------------------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(comfy, "lora_entries", lambda: [dict(e) for e in LORAS])
    queued = []

    async def gen(req):
        queued.append(("generate", req))
        return "b64"

    async def edit(req):
        queued.append(("edit", req))
        return "b64"

    async def style(req):
        queued.append(("style", req))
        return "b64"
    monkeypatch.setattr(comfy, "comfyui_generate", gen)
    monkeypatch.setattr(comfy, "comfyui_edit", edit)
    monkeypatch.setattr(comfy, "comfyui_style_transfer", style)

    async def run(fn, req, rid):
        return await fn(req)
    monkeypatch.setattr(app_mod, "_run", run)
    c = TestClient(app_mod.app)
    c.queued = queued
    return c


def test_catalog_endpoint_passes_the_flag_on(client):
    """Found live: catalog.listing had the field, the endpoint picks fields by name and dropped it."""
    rows = {r["id"]: r for r in client.get("/v1/images/models").json()["data"]}
    assert rows["z-image-turbo"]["loras"] is True and rows["flux2-klein-4b"]["loras"] is False


def test_listing(client):
    rows = client.get("/v1/images/loras").json()["data"]
    pen = next(r for r in rows if r["name"] == "z-image-turbo/pen.safetensors")
    assert pen == {"name": "z-image-turbo/pen.safetensors", "base_model": "z-image-turbo",
                   "trigger_words": "pen drawing", "models": ["z-image-turbo"]}
    assert [r["name"] for r in client.get("/v1/images/loras?model=z-image-turbo").json()["data"]] == \
        ["z-image-turbo/pen.safetensors", "z-image-turbo/ink.safetensors"]
    assert client.get("/v1/images/loras?model=nope").status_code == 400


def test_generation_with_loras(client):
    r = client.post("/v1/images/generations", json={"prompt": "a cat", "model": "z-image-turbo",
                                                    "loras": [{"name": "z-image-turbo/pen.safetensors", "strength": 0.7},
                                                              {"name": "z-image-turbo/ink.safetensors"}]})
    assert r.status_code == 200, r.text
    req = client.queued[-1][1]
    assert [(lo.name, lo.strength) for lo in req.loras] == [("z-image-turbo/pen.safetensors", 0.7),
                                                             ("z-image-turbo/ink.safetensors", 1.0)]
    # without a model the default (Z-Image Turbo) takes them
    assert client.post("/v1/images/generations", json={"prompt": "a cat", "loras": [
        {"name": "z-image-turbo/pen.safetensors"}]}).status_code == 200
    # without loras nothing changes
    client.post("/v1/images/generations", json={"prompt": "a cat"})
    assert client.queued[-1][1].loras is None


def test_generation_refusals_queue_nothing(client):
    bad = [{"prompt": "x", "model": "ideogram-4", "loras": [{"name": "loose.safetensors"}]},
           {"prompt": "x", "loras": [{"name": "nope.safetensors"}]},
           {"prompt": "x", "model": "moss", "loras": [{"name": "loose.safetensors"}]},
           {"prompt": "x", "loras": "z-image-turbo/pen.safetensors"}]
    for body in bad:
        assert client.post("/v1/images/generations", json=body).status_code in (400, 422), body
    assert client.queued == []


def test_edit_and_style_with_loras(client):
    files = {"image": ("a.png", _png(), "image/png")}
    lo = json.dumps([{"name": "Qwen Image/light.safetensors", "strength": 0.5}])
    r = client.post("/v1/images/edits", data={"prompt": "brighter", "loras": lo}, files=files)
    assert r.status_code == 200, r.text
    kind, req = client.queued[-1]
    assert kind == "edit" and [(x.name, x.strength) for x in req.loras] == [("Qwen Image/light.safetensors", 0.5)]
    r = client.post("/v1/images/edits", data={"task": "style", "prompt": "p", "loras": lo},
                    files={"image": ("a.png", _png(), "image/png"), "reference": ("b.png", _png(), "image/png")})
    assert r.status_code == 200 and client.queued[-1][0] == "style" and client.queued[-1][1].loras


def test_edit_refusals_queue_nothing(client):
    files = lambda: {"image": ("a.png", _png(), "image/png")}
    ok = json.dumps([{"name": "Qwen Image/light.safetensors"}])
    for data in ({"prompt": "p", "loras": "not json"},
                 {"prompt": "p", "loras": json.dumps({"name": "x"})},
                 {"prompt": "p", "model": "flux2-klein-4b", "loras": ok},
                 {"prompt": "p", "loras": json.dumps([{"name": "z-image-turbo/pen.safetensors"}])},
                 {"task": "remove_background", "loras": ok},
                 {"task": "upscale", "loras": ok}):
        assert client.post("/v1/images/edits", data=data, files=files()).status_code == 400, data
    assert client.queued == []
