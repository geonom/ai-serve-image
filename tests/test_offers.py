"""What each download is for, whether it fits this machine and which one per task the plugin suggests (owner's Mac
test 2026-12-08: installing from the video page fetched 9.3 GB of an image model). Pure rules: image_serve/offers.py."""
from image_serve import bundles, offers
from image_serve.offers import Machine

GB = 1024


def _by(machine, installed=()):
    return offers.decide(bundles.BUNDLES, machine, set(installed))


def _suggested(d):
    return {b for b, x in d.items() if x["suggested"]}


def test_every_bundle_says_what_it_is_for_and_what_it_needs():
    for b, info in bundles.BUNDLES.items():
        assert info["tasks"] and all(isinstance(t, str) for t in info["tasks"]), b
        assert info["need_mb"] > 0, b


def test_a_24_gb_nvidia_card_gets_one_pick_per_task_never_everything():
    d = _by(Machine("nvidia", 24 * GB))
    assert all(x["fits"] for b, x in d.items() if b != "moss-gguf")      # the Mac MOSS: not for NVIDIA
    assert _suggested(d) == {"z-image-turbo", "qwen-edit-2511", "birefnet", "sa3-sfx", "ace-step", "wan-2.2"}
    assert d["z-image-turbo"]["why"].startswith("fits in 24 GB on the GPU")
    assert d["moss-bf16"]["suggested"] is False and "add-on" in d["moss-bf16"]["why"]


def test_a_small_card_gets_the_smaller_choice_and_says_why_not_the_bigger():
    d = _by(Machine("nvidia", 10 * GB))
    assert d["wan-2.2"]["fits"] is False and d["wan-2.2"]["why"] == "needs ~12 GB, this GPU has 10"
    assert d["wan-2.2-q3"]["suggested"] is True
    assert d["qwen-edit-2511"]["fits"] is False and d["flux2-klein-4b"]["suggested"] is True
    assert d["z-image-turbo"]["suggested"] is True


def test_nothing_fits_nothing_suggested_for_that_task():
    d = _by(Machine("nvidia", 4 * GB))
    assert not any(d[b]["suggested"] for b in ("wan-2.2", "wan-2.2-q3", "z-image-turbo", "qwen-edit-2511"))
    assert d["birefnet"]["suggested"] is True                           # 1.5 GB


def test_what_is_already_here_covers_its_task():
    # the owner's machine has the Q3 video files: the 25 GB Q4 download isn't ticked on top
    d = _by(Machine("nvidia", 24 * GB), installed={"wan-2.2-q3", "ernie-turbo"})
    assert d["wan-2.2-q3"]["suggested"] and not d["wan-2.2"]["suggested"]
    assert d["ernie-turbo"]["suggested"] and not d["z-image-turbo"]["suggested"]


def test_a_mac_never_gets_what_does_not_run_on_apples_gpu():
    d = _by(Machine("apple", 16 * GB))                                  # a 24 GB Mac: Metal's two thirds
    assert d["qwen-edit-2511"]["fits"] is False and "Apple" in d["qwen-edit-2511"]["why"]
    assert d["flux2-klein-4b"]["suggested"] is True                     # the edit model there
    assert d["moss"]["fits"] is False and d["moss-gguf"]["fits"] is True
    assert d["wan-2.2"]["fits"] is True and "Mac" in d["wan-2.2"]["why"]   # not tried on one: said so
    assert d["z-image-turbo"]["why"].startswith("fits in the 16 GB this Mac gives its GPU")


def test_an_nvidia_machine_is_not_offered_the_mac_moss():
    d = _by(Machine("nvidia", 24 * GB))
    assert d["moss-gguf"]["fits"] is False and d["moss"]["fits"] is True


def test_without_a_gpu_no_video_and_only_what_is_quick_on_a_cpu():
    d = _by(Machine("cpu", 32 * GB))
    assert not d["wan-2.2-q3"]["suggested"] and "hours" in d["wan-2.2-q3"]["why"]
    assert _suggested(d) == {"birefnet", "sa3-sfx"}
    assert "CPU" in d["z-image-turbo"]["why"]


def test_unknown_memory_keeps_the_defaults():
    d = _by(Machine("nvidia", None))
    assert d["z-image-turbo"]["fits"] is None and d["wan-2.2"]["fits"] is None
    assert d["moss-gguf"]["fits"] is False                                # the platform is still known
    assert {"z-image-turbo", "wan-2.2"} <= _suggested(d)


def test_why_is_short():
    for m in (Machine("nvidia", 24 * GB), Machine("nvidia", 6 * GB), Machine("apple", 10 * GB), Machine("cpu", 8 * GB),
              Machine("nvidia", None)):
        for x in _by(m).values():
            assert 0 < len(x["why"]) <= 200


def test_metal_gets_two_thirds_up_to_36_gb_and_three_quarters_above_unless_the_mac_says():
    assert offers.metal_share_mb(24 * GB) == 16 * GB
    assert offers.metal_share_mb(64 * GB) == 48 * GB
    assert offers.metal_share_mb(24 * GB, wired_limit_mb=20 * GB) == 20 * GB


def test_what_was_never_tried_on_this_kind_of_machine_is_offered_but_not_ticked():
    # owner's rule (no untested claims): Wan on a Mac would tick a 26 GB download of something never run there
    d = _by(Machine("apple", 16 * GB))
    assert d["wan-2.2"]["fits"] is True and not d["wan-2.2"]["suggested"] and not d["wan-2.2-q3"]["suggested"]
    assert "not tried on a Mac" in d["wan-2.2"]["why"]
