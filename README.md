# ai-serve-image -- ComfyUI as an ai-serve plugin (image-serve)

Pictures, videos with sound, songs and sound effects from open models, run by
[ComfyUI](https://github.com/Comfy-Org/ComfyUI) on your own machine, for [ai-serve](https://github.com/geonom/ai-serve):
pictures from a description, editing by instruction, lettering in pictures, short clips from a paragraph or a picture,
songs. ComfyUI starts only when something is asked for and gives its memory back when idle; apps use ai-serve's
standard API (`/v1/images/generations`, `/v1/images/edits`, video and audio jobs). Times and the models' mistakes are
in the examples below.

| You want … | Model |
|---|---|
| a picture from a description | Z-Image Turbo (the default), ERNIE-Image Turbo |
| to change a picture by instruction, or transfer a style | Qwen-Image-Edit 2511, FLUX.2 [klein] |
| text in a picture, things where you draw boxes | MOSS-Image ([how](docs/moss.md)) |
| a video with sound from text or a picture | LTX-2.5 ([video](docs/video.md)) |
| a video from a picture | Wan 2.2 |
| sound effects, music | Stable Audio 3, ACE-Step 1.5 |
| a cut-out (background removed) | BiRefNet |

Each of these is a click in the Playground or the dashboard (*Compute & models → Downloads*); the list says which fit
your machine and suggests one per job. Sizes, licences and how each file is checked: [docs/models.md](docs/models.md).

## Examples

Made on 2026-12-06 through ai-serve's gateway on a Linux machine with an RTX 3090. Kernweiß, a vegan cheesecake bakery, is made up (it is the company in the tasks of ai-serve's benchmark). Times are from request to answer, loading the model included where it wasn't loaded yet.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/examples/zimage.webp" alt="A blueberry cheesecake with one slice cut out"><br>
<sub><b>Z-Image Turbo</b> -- <i>Product photo: a vegan blueberry cheesecake with one slice cut out, on a white marble counter in a small bright bakery, soft morning light</i> (seed 7, 44.9 s with loading)</sub>
</td>
<td width="50%" valign="top"><img src="docs/examples/moss.webp" alt="A delivery van with the lettering KERNWEISS – Vegane Käsekuchen"><br>
<sub><b>MOSS-Image turbo-4</b> -- <i>A delivery van parked in front of a small bakery, on its side in large letters: "KERNWEISS – Vegane Käsekuchen"</i> (seed 11, 16.8 s). The asked-for lettering is right, with its ä; the signs in the background MOSS made up itself. With a calmer background and the same seed, "Käsekuchen" once became "Käsescan".</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/d8ba0454-d193-4ed5-9db7-c4181fb1372e

<sub><b>LTX-2.5 (int8, Lightricks' text encoder), video with sound</b> -- <i>A cheerful young baker with flour on her apron opens the oven of a small, warm bakery in the early morning, lifts out a golden lemon and poppy seed cheesecake, turns to the camera with a proud smile and says in German: "Frisch aus dem Ofen: Zitrone-Mohn!" The camera slowly pushes in. Soft morning light through the window, steam rising from the cake. Sound: the oven door clunks, a tray slides, quiet bakery ambience, a radio playing far away.</i> (8 s, 1280×704; seed 41, 112 s. Whisper heard "Frisch aus dem Ofen, Zitronenmohn". The whole lemon beside the cake is the model's own idea.) The file, made smaller: <a href="docs/examples/video-baker.mp4">video-baker.mp4</a></sub>
</td>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/4ae6a2a0-ef7b-434a-9539-dfddaba264b7

<sub><b>LTX-2.5 (int8), video with sound</b> -- <i>Slow camera move along a cooling rack of freshly baked cheesecakes in a bakery at dawn, steam rising; the quiet hum of fridges and a radio far away</i> (4 s, 960×544, made smaller here; seed 41, 59.5 s). The file: <a href="docs/examples/video.mp4">video.mp4</a></sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/b1a71566-3754-4dc8-8884-ef2301c47c5f

<sub><b>Stable Audio 3 SFX</b> -- <i>a heavy industrial bakery oven door opens with a clunk, a tray slides out, the door shuts</i> (4 s, seed 3, 19.3 s). As audio: <a href="docs/examples/sfx.mp3">sfx.mp3</a></sub>
</td>
<td width="50%" valign="top">

https://github.com/user-attachments/assets/9daff1e4-a585-49ad-9eb8-20f8b91ffad0

<sub><b>ACE-Step 1.5 Turbo, a song</b> -- "Cheesecake for Christmas", 2:30 made in 47.1 s (seed 24); an excerpt (0:28–1:00). Style: <i>warm 1980s soft rock Christmas song, steady mid-tempo driving rhythm, electric piano, warm bass, gentle electric guitar, sleigh bells, raspy male baritone vocals, nostalgic, cosy, on the road home at night</i>. As audio: <a href="docs/examples/song-excerpt.mp3">song-excerpt.mp3</a></sub>
</td>
</tr>
</table>

<details>
<summary>The first lines of the song's lyrics</summary>

```
[verse]
Oven door is closing, it is half past four
Twelve cheesecakes in the van and a dozen more
Lemon, poppy, blueberry, wrapped up nice and tight
Headlights on the snowy road, I'm driving through the night

[chorus]
Cheesecake for Christmas, rolling through the snow
Blinking stars above me, glittering below
Every little bakery waiting for my light
Cheesecake for Christmas, everything's alright
```

</details>

## Install

From the dashboard (*Apps & Services → Plugins → Images, video, music (ComfyUI) → Install*: you see what its setup
will do first), from the Playground page that needs it, or at the terminal:

```bash
./ai-serve plugin add https://github.com/geonom/ai-serve-image
```

Nothing more has to be done by hand: the Playground or the dashboard offer ComfyUI and the models when you first
need them. Setting it up by hand, using a ComfyUI you already have, updating an older setup:
[docs/install.md](docs/install.md).

## Status

Everything above runs on the developer's Linux machine with an NVIDIA card; a fresh setup was tested with the picture
models, editing and MOSS-Image. On an Apple Silicon Mac with 24 GB: Z-Image, FLUX.2 [klein], cut-outs, MOSS-Image,
sound effects and LTX-2.5 video (4 s at 512×512 in about 4 minutes); Qwen-Image-Edit does not run there, music, ERNIE
and Wan were not tried. AMD: not tried. Every measurement: [docs/status.md](docs/status.md).

## Good to know

- **Big downloads.** The set ai-serve's installer offers is ~35 GB (~18.5 GB on a Mac), a video model about 20 to
  30 GB.
- **Licences differ.** The picture models and Wan are Apache-2.0, ACE-Step MIT, Stable Audio 3 under the Stability AI
  Community License; LTX-2.5 is under the LTX-2 Community License
  (free, also commercially, below USD 10 million annual revenue); Wan 2.2 5B Turbo's distillation is non-commercial
  ([models](docs/models.md)).
- **Models invent.** The examples above say where a model added things of its own.

## Documentation

| | |
|---|---|
| [Installing](docs/install.md) | the plugin's setup, an existing ComfyUI, updating for MOSS-Image |
| [Models](docs/models.md) | every download, its size, licence and checks |
| [MOSS-Image](docs/moss.md) | `layout` boxes, or letting a chat model lay out a poster or a sign |
| [Video](docs/video.md) | LTX-2.5 and Wan 2.2, the open text encoder, Macs |
| [LTX-2.5 step by step](docs/ltx.md) | which files for which machine, with or without a token |
| [Status](docs/status.md) | what has been measured on Linux and a Mac |

## License

image-serve: AGPL-3.0, like ai-serve. ComfyUI (GPL-3.0) and ComfyUI-GGUF (Apache-2.0) are downloaded by `setup.sh`,
not shipped here.
