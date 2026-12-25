# audio.cpp for Breeze TTS 2

A C++ engine that runs [Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2), a Chinese and English
text-to-speech model, fast enough on a laptop GPU to talk with: a new line's first sound is ready in about 55 ms, and
80 ms of speech take about 13 ms to make (RTX 4070 Laptop, 8 GB, a 4-bit model, with guidance). That is about two and a
half times as fast as the engine it began from.

It began as a fork of [audio.cpp](https://github.com/0xShug0/audio.cpp) v0.9.8 by ShugoAI and has gone its own way
since. Nearly all of the code is theirs, and so is the credit for it. **If you want any model other than Breeze, use the
original:** it supports more than a hundred, and it is where new ones arrive. They are still in the code here, but only
Breeze is tested, and only on Windows with an NVIDIA GPU.

## What is different here

**Sound**
- 48 kHz output, for a Breeze file that carries a 48 kHz decoder. audio.cpp v0.9.8 makes 24 kHz whatever the file holds.

**Speed**
- A small network guesses each frame's fine codes ahead, and the model checks several at once (`breeze_tts.guesser`).
  The codes keep the model's own chances, and speech takes over 40% less time to make.
- Fewer and larger GPU steps, no waiting between them, and nothing computed twice between frames or between lines.
- What a line's voice recording needs is computed once and kept, so the next line starts sooner.

**Several lines at once**
- Lines can be made side by side on one GPU (`audiocpp_lanes_*` in the C API), and one that somebody is waiting for can
  go in between.

**Memory**
- About 3.3 GiB of GPU memory while speaking with a 4-bit model, 0.6 less than before.

Measured on an RTX 4070 Laptop, the same 4-bit model, voices and lines for both engines, every line new to them:

| Median | audio.cpp v0.9.8 | this engine |
|---|---|---|
| 80 ms of speech with guidance | 36.2 ms | 13.3 ms |
| 80 ms of speech without | 33.0 ms | 12.6 ms |
| First sound of a new line with guidance | 164 ms | 55 ms |
| First sound of a new line without | 128 ms | 44 ms |
| GPU memory at most | 3.9 GiB | 3.3 GiB |

11 takes with guidance and 13 without, streamed, the laptop in its performance mode and the GPU warm, with audio.cpp's
batched guidance and rounding fusion on in both and the guesser in ours. audio.cpp v0.9.8 makes 24 kHz only, and with the
48 kHz file it does work that it then drops. With a 24 kHz file it took 34.9 and 31.6 ms for 80 ms of speech in an
earlier run.

## Get it

Download from [Releases](https://github.com/spinning-melon/audio.cpp/releases). On Windows with an NVIDIA GPU (RTX 20
series or newer) take these two and unzip them into one folder:

- `audio-<version>-bin-windows-x64-cuda13.3.zip`, the programs (or `-lib-`, the library with its C API)
- `audio-<version>-cudart-windows-x64-cuda13.3.zip`, NVIDIA's runtime

The Linux, macOS, Vulkan and CPU builds come out of the same build run, but nobody has tried them with Breeze. There are
none for Apple chips or for AMD's HIP.

## Say a line

Breeze copies the voice of a short recording, given together with its words:

```bash
audiocpp_cli \
  --task clon --family breeze_tts --backend cuda \
  --model breeze.gguf \
  --voice-ref voice.wav \
  --reference-text "The words spoken in voice.wav." \
  --text "The line you want to hear." \
  --request-option instruct="Warmly, with a small smile." \
  --request-option guidance_scale=2 \
  --session-option breeze_tts.batched_cfg=true \
  --session-option breeze_tts.round_bf16_fusion=true \
  --session-option breeze_tts.guesser=guesser.gguf \
  --out line.wav
```

- `instruct` says in plain words how to speak. `guidance_scale` is how strongly to follow that: 1 is the default and the
  quickest, higher follows further.
- The three session options are there for speed. `breeze_tts.guesser` is the network that guesses ahead. It belongs to
  the model it was trained for, and without it everything works, only slower.

All options are in [docs/models/breeze_tts.md](docs/models/breeze_tts.md), and the C API is in
[docs/c_api.md](docs/c_api.md).

**A model to try:** [Lingering voices](https://huggingface.co/spinningmelon/lingering-voices-zh-en), a fan-made fine-tune
at 48 kHz, for research and non-commercial use only. Please read its page first; it says whose voices are in it.

## Build it

Windows, with Visual Studio 2022 and CUDA 13, only what Breeze needs:

```powershell
scripts\build_windows.ps1 -Target audiocpp_cli -ModelSet custom -Models breeze_tts
```

Everything else about building is as in the original: [its README](https://github.com/0xShug0/audio.cpp#build-yourself).

## Licence

The code is under the [Apache License 2.0](LICENSE), copyright ShugoAI LLC, and changed here; the commits after v0.9.8
are the list of changes. The parts under `external/` keep their own licences, ggml's among them.

Models have licences of their own. Breeze TTS 2 is for research and non-commercial use only, and that covers the speech
it makes.
