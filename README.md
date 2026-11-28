# Easy Stem Separator

Drop in a song, pick what you want, and get clean stems back: vocals and instrumental, 4 stems (vocals, drums, bass, other) or 6 stems (adds guitar and piano). It's a small Gradio app around Meta's [Demucs](https://github.com/facebookresearch/demucs) models, set up so it runs on an AMD Radeon card on Windows through ROCm.

It started next to a copy of [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui). This version skips UVR's GUI and calls Demucs directly, with plain-language presets and AMD ROCm support.

## What it does

- Four presets with normal names, each mapped to a Demucs model (`htdemucs_ft`, `htdemucs_6s`, `htdemucs`)
- Three quality settings that trade speed for cleaner stems (shifts and overlap)
- Builds an instrumental track by summing every stem except vocals
- Writes 24-bit WAVs and a zip of the whole set
- Picks the GPU automatically: CUDA/ROCm, then DirectML, then Apple Silicon, then CPU

## Setup (Windows, AMD GPU)

```bat
install_amd.bat
run.bat
```

`install_amd.bat` makes a venv, installs AMD's ROCm 7.2.1 PyTorch wheels for Windows (needs Adrenalin 26.2.2 or newer), then installs Demucs and Gradio. If the ROCm wheels fail it falls back to CPU PyTorch. `run.bat` sets the ROCm environment variables and opens the app at http://127.0.0.1:7860.

## Other machines

```bash
python -m venv venv
venv/bin/pip install torch torchaudio demucs "gradio>=4.0" soundfile librosa numpy
venv/bin/python app.py
```

The first separation downloads the model (about 150 MB).

## Credits

Separation models: [Demucs](https://github.com/facebookresearch/demucs) by Meta AI Research (MIT). Inspired by [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui).
