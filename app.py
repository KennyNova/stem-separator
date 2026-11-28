"""
🎵 Easy Stem Separator
Drop in your music → get clean separated stems.
Built for AMD Radeon GPUs (7900 XTX) via ROCm.
"""

import gc
import os
import sys
import zipfile
import tempfile
import warnings
from pathlib import Path

# Ensure pip-installed demucs is used, not UVR's bundled copy
_uvr_dir = str(Path(__file__).resolve().parent / "uvr")
sys.path = [p for p in sys.path if os.path.normcase(p) != os.path.normcase(_uvr_dir)]

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch

warnings.filterwarnings("ignore")

# =====================================================================
#  GPU DETECTION
# =====================================================================

def detect_gpu():
    """Find the best available GPU. ROCm appears as CUDA on AMD cards."""
    # CUDA / ROCm  (ROCm reports through the CUDA API on Windows)
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "GPU (CUDA/ROCm)"
        vram = ""
        try:
            total = torch.cuda.get_device_properties(0).total_memory
            vram = f" — {total / 1024**3:.0f} GB VRAM"
        except Exception:
            pass
        return {
            "device": torch.device("cuda"),
            "name": f"{name}{vram}",
            "type": "cuda",
        }

    # DirectML  (fallback for AMD/Intel on Windows without ROCm)
    try:
        import torch_directml
        if torch_directml.is_available():
            try:
                name = torch_directml.device_name(0)
            except Exception:
                name = "AMD/Intel GPU (DirectML)"
            return {
                "device": torch_directml.device(),
                "name": name,
                "type": "directml",
            }
    except ImportError:
        pass

    # MPS  (Apple Silicon)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {
            "device": torch.device("mps"),
            "name": "Apple Silicon GPU",
            "type": "mps",
        }

    return {
        "device": torch.device("cpu"),
        "name": "CPU only — see install_amd.bat for GPU setup",
        "type": "cpu",
    }


GPU = detect_gpu()

# =====================================================================
#  PRESETS — human-readable names hiding all model complexity
# =====================================================================

PRESETS = {
    "🎤  Vocals + Instrumental  (most popular)": {
        "model": "htdemucs_ft",
        "description": (
            "Pulls the singing / rapping out cleanly and gives you "
            "the instrumental. Best overall quality — recommended first try."
        ),
        "show": {"vocals", "instrumental"},
    },
    "🥁  All 4 Stems  (Vocals · Drums · Bass · Other)": {
        "model": "htdemucs_ft",
        "description": (
            "Splits your track into **4 parts**: vocals, drums, bass, "
            "and everything else (synths, strings, effects …)."
        ),
        "show": {"vocals", "drums", "bass", "other", "instrumental"},
    },
    "🎸  All 6 Stems  (+ Guitar & Piano)": {
        "model": "htdemucs_6s",
        "description": (
            "The most detailed split: vocals, drums, bass, guitar, piano, "
            "and other sounds. Great for remixing."
        ),
        "show": {"vocals", "drums", "bass", "other", "guitar", "piano", "instrumental"},
    },
    "⚡  Quick Vocal Remove  (fastest)": {
        "model": "htdemucs",
        "description": (
            "Fastest option — good for quick previews. "
            "Uses a lighter model so quality is a step below the others."
        ),
        "show": {"vocals", "instrumental"},
    },
}

QUALITY_MAP = {
    "⚡ Fast  (~30 sec per song min)": {"shifts": 0, "overlap": 0.25, "segment": None},
    "⚖️ Balanced  (recommended)":      {"shifts": 1, "overlap": 0.25, "segment": None},
    "💎 Best Quality  (slower)":        {"shifts": 5, "overlap": 0.50, "segment": None},
}

PRESET_NAMES = list(PRESETS.keys())
QUALITY_NAMES = list(QUALITY_MAP.keys())

# =====================================================================
#  SEPARATION ENGINE
# =====================================================================

_model_cache: dict = {}


def _get_model(name: str):
    """Load a demucs model, caching across runs."""
    if name not in _model_cache:
        from demucs.pretrained import get_model
        _model_cache[name] = get_model(name)
    return _model_cache[name]


def run_separation(
    audio_path: str | None,
    preset_name: str,
    quality_name: str,
    progress=gr.Progress(track_tqdm=True),
):
    """Core separation — returns file paths for every possible stem + ZIP."""
    if audio_path is None:
        raise gr.Error("Upload an audio file first!")

    preset = PRESETS[preset_name]
    quality = QUALITY_MAP[quality_name]
    model_name = preset["model"]

    # --- load model ---
    progress(0.05, desc="🔄 Loading AI model (downloads ~150 MB first time)…")
    model = _get_model(model_name)

    # --- load audio ---
    progress(0.10, desc="🎵 Reading audio file…")
    try:
        audio_np, sr = librosa.load(audio_path, sr=None, mono=False)
    except Exception as e:
        raise gr.Error(f"Could not read audio file: {e}")

    # librosa returns (channels, samples) for stereo, (samples,) for mono
    if audio_np.ndim == 1:
        audio_np = np.stack([audio_np, audio_np])  # mono → stereo
    elif audio_np.shape[0] > 2:
        audio_np = audio_np[:2]

    wav = torch.from_numpy(audio_np).float()

    if sr != model.samplerate:
        progress(0.12, desc="🔄 Resampling…")
        resampled = librosa.resample(
            audio_np, orig_sr=sr, target_sr=model.samplerate
        )
        wav = torch.from_numpy(resampled).float()

    # normalize
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / ref.std()

    device = GPU["device"]
    progress(0.15, desc=f"🧠 Separating on {GPU['name']}…")

    # --- run model ---
    from demucs.apply import apply_model

    try:
        sources = apply_model(
            model,
            wav[None],
            shifts=quality["shifts"],
            overlap=quality["overlap"],
            device=device,
            progress=True,
            num_workers=0,
            segment=quality["segment"],
        )[0]
    except Exception as e:
        if GPU["type"] != "cpu":
            progress(0.15, desc="⚠️ GPU hit a snag — retrying on CPU…")
            sources = apply_model(
                model,
                wav[None],
                shifts=quality["shifts"],
                overlap=quality["overlap"],
                device=torch.device("cpu"),
                progress=True,
                num_workers=0,
                segment=quality["segment"],
            )[0]
        else:
            raise gr.Error(f"Separation failed: {e}")

    # denormalize
    sources = sources * ref.std() + ref.mean()

    # --- save stems ---
    progress(0.92, desc="💾 Saving stems…")
    stem_label = Path(audio_path).stem
    out_dir = Path(tempfile.mkdtemp(prefix="stems_"))
    source_names = list(model.sources)  # e.g. ['drums', 'bass', 'other', 'vocals']

    saved: dict[str, str] = {}
    for i, name in enumerate(source_names):
        p = out_dir / f"{stem_label} - {name.capitalize()}.wav"
        sf.write(str(p), sources[i].cpu().numpy().T, model.samplerate, subtype="PCM_24")
        saved[name] = str(p)

    # instrumental = everything minus vocals
    if "vocals" in source_names:
        vi = source_names.index("vocals")
        inst = sum(sources[j] for j in range(len(source_names)) if j != vi)
        p = out_dir / f"{stem_label} - Instrumental.wav"
        sf.write(str(p), inst.cpu().numpy().T, model.samplerate, subtype="PCM_24")
        saved["instrumental"] = str(p)

    # ZIP
    zip_path = out_dir / f"{stem_label} - All Stems.zip"
    with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
        for path in saved.values():
            zf.write(path, os.path.basename(path))

    # free GPU memory
    del sources, wav
    gc.collect()
    if GPU["type"] == "cuda":
        torch.cuda.empty_cache()

    progress(1.0, desc="✅ Done!")

    show = preset["show"]
    return (
        saved.get("vocals")        if "vocals"       in show else None,
        saved.get("instrumental")  if "instrumental"  in show else None,
        saved.get("drums")         if "drums"         in show else None,
        saved.get("bass")          if "bass"          in show else None,
        saved.get("other")         if "other"         in show else None,
        saved.get("guitar")        if "guitar"        in show else None,
        saved.get("piano")         if "piano"         in show else None,
        str(zip_path),
        f"✅ Done! {len(saved)} stems saved.",
    )


def update_visibility(preset_name: str):
    """Toggle which output boxes are visible when preset changes."""
    show = PRESETS[preset_name]["show"]
    desc = PRESETS[preset_name]["description"]
    return (
        gr.update(visible="vocals"       in show),
        gr.update(visible="instrumental" in show),
        gr.update(visible="drums"        in show),
        gr.update(visible="bass"         in show),
        gr.update(visible="other"        in show),
        gr.update(visible="guitar"       in show),
        gr.update(visible="piano"        in show),
        desc,
    )


# =====================================================================
#  GRADIO UI
# =====================================================================

GPU_ICON = "🟢" if GPU["type"] != "cpu" else "🟡"
GPU_STATUS = (
    f"### {GPU_ICON}  GPU: **{GPU['name']}**\n"
    + (
        "🚀 Your GPU is ready — separation will be fast!"
        if GPU["type"] != "cpu"
        else "💡 No GPU detected. Run **install_amd.bat** to enable your AMD GPU."
    )
)

CSS = """
.main-title  { text-align:center; }
.gpu-box     { background: linear-gradient(135deg,#1e1e2e 0%,#2d1b69 100%);
               color:#e0e0ff; padding:14px 20px; border-radius:14px;
               text-align:center; margin:8px 0 16px 0; }
.stem-output { min-height:60px; }
footer       { display:none !important; }
"""

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="purple"),
    title="🎵 Easy Stem Separator",
    css=CSS,
) as app:

    # ---- header ----
    gr.Markdown(
        "# 🎵 Easy Stem Separator\n"
        "*Drop in your music → get clean separated stems.  "
        "No technical knowledge needed.*",
        elem_classes=["main-title"],
    )
    gr.Markdown(GPU_STATUS, elem_classes=["gpu-box"])

    with gr.Row(equal_height=False):
        # ========== LEFT — controls ==========
        with gr.Column(scale=4, min_width=340):
            gr.Markdown("### 📁 Your Audio File")
            audio_in = gr.Audio(
                type="filepath",
                label="Drag & drop or click to upload  (MP3 · WAV · FLAC · OGG · M4A …)",
            )

            gr.Markdown("### 🎯 What Do You Want?")
            preset_radio = gr.Radio(
                PRESET_NAMES,
                value=PRESET_NAMES[0],
                label="Separation mode",
                info="Pick what stems you need",
            )
            preset_desc = gr.Markdown(PRESETS[PRESET_NAMES[0]]["description"])

            gr.Markdown("### ⚙️ Quality")
            quality_radio = gr.Radio(
                QUALITY_NAMES,
                value=QUALITY_NAMES[1],
                label="Processing quality",
                info="Higher = slower but better sounding",
            )

            sep_btn = gr.Button("🎵  Separate!", variant="primary", size="lg")
            status_box = gr.Textbox(
                label="Status",
                value="Ready — upload a file and hit Separate!",
                interactive=False,
            )

        # ========== RIGHT — results ==========
        with gr.Column(scale=5, min_width=340):
            gr.Markdown("### 🎧 Results  *(play or download each stem)*")

            default_show = PRESETS[PRESET_NAMES[0]]["show"]

            out_vocals = gr.Audio(
                label="🎤 Vocals  (singing / rapping)",
                type="filepath",
                visible="vocals" in default_show,
                elem_classes=["stem-output"],
            )
            out_inst = gr.Audio(
                label="🎵 Instrumental  (everything except vocals)",
                type="filepath",
                visible="instrumental" in default_show,
                elem_classes=["stem-output"],
            )
            out_drums = gr.Audio(
                label="🥁 Drums",
                type="filepath",
                visible="drums" in default_show,
                elem_classes=["stem-output"],
            )
            out_bass = gr.Audio(
                label="🎸 Bass",
                type="filepath",
                visible="bass" in default_show,
                elem_classes=["stem-output"],
            )
            out_other = gr.Audio(
                label="🎹 Other  (synths, strings, effects …)",
                type="filepath",
                visible="other" in default_show,
                elem_classes=["stem-output"],
            )
            out_guitar = gr.Audio(
                label="🎸 Guitar",
                type="filepath",
                visible="guitar" in default_show,
                elem_classes=["stem-output"],
            )
            out_piano = gr.Audio(
                label="🎹 Piano",
                type="filepath",
                visible="piano" in default_show,
                elem_classes=["stem-output"],
            )
            out_zip = gr.File(label="📦  Download All Stems (ZIP)")

    # ---- tips ----
    with gr.Accordion("💡 Tips & Info", open=False):
        gr.Markdown(
            "| Tip | Detail |\n"
            "| --- | --- |\n"
            "| **First run is slow** | The AI model (~150 MB) downloads once, "
            "then it's cached. |\n"
            "| **Quality vs Speed** | *Fast* is great for previews. "
            "*Best Quality* runs 5 passes and averages them. |\n"
            "| **Long songs** | Songs over 10 min use more GPU memory. "
            "Your 7900 XTX (24 GB) handles them fine. |\n"
            "| **6 stems** | Guitar & Piano separation is experimental — "
            "quality varies by genre. |\n"
            "| **Formats** | Input: anything ffmpeg reads.  "
            "Output: 24-bit WAV (lossless). |\n"
        )

    # ---- wiring ----
    all_outputs = [
        out_vocals, out_inst, out_drums, out_bass,
        out_other, out_guitar, out_piano,
    ]

    preset_radio.change(
        update_visibility,
        inputs=[preset_radio],
        outputs=[*all_outputs, preset_desc],
    )

    sep_btn.click(
        run_separation,
        inputs=[audio_in, preset_radio, quality_radio],
        outputs=[*all_outputs, out_zip, status_box],
    )


# =====================================================================
#  LAUNCH
# =====================================================================

if __name__ == "__main__":
    # Windows console can't render emoji — keep prints ASCII-safe
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print()
    print("=" * 56)
    print("  Easy Stem Separator")
    gpu_label = GPU["name"].encode("ascii", "replace").decode()
    print(f"  GPU : {gpu_label}  ({GPU['type']})")
    print("=" * 56)
    print()

    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        share=False,
        show_error=True,
    )
