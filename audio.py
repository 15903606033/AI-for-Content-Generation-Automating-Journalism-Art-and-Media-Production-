"""Narration synthesis (MMS-TTS/VITS) and automated multimedia composition (stills + narration -> MP4)."""
from __future__ import annotations
import os, subprocess, textwrap
import numpy as np
from .common import FAKE, log, MODELS, split_sentences


class TTS:
    def __init__(self, key: str = "tts"):
        self.sr = 16000
        self.seconds = 0.0
        if FAKE:
            return
        import torch
        from transformers import VitsModel, AutoTokenizer
        self.torch = torch
        self.model = VitsModel.from_pretrained(MODELS[key]).to("cuda").eval()
        self.tok = AutoTokenizer.from_pretrained(MODELS[key])
        self.sr = self.model.config.sampling_rate
        log("loaded TTS", MODELS[key])

    def synth(self, text: str, seed: int = 0) -> np.ndarray:
        import time
        sents = [s for s in split_sentences(text) if s.strip()] or [text]
        if FAKE:
            return np.zeros(int(self.sr * 0.3 * max(1, len(text.split()))), dtype="float32")
        torch = self.torch
        t0 = time.time()
        chunks = []
        for s in sents:
            ids = self.tok(s, return_tensors="pt").to("cuda")
            if ids["input_ids"].shape[1] < 2:
                continue
            torch.manual_seed(seed)
            with torch.inference_mode():
                w = self.model(**ids).waveform[0].float().cpu().numpy()
            chunks += [w, np.zeros(int(0.25 * self.sr), dtype="float32")]
        self.seconds += time.time() - t0
        return np.concatenate(chunks) if chunks else np.zeros(self.sr, dtype="float32")


def save_wav(path: str, wav: np.ndarray, sr: int):
    """16-bit PCM WAV writer (standard library only)."""
    import wave
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    x = np.clip(np.asarray(wav, dtype="float32"), -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(sr))
        w.writeframes((x * 32767).astype("<i2").tobytes())


def _font(size):
    from PIL import ImageFont
    for f in ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            continue
    return ImageFont.load_default()


def compose_frame(img, headline: str, subtitle: str, scene_idx: int, n_scenes: int):
    """1280x720 frame: illustration (left), headline + narration subtitle (right), disclosure label."""
    from PIL import Image, ImageDraw
    W, H = 1280, 720
    fr = Image.new("RGB", (W, H), (18, 22, 30))
    im = img.convert("RGB").resize((640, 640))
    fr.paste(im, (40, 40))
    d = ImageDraw.Draw(fr)
    f1, f2, f3 = _font(30), _font(24), _font(18)
    y = 60
    for line in textwrap.wrap(headline, 34)[:4]:
        d.text((720, y), line, fill=(255, 255, 255), font=f1); y += 40
    y += 20
    d.text((720, y), f"Scene {scene_idx + 1}/{n_scenes}", fill=(150, 170, 200), font=f3); y += 36
    for line in textwrap.wrap(subtitle, 42)[:12]:
        d.text((720, y), line, fill=(225, 225, 225), font=f2); y += 32
    d.rectangle([40, 640, 680, 680], fill=(0, 0, 0))
    d.text((52, 648), "AI-generated illustration - not a photograph", fill=(255, 210, 0), font=f3)
    return fr


def assemble_video(scene_imgs, scene_wavs, sr, headline, subtitles, out_dir, name="video"):
    """Automated multimedia composition: still frames + synthetic narration (not generative video synthesis)."""
    os.makedirs(out_dir, exist_ok=True)
    durs, lines = [], []
    for k, (img, wav, sub) in enumerate(zip(scene_imgs, scene_wavs, subtitles)):
        fn = f"{name}_frame{k}.png"
        compose_frame(img, headline, sub, k, len(scene_imgs)).save(os.path.join(out_dir, fn))
        d = max(1.0, len(wav) / sr)
        durs.append(d)
        lines += [f"file '{fn}'", f"duration {d:.3f}"]
    lines.append(f"file '{name}_frame{len(scene_imgs) - 1}.png'")
    with open(os.path.join(out_dir, f"{name}_list.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    audio = np.concatenate(scene_wavs) if scene_wavs else np.zeros(sr, dtype="float32")
    save_wav(os.path.join(out_dir, f"{name}_audio.wav"), audio, sr)
    if FAKE:
        return {"ok": True, "duration_s": float(sum(durs))}
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{name}_list.txt",
               "-i", f"{name}_audio.wav", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "25",
               "-c:a", "aac", "-b:a", "96k", "-shortest", f"{name}.mp4"]
        r = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, timeout=300)
        return {"ok": r.returncode == 0, "err": r.stderr[-400:], "duration_s": float(sum(durs))}
    except Exception as e:
        return {"ok": False, "err": repr(e), "duration_s": float(sum(durs))}
