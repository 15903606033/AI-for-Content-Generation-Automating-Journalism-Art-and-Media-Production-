"""Text-to-image generation (diffusers) and in-loop CLIP alignment with null-distribution calibration."""
from __future__ import annotations
import os, json, bisect
import numpy as np
from .common import FAKE, log, MODELS, P, jdump, jload

STYLE_SUFFIX = "editorial illustration, digital painting, no text"
NEG = "photograph, photorealistic, photo, text, letters, watermark, logo, signature, blurry, deformed"
GEN_CFG = {
    "sd-turbo": {"steps": 4, "guidance": 0.0, "size": 512, "neg": None},
    "sdxl-turbo": {"steps": 4, "guidance": 0.0, "size": 512, "neg": None},
    "sd1.5": {"steps": 25, "guidance": 7.5, "size": 512, "neg": NEG},
}


class ImageGenerator:
    def __init__(self, key: str = "sd-turbo", batch: int = 4):
        self.key, self.cfg, self.batch = key, GEN_CFG[key], batch
        self.n_images, self.seconds = 0, 0.0
        if FAKE:
            return
        import torch
        from diffusers import AutoPipelineForText2Image
        self.torch = torch
        kw = {"torch_dtype": torch.float16, "variant": "fp16"}
        if key == "sd1.5":
            kw.update(safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        try:
            self.pipe = AutoPipelineForText2Image.from_pretrained(MODELS[key], **kw)
        except Exception:
            kw.pop("variant")
            self.pipe = AutoPipelineForText2Image.from_pretrained(MODELS[key], **kw)
        if key == "sd1.5":
            from diffusers import DPMSolverMultistepScheduler
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.tok = self.pipe.tokenizer
        log("loaded image generator", MODELS[key])

    def clip_truncate(self, prompt: str, max_tokens: int = 75) -> str:
        if FAKE:
            return " ".join(prompt.split()[:60])
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) <= max_tokens:
            return prompt
        return self.tok.decode(ids[:max_tokens])

    def generate(self, prompts: list[str], seeds: list[int]):
        """Returns PIL images; prompts are CLIP-truncated so the recorded prompt equals the conditioning text."""
        import time
        prompts = [self.clip_truncate(p) for p in prompts]
        if FAKE:
            from PIL import Image
            imgs = []
            for p, s in zip(prompts, seeds):
                rng = np.random.default_rng(s + len(p))
                imgs.append(Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")))
            self.n_images += len(imgs)
            return imgs, prompts
        torch = self.torch
        out = []
        t0 = time.time()
        for i in range(0, len(prompts), self.batch):
            ps, ss = prompts[i:i + self.batch], seeds[i:i + self.batch]
            gens = [torch.Generator("cuda").manual_seed(int(s)) for s in ss]
            kw = {"num_inference_steps": self.cfg["steps"], "guidance_scale": self.cfg["guidance"],
                  "height": self.cfg["size"], "width": self.cfg["size"], "generator": gens}
            if self.cfg["neg"]:
                kw["negative_prompt"] = [self.cfg["neg"]] * len(ps)
            with torch.inference_mode():
                out += self.pipe(prompt=ps, **kw).images
        torch.cuda.synchronize()
        self.seconds += time.time() - t0
        self.n_images += len(out)
        return out, prompts


QUALITY_PROMPTS = ["a high-quality, detailed, well-composed illustration", "a low-quality, blurry, distorted, deformed image"]
STYLE_PROMPTS = ["an illustration", "a digital painting", "a drawing", "a photograph", "a realistic photo"]


class CLIPAligner:
    """In-loop image-text scorer.  Raw cosine similarities are mapped to calibrated scores
        s~ = F0(s) = (1/|N|) sum_{n in N} 1[s_n <= s]
    where N is the empirical null distribution of similarities between *mismatched* image-text pairs from
    the development split.  s~ is the probability that the observed pair is more similar than a random
    mismatched pair, which puts heterogeneous encoders/modalities on a common, interpretable [0,1] scale."""

    def __init__(self, key: str = "clip_loop"):
        self.key = key
        self.null = {}
        if FAKE:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(MODELS[key], torch_dtype=torch.float16).to("cuda").eval()
        self.proc = CLIPProcessor.from_pretrained(MODELS[key])
        log("loaded CLIP", MODELS[key])

    def img_emb(self, imgs) -> np.ndarray:
        if FAKE:
            out = []
            for im in imgs:
                a = np.asarray(im.resize((4, 4))).astype("float32").reshape(-1)[:16]
                out.append(a / (np.linalg.norm(a) + 1e-6))
            return np.stack(out)
        torch = self.torch
        out = []
        for i in range(0, len(imgs), 32):
            x = self.proc(images=imgs[i:i + 32], return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            with torch.inference_mode():
                e = self.model.get_image_features(pixel_values=x).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out, 0)

    def txt_emb(self, txts: list[str]) -> np.ndarray:
        if FAKE:
            out = []
            for t in txts:
                rng = np.random.default_rng(abs(hash(t)) % (2 ** 31))
                v = rng.random(16).astype("float32"); out.append(v / np.linalg.norm(v))
            return np.stack(out)
        torch = self.torch
        out = []
        for i in range(0, len(txts), 64):
            x = self.proc(text=txts[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
            with torch.inference_mode():
                e = self.model.get_text_features(**x).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out, 0)

    def zero_shot(self, img_e: np.ndarray, prompts: list[str]) -> np.ndarray:
        te = self.txt_emb(prompts)
        logits = 100.0 * img_e @ te.T
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits); p /= p.sum(1, keepdims=True)
        return p

    def quality(self, img_e):
        return self.zero_shot(img_e, QUALITY_PROMPTS)[:, 0]

    def illustration_prob(self, img_e):
        p = self.zero_shot(img_e, STYLE_PROMPTS)
        return p[:, :3].sum(1)

    # ---- calibration
    def fit_null(self, name: str, sims: np.ndarray):
        self.null[name] = np.sort(np.asarray(sims, dtype="float64")).tolist()

    def cal(self, name: str, s):
        arr = self.null.get(name)
        if not arr:
            return np.asarray(s)
        s = np.atleast_1d(np.asarray(s, dtype="float64"))
        return np.array([bisect.bisect_right(arr, v) / len(arr) for v in s])

    def save_null(self, path):
        jdump({k: v for k, v in self.null.items()}, path, indent=None)

    def load_null(self, path):
        if os.path.exists(path):
            self.null = jload(path)
            log("loaded null calibration", path, {k: len(v) for k, v in self.null.items()})
            return True
        return False
