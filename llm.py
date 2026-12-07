"""Batched chat-LLM wrapper (Hugging Face Transformers) with token and latency accounting."""
from __future__ import annotations
import time, re, json, random
from .common import FAKE, log, MODELS


_MASK_PATCHED = False


def install_plain_causal_mask():
    """Replace transformers' vmap-based SDPA mask builder by an equivalent broadcast implementation.

    With Python 3.13 on Windows, the torch.vmap + TransformGetItemToIndex path used by transformers>=4.53 to build
    the 4D causal-plus-padding mask intermittently raised CPython SystemErrors or crashed the process. For the plain
    causal mask (all models used here) the mask is (kv_idx <= q_idx) AND padding[b, kv_idx], which broadcasting
    computes exactly; other mask functions fall back to the original implementation. A self-check compares both."""
    global _MASK_PATCHED
    if _MASK_PATCHED or FAKE:
        return
    import torch
    import transformers.masking_utils as mu
    orig = mu.sdpa_mask

    def plain_sdpa_mask(batch_size, cache_position, kv_length, kv_offset=0, mask_function=mu.causal_mask_function,
                        attention_mask=None, local_size=None, allow_is_causal_skip=True, **kwargs):
        if mask_function is not mu.causal_mask_function:
            return orig(batch_size=batch_size, cache_position=cache_position, kv_length=kv_length, kv_offset=kv_offset,
                        mask_function=mask_function, attention_mask=attention_mask, local_size=local_size,
                        allow_is_causal_skip=allow_is_causal_skip, **kwargs)
        q_length = cache_position.shape[0]
        padding_mask = mu.prepare_padding_mask(attention_mask, kv_length, kv_offset, _slice=False)
        if allow_is_causal_skip and mu._ignore_causal_mask_sdpa(padding_mask, q_length, kv_length, kv_offset, local_size):
            return None
        kv_arange = torch.arange(kv_length, device=cache_position.device) + kv_offset
        mask = (kv_arange[None, :] <= cache_position[:, None])[None, None, :, :].expand(batch_size, 1, q_length, kv_length)
        if padding_mask is not None:
            pm = padding_mask[:, kv_arange].to(device=cache_position.device, dtype=torch.bool)
            mask = mask & pm[:, None, None, :]
        return mask

    # self-check against the original implementation on small CPU cases (left padding, prefill and decode steps)
    try:
        g = torch.Generator().manual_seed(0)
        for (b, q, kv, off) in [(3, 7, 7, 0), (4, 1, 12, 0), (2, 5, 5, 0), (3, 1, 9, 0)]:
            am = torch.ones(b, kv + off, dtype=torch.bool)
            for r in range(b):
                am[r, : int(torch.randint(0, 3, (1,), generator=g))] = False
            cp = torch.arange(kv - q, kv) + off
            for skip in (True, False):
                a = orig(batch_size=b, cache_position=cp, kv_length=kv, kv_offset=off, attention_mask=am, allow_is_causal_skip=skip)
                p = plain_sdpa_mask(batch_size=b, cache_position=cp, kv_length=kv, kv_offset=off, attention_mask=am, allow_is_causal_skip=skip)
                if (a is None) != (p is None) or (a is not None and not torch.equal(a.bool(), p.bool())):
                    raise RuntimeError(f"plain causal mask differs from transformers mask for case {(b, q, kv, off, skip)}")
        log("mask self-check passed (plain causal mask == transformers sdpa mask)")
    except RuntimeError:
        raise
    except Exception as e:  # the original path itself may fail on this platform; the plain mask is used regardless
        log("mask self-check skipped:", type(e).__name__, str(e)[:120])
    mu.sdpa_mask = plain_sdpa_mask
    mu.AttentionMaskInterface._global_mapping["sdpa"] = plain_sdpa_mask
    _MASK_PATCHED = True


class ChatLLM:
    def __init__(self, key: str = "qwen2.5-3b", max_batch: int = 8, dtype: str = "float16", load_4bit: bool = False):
        self.key, self.model_id, self.max_batch = key, MODELS.get(key, key), max_batch
        self.stats = {"calls": 0, "prompt_tokens": 0, "gen_tokens": 0, "seconds": 0.0}
        if FAKE:
            self.tok = self.model = None
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        install_plain_causal_mask()
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"torch_dtype": getattr(torch, dtype), "device_map": "cuda"}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                           bnb_4bit_quant_type="nf4")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kw).eval()
        log("loaded LLM", self.model_id)

    def _fmt(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text: str) -> int:
        if FAKE:
            return len(text.split())
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def generate(self, conversations: list[list[dict]], max_new_tokens: int = 512, temperature: float = 0.0,
                 seed: int = 0, desc: str = "") -> tuple[list[str], list[dict]]:
        """Generate one reply per conversation. Returns (texts, per-item stats)."""
        n = len(conversations)
        outs, stats = [None] * n, [None] * n
        if n == 0:
            return [], []
        if FAKE:
            from .fake import fake_llm_reply
            for i, c in enumerate(conversations):
                outs[i] = fake_llm_reply(c)
                stats[i] = {"prompt_tokens": 100, "gen_tokens": 50, "seconds": 0.01}
            return outs, stats
        torch = self.torch
        texts = [self._fmt(c) for c in conversations]
        lens = [len(self.tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        order = sorted(range(n), key=lambda i: -lens[i])
        bs = self.max_batch
        i = 0
        t_all = time.time()
        while i < n:
            idx = order[i:i + bs]
            batch = [texts[j] for j in idx]
            try:
                enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                g = {"max_new_tokens": max_new_tokens, "pad_token_id": self.tok.pad_token_id}
                if temperature > 0:
                    torch.manual_seed(seed)
                    g.update(do_sample=True, temperature=temperature, top_p=0.9, top_k=50)
                else:
                    g.update(do_sample=False, temperature=None, top_p=None, top_k=None)
                torch.cuda.synchronize(); t0 = time.time()
                with torch.inference_mode():
                    out = self.model.generate(**enc, **g, repetition_penalty=1.05)
                torch.cuda.synchronize(); dt = time.time() - t0
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                log("OOM -> batch", bs)
                continue
            gen = out[:, enc["input_ids"].shape[1]:]
            for k, j in enumerate(idx):
                ids = gen[k]
                ntok = int((ids != self.tok.pad_token_id).sum().item())
                outs[j] = self.tok.decode(ids, skip_special_tokens=True).strip()
                stats[j] = {"prompt_tokens": lens[j], "gen_tokens": ntok, "seconds": dt / len(idx)}
            i += len(idx)
        el = time.time() - t_all
        self.stats["calls"] += n
        self.stats["prompt_tokens"] += sum(lens)
        self.stats["gen_tokens"] += sum(s["gen_tokens"] for s in stats)
        self.stats["seconds"] += el
        log(f"LLM[{desc}] {n} items in {el:.1f}s ({sum(s['gen_tokens'] for s in stats) / max(el, 1e-6):.0f} tok/s)")
        return outs, stats


def parse_json_obj(text: str):
    """Extract and parse the first JSON object in an LLM reply (tolerant to code fences / trailing commas)."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    s = t.find("{")
    if s < 0:
        return None
    depth, end = 0, -1
    in_str, esc = False, False
    for k in range(s, len(t)):
        ch = t[k]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = k
                break
    cand = t[s:end + 1] if end > 0 else t[s:] + "}" * max(depth, 0)
    for attempt in range(4):
        try:
            return json.loads(cand)
        except Exception:
            if attempt == 0:
                cand = re.sub(r",\s*([}\]])", r"\1", cand)
            elif attempt == 1:
                cand = cand.replace("“", '"').replace("”", '"').replace("’", "'")
            elif attempt == 2:
                # LLMs often copy evidence containing quotation marks into JSON strings without escaping them,
                # and the brace scan above may then stop early: re-scan the whole reply with quote repair.
                cand = _escape_inner_quotes(t[s:])
                cand = re.sub(r",\s*([}\]])", r"\1", cand)
    return None


def _escape_inner_quotes(t: str) -> str:
    """Escape double quotes inside JSON strings when they are not followed by a JSON delimiter.

    A quote closes a string only if the next non-space character is one of , } ] : (or end of text).
    The object is truncated at the matching closing brace and unbalanced brackets are closed."""
    out, in_str, esc, stack = [], False, False, []
    n = len(t)
    for k, ch in enumerate(t):
        if in_str:
            if esc:
                esc = False
                out.append(ch)
            elif ch == "\\":
                esc = True
                out.append(ch)
            elif ch == '"':
                j = k + 1
                while j < n and t[j] in " \t\r\n":
                    j += 1
                if j >= n or t[j] in ",}]:":
                    in_str = False
                    out.append(ch)
                else:
                    out.append('\\"')
            elif ch == "\n":
                out.append(" ")
            else:
                out.append(ch)
            continue
        out.append(ch)
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                break
    if in_str:
        out.append('"')
    out.extend(reversed(stack))
    return "".join(out)


def parse_sections(text: str, keys: list[str]) -> dict:
    """Parse 'KEY: value' blocks (value may span lines until the next key)."""
    out = {k: "" for k in keys}
    if not text:
        return out
    pat = re.compile(r"^\s*\**\s*(" + "|".join(re.escape(k) for k in keys) + r")\s*\**\s*:\s*", re.I | re.M)
    ms = list(pat.finditer(text))
    for i, m in enumerate(ms):
        k = [kk for kk in keys if kk.lower() == m.group(1).lower()][0]
        e = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out[k] = text[m.end():e].strip().strip("*").strip()
    return out
