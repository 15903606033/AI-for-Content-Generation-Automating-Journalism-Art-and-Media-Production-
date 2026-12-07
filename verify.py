"""In-loop verification components: claim segmentation, NLI-based support/contradiction, numeric and entity checks."""
from __future__ import annotations
import re
import numpy as np
from .common import FAKE, log, MODELS, split_sentences, strip_cites, numbers_in, word_count
from .retrieval import toks

MONTHS_DAYS = set("January February March April May June July August September October November December "
                  "Monday Tuesday Wednesday Thursday Friday Saturday Sunday The A An In On At For But And He She It "
                  "They We This That These Those His Her Their Its Mr Mrs Ms Dr Sir BBC UK US".split())
CAP_RE = re.compile(r"\b([A-Z][a-zA-Z'\-]{2,}(?:\s+[A-Z][a-zA-Z'\-]{2,})*)")


def claims_of(text: str, min_words: int = 5) -> list[str]:
    """Sentence-level claim units (citation markers retained for attribution analysis)."""
    out = []
    for para in re.split(r"\n\s*\n|\n", text or ""):
        for s in split_sentences(para):
            if word_count(strip_cites(s)) >= min_words:
                out.append(s.strip())
    return out


def entity_mentions(s: str) -> list[str]:
    s = strip_cites(s)
    ents = []
    for m in CAP_RE.finditer(s):
        if m.start() == 0:
            # sentence-initial: keep only if multi-word
            if " " not in m.group(1):
                continue
        e = m.group(1)
        words = [w for w in e.split() if w not in MONTHS_DAYS]
        if words:
            ents.append(" ".join(words))
    return ents


def overlap(a: list[str], b: set) -> float:
    return len([t for t in a if t in b]) / max(1, len(a))


class NLIVerifier:
    """p(entail), p(contradict) for (premise, hypothesis) with an MNLI/FEVER/ANLI-trained DeBERTa-v3-large."""

    def __init__(self, key: str = "nli", batch: int = 32):
        self.batch = batch
        if FAKE:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        mid = MODELS.get(key, key)
        self.tok = AutoTokenizer.from_pretrained(mid)
        self.model = AutoModelForSequenceClassification.from_pretrained(mid, torch_dtype=torch.bfloat16).to("cuda").eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ie, self.ic = lab["entailment"], lab["contradiction"]
        log("loaded NLI", mid, lab)

    def probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0, 2))
        if FAKE:
            from .fake import fake_nli
            return np.array([fake_nli(p, h) for p, h in pairs])
        torch = self.torch
        out = []
        for i in range(0, len(pairs), self.batch):
            b = pairs[i:i + self.batch]
            enc = self.tok([p for p, _ in b], [h for _, h in b], truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                pr = torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
            out.append(pr[:, [self.ie, self.ic]])
        return np.concatenate(out, 0)

    def verify(self, items: list[dict], m: int = 3, tau_e: float = 0.5, tau_c: float = 0.7) -> list[dict]:
        """items: [{"claim": str, "evidence": [str,...]}] -> per-claim verdicts.

        Premises: the m most lexically overlapping evidence passages plus the concatenation of the top two
        (to allow light multi-passage synthesis).  A claim is SUPPORTED iff max p_ent >= tau_e and all its
        numbers occur in the evidence; CONTRADICTED iff it is not supported and max p_con >= tau_c; otherwise
        UNSUPPORTED.
        """
        pairs, owners = [], []
        prepared = []
        for qi, it in enumerate(items):
            c = strip_cites(it["claim"])
            ev = [e for e in it["evidence"] if e]
            ct = toks(c)
            ranked = sorted(range(len(ev)), key=lambda j: -overlap(ct, set(toks(ev[j]))))
            prem = [ev[j] for j in ranked[:m]]
            if len(ranked) >= 2:
                prem.append(ev[ranked[0]] + " " + ev[ranked[1]])
            prepared.append((c, ev, ranked))
            for p in prem:
                pairs.append((p, c)); owners.append(qi)
        pr = self.probs(pairs)
        res = []
        for qi, it in enumerate(items):
            c, ev, ranked = prepared[qi]
            rows = [k for k, o in enumerate(owners) if o == qi]
            pe = float(pr[rows, 0].max()) if rows else 0.0
            pc = float(pr[rows, 1].max()) if rows else 0.0
            best = int(ranked[int(np.argmax(pr[rows[:len(ranked[:m])], 0]))]) if rows and ranked else -1
            ev_all = " ".join(ev)
            bad_nums = sorted(numbers_in(c) - numbers_in(ev_all))
            low = ev_all.lower()
            bad_ents = [e for e in entity_mentions(c) if e.lower() not in low and not any(w.lower() in low for w in e.split() if len(w) > 3)]
            supported = pe >= tau_e and not bad_nums and not (bad_ents and pe < 0.9)
            if supported:
                lab = "supported"
            elif pc >= tau_c:
                lab = "contradicted"
            else:
                lab = "unsupported"
            res.append({"claim": it["claim"], "p_ent": round(pe, 4), "p_con": round(pc, 4), "label": lab,
                        "bad_numbers": bad_nums, "bad_entities": bad_ents, "best_evidence": best})
        return res
