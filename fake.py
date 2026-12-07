"""Stub model outputs used only for offline logic testing (UNIGEN_FAKE=1)."""
import json, random, hashlib

def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)

def fake_llm_reply(conv):
    sys_ = conv[0]["content"]; u = conv[-1]["content"]
    r = random.Random(_h(u))
    if "content plan in JSON" in sys_:
        facts = [{"id": f"F{i+1}", "text": f"The council said {i+3} schools will close in 2025.", "evidence": [f"E{1 + i % 3}"]} for i in range(7)]
        if r.random() < 0.1:
            return "Sorry, here is a plan: not json"
        return json.dumps({"topic": "school closures", "angle": "Council confirms closures.", "entities": [{"name": "Leeds Council", "type": "organisation", "role": "decision maker"}],
                           "facts": facts, "visual": {"subject": "an empty classroom", "elements": ["wooden desks", "chalkboard", "closed door"], "setting": "school", "mood": "sombre"},
                           "scenes": [{"focus": ["F1"], "visual": "a closed school gate"}, {"focus": ["F2", "F3"], "visual": "parents at a meeting"}, {"focus": ["F4"], "visual": "a map with pins"}]})
    if "picture editor" in sys_:
        return "An empty classroom with wooden desks, a chalkboard and a closed door in soft light"
    if "narration scripts" in sys_:
        if "SCENE 1 VISUAL" in u:
            return "\n".join(f"SCENE {i} VISUAL: a scene number {i}\nSCENE {i} NARRATION: The council said {i+2} schools will close in 2025. Parents were told on Monday." for i in (1, 2, 3))
        return "\n".join(f"SCENE {i} NARRATION: The council said {i+2} schools will close in 2025." for i in (1, 2, 3))
    if "fact-checking sub-editor" in sys_:
        return "DELETE" if r.random() < 0.3 else "The council said 3 schools will close in 2025 [E1]."
    paras = []
    for p in range(4):
        paras.append(" ".join(f"The council said {r.randint(1, 9)} schools will close in 2025 [E{r.randint(1, 4)}]." for _ in range(3)))
    return "HEADLINE: Council confirms school closures\nSUMMARY: Three schools will close. Parents were told on Monday.\nARTICLE:\n" + "\n\n".join(paras)

def fake_nli(p, h):
    import re
    hn = set(re.findall(r"\d+", h)); pn = set(re.findall(r"\d+", p))
    return [0.9, 0.05] if hn <= pn else [0.2, 0.75]
