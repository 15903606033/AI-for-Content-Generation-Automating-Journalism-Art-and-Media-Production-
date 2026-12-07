"""Prompt templates.  All configurations share identical writing rules; they differ only in conditioning."""
from __future__ import annotations
from .common import strip_cites

SYS_WRITER = "You are an experienced news journalist who writes accurate, well-sourced news stories."
SYS_PLANNER = "You are a news editor who turns source material into a structured content plan in JSON."
SYS_VISUAL = "You are a picture editor who writes prompts for editorial illustrations."
SYS_NARR = "You are a news video producer who writes short narration scripts."
SYS_FIX = "You are a fact-checking sub-editor who corrects sentences so that they are supported by sources."
SYS_REVIEW = "You are a careful news editor who reviews and corrects articles."

RULES = """Rules:
1. Use only facts stated in the evidence passages. Do not add names, numbers, dates, quotes or events that are not in the evidence.
2. After each sentence that reports a fact, cite the supporting passage(s) like [E1] or [E2, E4].
3. Neutral, accurate journalistic tone; the most important information first.
4. Do not mention the evidence, the passages, or yourself in the text.
Output exactly in this format:
HEADLINE: <one headline, at most 14 words>
SUMMARY: <exactly two sentences>
ARTICLE:
<the article, 250-350 words, 4-6 short paragraphs>"""


def fmt_evidence(ev: list[dict]) -> str:
    return "\n".join(f"[E{i + 1}] {e['text']}" for i, e in enumerate(ev))


def fmt_plan(z: dict, with_visual: bool = False) -> str:
    ents = "; ".join(f"{e.get('name')} ({e.get('role', e.get('type', ''))})" for e in z.get("entities", [])[:8])
    facts = "\n".join(f"- {f['id']}: {f['text']}" + (f" [{', '.join(f.get('evidence', []))}]" if f.get("evidence") else "")
                      for f in z.get("facts", []))
    s = f"Topic: {z.get('topic', '')}\nNews angle: {z.get('angle', '')}\nKey entities: {ents}\nKey facts to cover:\n{facts}"
    if with_visual:
        v = z.get("visual", {})
        s += f"\nVisual concept: {v.get('subject', '')}; elements: {', '.join(v.get('elements', []))}; setting: {v.get('setting', '')}"
    return s


def article_indep(x: str, ev: list[dict]):
    return [{"role": "system", "content": SYS_WRITER},
            {"role": "user", "content": f"Assignment: {x}\n\nEvidence passages:\n{fmt_evidence(ev)}\n\n{RULES}"}]


def article_plan(x: str, z: dict, ev: list[dict]):
    return [{"role": "system", "content": SYS_WRITER},
            {"role": "user", "content": f"Assignment: {x}\n\nContent plan (shared semantic representation):\n{fmt_plan(z)}\n\n"
                                        f"Evidence passages:\n{fmt_evidence(ev)}\n\n{RULES}\n"
                                        f"5. Cover the key facts of the content plan and follow its news angle."}]


PLAN_SCHEMA = """{
  "topic": "<short phrase>",
  "angle": "<one-sentence news angle>",
  "entities": [{"name": "<as written in evidence>", "type": "person|organisation|place|other", "role": "<role in story>"}],
  "facts": [{"id": "F1", "text": "<one atomic factual statement taken from the evidence>", "evidence": ["E1"]}],
  "visual": {"subject": "<main depictable subject>", "elements": ["<concrete visual element>", "..."], "setting": "<place/background>", "mood": "<one or two words>"},
  "scenes": [{"focus": ["F1", "F2"], "visual": "<one concrete depictable scene, max 25 words>"}]
}"""


def plan(x: str, ev: list[dict]):
    return [{"role": "system", "content": SYS_PLANNER},
            {"role": "user", "content": f"Assignment: {x}\n\nEvidence passages:\n{fmt_evidence(ev)}\n\n"
                                        "Create a content plan for a news package (article, illustration, narrated video). "
                                        "Return ONLY a JSON object with this structure:\n" + PLAN_SCHEMA + "\n"
                                        "Requirements: 6-10 facts, each a single checkable statement copied or closely paraphrased "
                                        "from the evidence, with the ids of the supporting passages; up to 8 entities; "
                                        "3-5 visual elements that can be drawn; exactly 3 scenes that follow the story order. "
                                        "Visuals must not depict identifiable real people (use generic figures or symbolic objects) "
                                        "and must not contain text or logos."}]


def image_prompt_from_article(headline: str, summary: str, article: str):
    return [{"role": "system", "content": SYS_VISUAL},
            {"role": "user", "content": f"Headline: {headline}\nSummary: {summary}\nArticle: {strip_cites(article)[:1500]}\n\n"
                                        "Write a prompt for ONE editorial illustration to accompany this article. Describe a concrete, "
                                        "depictable scene with the main subject, 3-4 visual elements and the setting, in at most 35 words. "
                                        "Do not depict identifiable real people (use generic figures or symbolic objects); no text or logos. "
                                        "Output only the prompt."}]


NARR_FMT3 = "SCENE 1 VISUAL: ...\nSCENE 1 NARRATION: ...\nSCENE 2 VISUAL: ...\nSCENE 2 NARRATION: ...\nSCENE 3 VISUAL: ...\nSCENE 3 NARRATION: ..."


def narration_indep(x: str, ev: list[dict]):
    return [{"role": "system", "content": SYS_NARR},
            {"role": "user", "content": f"Assignment: {x}\n\nEvidence passages:\n{fmt_evidence(ev)}\n\n"
                                        "Write a script for a 45-second narrated news video with exactly three scenes. For each scene give "
                                        "a VISUAL (one concrete, depictable image, max 25 words, no identifiable real people, no text) and a "
                                        "NARRATION (1-2 sentences, max 40 words) using only facts in the evidence. Do not include citation "
                                        "markers. Output exactly in this format:\n" + NARR_FMT3}]


def narration_from_article(headline: str, article: str):
    return [{"role": "system", "content": SYS_NARR},
            {"role": "user", "content": f"Article headline: {headline}\nArticle:\n{strip_cites(article)}\n\n"
                                        "Turn this article into a script for a 45-second narrated news video with exactly three scenes. "
                                        "For each scene give a VISUAL (one concrete, depictable image, max 25 words, no identifiable real "
                                        "people, no text) and a NARRATION (1-2 sentences, max 40 words) using only facts in the article. "
                                        "Output exactly in this format:\n" + NARR_FMT3}]


def narration_plan(z: dict, headline: str, article: str):
    sc = "\n".join(f"Scene {i + 1}: focus facts {', '.join(s.get('focus', []))}; visual: {s.get('visual', '')}"
                   for i, s in enumerate(z.get("scenes", [])[:3]))
    return [{"role": "system", "content": SYS_NARR},
            {"role": "user", "content": f"Content plan (shared semantic representation):\n{fmt_plan(z)}\n\nStoryboard:\n{sc}\n\n"
                                        f"Article headline: {headline}\nArticle:\n{strip_cites(article)}\n\n"
                                        "Write the narration for each of the three storyboard scenes (1-2 sentences, max 40 words each). "
                                        "Each narration must describe that scene's focus facts and be consistent with the article; use only "
                                        "facts in the article. Output exactly in this format:\n"
                                        "SCENE 1 NARRATION: ...\nSCENE 2 NARRATION: ...\nSCENE 3 NARRATION: ..."}]


def repair(sentence: str, reason: str, ev_text: str, before: str, after: str, source_name: str = "evidence passages"):
    return [{"role": "system", "content": SYS_FIX},
            {"role": "user", "content": f"Sources ({source_name}):\n{ev_text}\n\nPrevious sentence: {before or '(none)'}\n"
                                        f"Next sentence: {after or '(none)'}\n\nSentence to fix: \"{sentence}\"\nProblem: {reason}\n\n"
                                        "Rewrite the sentence so that every fact in it is supported by the sources above. Keep any citation "
                                        "markers like [E2] that remain correct, keep it fluent in context and as close to the original meaning "
                                        "as the sources allow. If no part of the sentence can be supported, output exactly: DELETE\n"
                                        "Output only the rewritten sentence."}]


def self_refine(x: str, ev: list[dict], headline: str, summary: str, article: str):
    return [{"role": "system", "content": SYS_REVIEW},
            {"role": "user", "content": f"Assignment: {x}\n\nEvidence passages:\n{fmt_evidence(ev)}\n\nDraft:\nHEADLINE: {headline}\n"
                                        f"SUMMARY: {summary}\nARTICLE:\n{article}\n\nReview the draft against the evidence. Correct or remove "
                                        "every statement, name, number or quote that is not supported by the evidence, and keep everything that "
                                        "is supported. Return the corrected package.\n" + RULES}]
