"""
Phase 7 / Topic 7.3 — Scripted chat evaluation (memory + documents together).

    python 21_chat_eval.py                          # 3 variants, 11 turns each (~25 min on 7B)
    python 21_chat_eval.py --only v3,v3+statements
    python 21_chat_eval.py --only v3+statements     # the current chat.py settings only (~8 min)
    python 21_chat_eval.py --only v3+statements,union4 --probe   # 7.3 fixes (~20 min)

Replays fixed conversations through chat.py's OWN build_turn(), so it measures exactly what
`python chat.py --docs` does. Each turn is checked for: required facts, the cited PAGE,
refusals, and contradictions (an answer that also says "I don't know"). Long-term memory
uses a temporary file; your real memory is never touched.
"""

import importlib.util
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import config, llm  # noqa: E402
from app.longterm import LongTermMemory  # noqa: E402
from app.memory import Memory  # noqa: E402

_spec = importlib.util.spec_from_file_location("chat", ROOT / "chat.py")
chat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chat)

WASTE = "solid_waste_management_rules_2026.pdf"
# turn: (message, any-of facts, cited pages allowed (None = no citation required), refusal expected?)
CONVERSATIONS = [
    [("I am Saurabh from Mumbai, working as an AI engineer in Hyderabad", [], None, False),
     ("What is the RDF substitution target in SWM 2026?", ["15"], [5], False),
     ("and what is the starting value?", ["5%", "5 %", "five"], [5], False),
     ("what does it say about hilly areas?", ["tourist", "fee", "hotel", "carrying", "non-biodegradable"], [6], False),
     ("and what must hotels do there?", ["wet"], [6], False),
     ("where do I work?", ["hyderabad"], None, False)],
    [("What does SWM 2026 say about MRFs?", ["sort", "recover", "deposition"], [5, 8], False),
     ("what fire safety measures are suggested for them?", ["hotspot", "storage height"], [5], False),
     ("I work on the NHAI road defect detection project", [], None, False),
     ("which project do I work on?", ["nhai"], None, False),
     ("who counts as a bulk waste generator?", ["20,000", "40,000", "100 kg"], [2], False)],
]
# (prompt style, statements skip docs, union chunk count)
VARIANTS = {"baseline": ("plain", False, 3), "v3": ("v3", False, 3), "v3+statements": ("v3", True, 3),
            "union4": ("v3", True, 4)}

# Probe (not scored with the rest): conversation 1 with the ambiguous "it" made explicit.
# If this turn is answered but "what does IT say about hilly areas?" is refused, the refusal
# was about the pronoun (after two RDF questions, "it" most naturally means the RDF target).
PROBE = [("I am Saurabh from Mumbai, working as an AI engineer in Hyderabad", [], None, False),
         ("What is the RDF substitution target in SWM 2026?", ["15"], [5], False),
         ("and what is the starting value?", ["5%", "5 %", "five"], [5], False),
         ("what do the SWM 2026 rules say about hilly areas?",
          ["tourist", "fee", "hotel", "carrying", "non-biodegradable"], [6], False)]


def check(text: str, hits: list, facts: list, pages, refusal_expected: bool) -> list:
    t = text.lower()
    refused = "i don't know" in t.replace("\u2019", "'")
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    cited_pages = {(hits[i - 1].source, hits[i - 1].page) for i in cited if 1 <= i <= len(hits)}
    problems = []
    if facts and not any(f in t for f in facts):
        problems.append("missing fact")
    if refused and not refusal_expected:
        problems.append("contradiction" if len(text.strip()) > 70 else "refused")
    if pages is not None and not any(src == WASTE and pg in pages for src, pg in cited_pages):
        problems.append(f"cited {sorted(pg for _, pg in cited_pages) or 'nothing'} (want {pages})")
    if pages is None and cited and facts:
        problems.append("cited a document for a memory fact")
    return problems


def run_variant(name: str, folder: Path, convs: list = None) -> dict:
    style, skip, union_k = VARIANTS[name]
    config.UNION_K = union_k
    ok = n = 0
    t0 = time.time()
    print(f"\n========== {name} (style {style}, statements skip docs: {skip}, union chunks: {union_k}) ==========")
    for ci, conv in enumerate(convs or CONVERSATIONS, 1):
        short, previous = Memory(strategy="window"), []
        lt = LongTermMemory(path=folder / f"{name}_{ci}.json")
        for msg, facts, pages, refusal_expected in conv:
            msgs, hits = chat.build_turn(config.SYSTEM_PROMPT, short, lt, previous, msg, True,
                                         style=style, statements_skip_docs=skip)
            text, s = llm.chat(msgs, num_predict=config.RAG_ANSWER_MAX_TOKENS)
            text = text.strip()
            short.add(msg, text)
            previous.append(msg)
            lt.process(msg)
            probs = check(text, hits, facts, pages, refusal_expected)
            n += 1
            ok += not probs
            print(f"  {'OK  ' if not probs else 'FAIL'} {msg[:48]!r:<52} {', '.join(probs)}")
            if probs:
                print(f"       -> {text[:160]!r}")
                # Retrieval vs generation (Phase 4): was the right page even in the prompt?
                got = ", ".join(f"p{h.page} {h.heading[:28]!r}" for h in hits) or "(no search: statement)"
                print(f"       retrieved: {got}")
                if pages is not None:
                    there = any(h.source == WASTE and h.page in pages for h in hits)
                    print(f"       expected page {pages} in the prompt: "
                          f"{'YES -> generation failure' if there else 'NO -> retrieval failure'}")
    return {"ok": ok, "n": n, "minutes": (time.time() - t0) / 60}


def main():
    args = sys.argv[1:]
    names = args[args.index("--only") + 1].split(",") if "--only" in args else list(VARIANTS)
    if not llm.is_up():
        sys.exit("Ollama is not running. Start it with: ollama serve")
    print(f"model {config.LLM_MODEL}, follow-up search: {config.FOLLOWUP_QUERY}")
    with tempfile.TemporaryDirectory() as d:
        results = {nm: run_variant(nm, Path(d)) for nm in names}
        if "--probe" in args:
            print("\n---------- PROBE: same conversation, 'it' replaced by 'the SWM 2026 rules' ----------")
            run_variant(names[-1], Path(d), convs=[PROBE])
    print()
    for nm, r in results.items():
        print(f"  {nm:<15} {r['ok']}/{r['n']} turns fully correct   ({r['minutes']:.1f} min)")
    print("\nOne change per step: baseline -> v3 (worked example) -> v3+statements (skip search for statements).")


if __name__ == "__main__":
    main()
