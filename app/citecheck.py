"""
app/citecheck.py — does a cited chunk plausibly support the sentence citing it? (Phase 7.3)

A CODE check, like the unverified-number check (6.2): it can't prove a citation right, but
it can catch citations that share no meaning with their chunk. 7.3: "You work as an AI
engineer in Hyderabad [3]" cited a waste-segregation figure; "Hotels must undertake
decentralised wet-waste processing [2]" cited the RDF chunk.

Content words = the sentence minus stopwords and citation markers, with common endings
(-ing, -ed, -es, -s) removed and then cut to 5 letters ('working' matches 'work',
'processing' matches 'process'). A citation [n] is flagged when:
  1. it shares NO content word with chunk n, or
  2. another chunk IN THE SAME PROMPT matches the sentence clearly better (>= 2 more words), or
  3. the sentence uses a word found in what the user told us (<about_user>) but NOT in the
     cited chunk ('Hyderabad'), and memory matches the sentence at least as well as the
     chunk does: the fact came from memory, and no document should be cited for it.
A fixed threshold failed both ways on real text: in a paper about waste, any section shares
'waste' and 'processing' with any sentence (so a wrong-section citation passed), while a short
correct answer echoes the QUESTION's words ('the starting value is 5%') and was flagged.
Comparing against the other chunks the model was shown avoids both.
"""

import re

STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being
this that these those it its they them their there here what which who whom whose when where why how
all any each some such no not only own same so than too very can will just should would could may might
must shall do does did done have has had having i you he she we me my your his her our us also about into
over under again further then once more most other both few nor per via according document documents
paper rules rule says said state states stated mention mentions mentioned""".split())


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[: -len(suf)]
            break
    return t[:5]


def _words(text: str) -> set:
    toks = re.findall(r"[a-z0-9]+(?:[.%][a-z0-9]+)*", text.lower())
    return {_stem(t) for t in toks if t not in STOP and (len(t) >= 3 or t.isdigit())}


def _sentences(answer: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return [p.strip(" -*\t") for p in parts if p.strip(" -*\t")]


def unsupported(answer: str, chunk_texts: list, about_user: str = "") -> list:
    """chunk_texts[i] is the text of document [i+1]; about_user is the remembered facts.
    Returns [(n, sentence, reason)] for citations that look unsupported."""
    chunk_words = [_words(t) for t in chunk_texts]
    memory_words = _words(about_user)
    flags = []
    for sent in _sentences(answer):
        nums = [int(n) for n in re.findall(r"\[(\d+)\]", sent)]
        if not nums:
            continue
        words = _words(re.sub(r"\[\d+\]", " ", sent))
        if not words:
            continue
        overlaps = [len(words & cw) for cw in chunk_words]
        best = max(range(len(overlaps)), key=lambda i: overlaps[i]) if overlaps else None
        for n in nums:
            if not 1 <= n <= len(chunk_texts):
                continue                       # invented numbers are rag.py's job (bad_citations)
            ov = overlaps[n - 1]
            mem = len(words & memory_words)
            memory_only = (words & memory_words) - chunk_words[n - 1]
            if ov == 0:
                flags.append((n, sent, "shares no words with the cited document"))
            elif memory_only and mem >= ov:
                flags.append((n, sent, f"comes from what you told me, not from [{n}]"))
            elif best is not None and overlaps[best] - ov >= 2 and best + 1 not in nums:
                flags.append((n, sent, f"[{best + 1}] matches much better ({overlaps[best]} vs {ov} words)"))
    return flags
