"""
Phase 8 / Topic 8.3 — Multimodal RAG: does a question about a figure retrieve that figure?

    python 25_multimodal.py            # re-index if needed (first time ~20 min of VLM calls), then test
    python 25_multimodal.py --test     # test only (the store is already indexed)

Exit criterion (learning plan, Phase 8): an image-bearing PDF is ingested such that a question
about a figure retrieves that figure. Also checks the scanned book (no text layer before 8.3).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config, ingest, retrieve, store  # noqa: E402

WASTE = "solid_waste_management_rules_2026.pdf"
SCAN = "SCAN_20260927_122959913.pdf"
# (question, source, page, must the hit be a FIGURE chunk?)
CASES = [
    ("According to Figure 1, how is sanitary waste handled?", WASTE, 2, True),
    ("In the four-stream segregation diagram, where do the minimal residual rejects end up?", WASTE, 2, True),
    ("What does the leachate generation pathways figure show?", WASTE, 7, True),
    ("What does the schematic of the EBWGR framework show?", WASTE, 3, True),
    ("What three options are there for handling missing values in total_bedrooms?", SCAN, 2, False),
    ("Which strategies can SimpleImputer use besides the median?", SCAN, 3, False),
    ("What does fit_transform() do in Scikit-Learn?", SCAN, 4, False),
    ("Why should you write functions to prepare data instead of doing it manually?", SCAN, 1, False),
]


def reindex():
    t0 = time.time()
    print(f"Indexing {config.DOCS_DIR} (INDEX_VERSION {config.INDEX_VERSION}, vision ingest "
          f"{'ON' if config.VISION_INGEST else 'OFF'}). First time: ~1-2 min per scanned page or figure.\n")
    for r in store.index_folder():
        print(f"{r['source']}: {r['status']}, {r['chunks']} chunks, {r['seconds']:.0f}s")
        if r.get("report"):
            ingest.print_report(r["report"])
    print(f"\nindexing took {time.time() - t0:.0f}s")


def show_new_chunks():
    got = store.collection().get(include=["metadatas", "documents"])
    rows = [(i, m, d) for i, m, d in zip(got["ids"], got["metadatas"], got["documents"])
            if m.get("origin", "text") != "text"]
    print(f"\n{len(rows)} chunks the text layer never had:")
    for i, m, d in sorted(rows):
        print(f"  {m['origin']:<10} {i:<44} heading: {m['heading'][:50]!r}")
    print("\nRead the headings of the vlm-page chunks: is each a real heading, or just the page's first line?")


def test():
    print(f"\nRetrieval ({config.RETRIEVAL_MODE} + {config.RERANKER}, top {config.TOP_K}):")
    ok = 0
    for q, src, page, need_fig in CASES:
        hits = retrieve.search(q, k=config.TOP_K)
        good = [h for h in hits if h.source == src and h.page == page and (("-fig" in h.id) or not need_fig)]
        ok += bool(good)
        where = f"rank {hits.index(good[0]) + 1}: {good[0].id}" if good else \
                "MISSED. got " + ", ".join(f"{h.source[:12]} p{h.page}{' fig' if '-fig' in h.id else ''}" for h in hits)
        print(f"  {'OK  ' if good else 'FAIL'} {q[:66]:<68} {where}")
    print(f"\n{ok}/{len(CASES)}. Exit criterion = the 4 figure questions retrieve their FIGURE chunk.")
    print("Then check nothing else got worse:  python eval\\run_eval.py retrieval --label phase8")


if __name__ == "__main__":
    if "--test" not in sys.argv:
        reindex()
    show_new_chunks()
    test()
