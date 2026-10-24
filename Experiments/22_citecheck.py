"""
Phase 7 / Topic 7.3 — Validate the citation checker on SAVED answers (no model calls, seconds).

    python 22_citecheck.py phase5_v3_7b          # any saved answer run (label or file)

Phase 5 already labelled each correct answer's citation:
  cite_exact = True     the cited chunk holds the evidence  -> the checker must NOT flag it
  cite_right_doc = False the citation points to the wrong PDF -> the checker SHOULD flag it
A checker that flags good citations teaches you to ignore it, so false alarms matter most.
"""

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import citecheck, store  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run = run_eval.load_run(sys.argv[1])
    rows = [r for r in run["per_question"] if r.get("prompt_ids") and re.search(r"\[\d+\]", r["answer"])]
    if not rows:
        sys.exit("This run has no saved prompt_ids/citations to check (older runs did not save them).")
    ids = sorted({i for r in rows for i in r["prompt_ids"]})
    got = store.collection().get(ids=ids, include=["documents"])
    text = dict(zip(got["ids"], got["documents"]))
    missing = [i for i in ids if i not in text]
    print(f"{run['_file']}: {len(rows)} answers with citations"
          + (f"  ({len(missing)} chunk ids no longer in the store: re-indexed since?)" if missing else ""))

    groups = {"good (cite_exact)": [], "wrong document": [], "other": []}
    for r in rows:
        chunks = [text.get(i, "") for i in r["prompt_ids"]]
        flags = citecheck.unsupported(r["answer"], chunks)
        g = ("good (cite_exact)" if r.get("cite_exact") and r["category"] in run_eval.SUCCESS
             else "wrong document" if r.get("cite_right_doc") is False and r["cited"] else "other")
        groups[g].append((r, flags))

    for g, items in groups.items():
        flagged = [(r, f) for r, f in items if f]
        print(f"\n{g}: {len(flagged)}/{len(items)} answers flagged")
        for r, f in flagged:
            for n, sent, why in f:
                print(f"   {r['id']} [{n}] {why}: {sent[:90]!r}")
    good = groups["good (cite_exact)"]
    fa = sum(bool(f) for _, f in good)
    print(f"\nFALSE ALARMS on known-good citations: {fa}/{len(good)}"
          "   (read each: a 'false alarm' may be a real second, unsupported citation)")


if __name__ == "__main__":
    main()
