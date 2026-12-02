"""
Phase 8 / Topic 8.2 — OCR vs VLM reading, on scanned pages with no text layer.

    python 24_ocr.py run                     # read every page, SAVE both outputs (slow: VLM ~2-4 min/page)
    python 24_ocr.py run --pages 2           # just one page
    python 24_ocr.py score                   # score saved outputs against eval/ocr_reference.json
    python 24_ocr.py diff                    # where OCR and VLM DISAGREE (no reference needed)

The scanned PDF is found automatically (a PDF in config.DOCS_DIR with no text layer), or
pass --pdf path. Outputs go to data/ocr_out/page<N>_ocr.txt and page<N>_vlm.txt.

Reference (needed for `score`): eval/ocr_reference.json, typed by YOU from the scan image:
    [{"page": 2, "text": "the paragraph exactly as printed ..."}]
Type it from the page itself, never by editing either output: that would bias the score.
"""

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

from app import config, llm  # noqa: E402

OUT = ROOT / "data" / "ocr_out"
REFERENCE = ROOT / "eval" / "ocr_reference.json"
VLM_WIDTH = 896                       # 8.1: printed text readable; above this costs >2x for nothing
VLM_PROMPT = ("Transcribe ALL the text on this page exactly as printed, line by line, in reading "
              "order. Do not summarise, translate, correct spelling, or add anything. "
              "Output only the transcription.")


def find_scanned_pdf() -> Path:
    for p in sorted((ROOT / config.DOCS_DIR).glob("*.pdf")):
        doc = pymupdf.open(p)
        if sum(len(pg.get_text().strip()) for pg in doc) < config.MIN_PAGE_CHARS * len(doc):
            return p
    sys.exit(f"No PDF without a text layer found in {config.DOCS_DIR}. Pass --pdf path.")


def page_image(doc, i: int) -> pymupdf.Pixmap:
    """The page as a viewer shows it, at the scan's native resolution.

    RENDERED, not extracted: scanners often store the image sideways and set the PDF page's
    /Rotate flag so viewers show it upright. The raw embedded image ignores that flag (8.2:
    a 3464x2592 scan of a portrait book page reached OCR rotated 90 degrees)."""
    page = doc[i]
    imgs = page.get_images()
    if len(imgs) == 1:
        w, h = doc.extract_image(imgs[0][0])["width"], doc.extract_image(imgs[0][0])["height"]
        zoom = max(w, h) / max(page.rect.width, page.rect.height)     # keep native detail
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))         # applies /Rotate
    else:
        pix = page.get_pixmap(dpi=200)
    if pix.alpha or pix.n > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix) if pix.n > 3 else pymupdf.Pixmap(pix, 0)
    return pix


def to_width(pix: pymupdf.Pixmap, width: int) -> pymupdf.Pixmap:
    if pix.width <= width:
        return pix
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=pix.height * width / pix.width)
    page.insert_image(page.rect, pixmap=pix)
    return page.get_pixmap()


def run_ocr(pix: pymupdf.Pixmap) -> tuple:
    from rapidocr_onnxruntime import RapidOCR
    if not hasattr(run_ocr, "engine"):
        run_ocr.engine = RapidOCR()
    if pix.n == 1:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    t0 = time.time()
    result, _ = run_ocr.engine(arr)
    lines = result or []
    conf = sum(r[2] for r in lines) / len(lines) if lines else 0.0
    return "\n".join(r[1] for r in lines), time.time() - t0, conf


def run_vlm(pix: pymupdf.Pixmap) -> tuple:
    small = to_width(pix, VLM_WIDTH)
    msg = {"role": "user", "content": VLM_PROMPT, "images": [llm.image_b64(small.tobytes("png"))]}
    t0 = time.time()
    text, s = llm.chat([msg], num_predict=1200, model=config.VISION_MODEL)
    return text.strip(), time.time() - t0, s


def cmd_run(args):
    pdf = Path(args[args.index("--pdf") + 1]) if "--pdf" in args else find_scanned_pdf()
    doc = pymupdf.open(pdf)
    pages = ([int(x) for x in args[args.index("--pages") + 1].split(",")] if "--pages" in args
             else list(range(1, len(doc) + 1)))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{pdf.name}: {len(doc)} pages, text layer {sum(len(p.get_text().strip()) for p in doc)} chars\n")
    for n in pages:
        pix = page_image(doc, n - 1)
        ocr, ocr_s, conf = run_ocr(pix)
        (OUT / f"page{n}_ocr.txt").write_text(ocr, encoding="utf-8")
        print(f"page {n}: {pix.width}x{pix.height} as displayed (PDF rotation flag: {doc[n - 1].rotation})")
        print(f"   OCR  {ocr_s:6.1f}s  {len(ocr.split()):>4} words  mean confidence {conf:.2f}")
        vlm, vlm_s, s = run_vlm(pix)
        (OUT / f"page{n}_vlm.txt").write_text(vlm, encoding="utf-8")
        cut = "  (CUT OFF by num_predict)" if s.get("done_reason") == "length" else ""
        print(f"   VLM  {vlm_s:6.1f}s  {len(vlm.split()):>4} words  "
              f"({s['prompt_tokens']} prompt tokens, {s['output_tokens']} written){cut}", flush=True)
    print(f"\nSaved to {OUT.relative_to(ROOT)}. Open both files for a page and compare them with the scan.")
    print("Then type a reference paragraph into eval/ocr_reference.json and run:  python 24_ocr.py score")


# --------------------------------------------------------------------------- scoring
def _norm_words(text: str) -> list:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def _edit(a: list, b: list) -> int:
    """Levenshtein distance between two sequences (words or characters)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def best_window(ref: list, out: list) -> list:
    """The stretch of the page output that corresponds to the reference paragraph
    (outputs contain the whole page; the reference is one paragraph)."""
    n = len(ref)
    best, best_d = out[:n], None
    for size in {max(1, int(n * f)) for f in (0.8, 0.9, 1.0, 1.1, 1.25)}:
        for start in range(0, max(1, len(out) - size + 1)):
            w = out[start:start + size]
            d = _edit(ref, w)
            if best_d is None or d < best_d:
                best, best_d = w, d
    return best


def cmd_score(args):
    if not REFERENCE.exists():
        sys.exit(f"Missing {REFERENCE.relative_to(ROOT)}. See the instructions at the top of this file.")
    refs = json.loads(REFERENCE.read_text(encoding="utf-8"))
    for r in refs:
        ref = _norm_words(r["text"])
        if "type one paragraph here" in r["text"].lower():
            sys.exit(f"page {r['page']}: the reference is still the template text. Type a real paragraph "
                     "from the scan into eval/ocr_reference.json first.")
        if len(ref) < 30:
            print(f"\n! page {r['page']}: the reference has only {len(ref)} words; "
                  "with so few, one error moves WER by several points.")
        print(f"\npage {r['page']}: reference {len(ref)} words")
        for method in ("ocr", "vlm"):
            f = OUT / f"page{r['page']}_{method}.txt"
            if not f.exists():
                print(f"   {method.upper()}  (no saved output: run  python 24_ocr.py run --pages {r['page']})")
                continue
            win = best_window(ref, _norm_words(f.read_text(encoding="utf-8")))
            wer = _edit(ref, win) / len(ref)
            ref_c, win_c = " ".join(ref), " ".join(win)
            cer = _edit(list(ref_c), list(win_c)) / max(1, len(ref_c))
            wrong = [w for w in ref if w not in win]
            added = [w for w in win if w not in ref]
            print(f"   {method.upper()}  WER {wer:5.1%}   CER {cer:5.1%}")
            if wrong:
                print(f"         missing or misread: {wrong[:12]}")
            if added:
                print(f"         not in the reference: {added[:12]}   <- for the VLM, check these are not invented")
    print("\nWER counts whole words; CER counts characters (kinder to small slips and lost spaces).")


def cmd_diff(args):
    """Two very different readers agreeing is good evidence; where they DISAGREE is where to
    look at the scan. Needs no reference, so it works on every page."""
    import difflib
    pages = sorted({int(re.search(r"page(\d+)_", f.name).group(1)) for f in OUT.glob("page*_ocr.txt")})
    for n in pages:
        vf = OUT / f"page{n}_vlm.txt"
        if not vf.exists():
            continue
        a = _norm_words((OUT / f"page{n}_ocr.txt").read_text(encoding="utf-8"))
        b = _norm_words(vf.read_text(encoding="utf-8"))
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        agree = sum(m.size for m in sm.get_matching_blocks())
        print(f"\npage {n}: OCR {len(a)} words, VLM {len(b)} words, {agree} in agreement "
              f"({agree / max(1, max(len(a), len(b))):.0%})")
        shown = 0
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                continue
            o, v = " ".join(a[i1:i2]), " ".join(b[j1:j2])
            label = {"replace": "differ", "delete": "OCR only", "insert": "VLM only"}[op]
            print(f"   {label:<9} OCR: {o[:60]!r:<64} VLM: {v[:60]!r}")
            shown += 1
            if shown >= 15:
                print("   ... (more differences not shown)")
                break
    print("\nCheck each difference against the scan: 'VLM only' text that is NOT on the page is invented;")
    print("'OCR only' or 'differ' shows where one of them misread.")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        if not llm.is_up():
            sys.exit("Ollama is not running. Start it with: ollama serve")
        cmd_run(a)
    elif a[:1] == ["score"]:
        cmd_score(a)
    elif a[:1] == ["diff"]:
        cmd_diff(a)
    else:
        sys.exit(__doc__)
