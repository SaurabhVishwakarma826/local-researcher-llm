"""
app/vision_ingest.py — reading what the text layer can't (Phase 8.3).

Two jobs for the vision model (config.VISION_MODEL), both at INGESTION time, never per question:
  transcribe_page()  pages with no text layer (scans). 8.2: the VLM read all 4 scanned pages
                     completely; OCR silently dropped ~15% (lines near curved edges).
  describe_figure()  large images on normal pages. 8.2: Figure 1's content ("Wrapped, labelled
                     separate handling", ...) exists ONLY as pixels, so RAG never saw it.

Rules from Phase 8:
  - Always RENDER the page/region as displayed, never the raw embedded image (8.2: a scan
    stored sideways reached OCR rotated 90 degrees).
  - 896 px wide is enough for printed text (8.1); above that costs >2x tokens for nothing.
  - Every VLM result is CACHED on disk, keyed by the image bytes + model + prompt, so a
    re-index (INDEX_VERSION bump) costs seconds, not ~20 minutes of VLM calls.
  - Figures (8.3 audit: 4 of 12 descriptions had real errors) use STRUCTURED output and code checks:
      * the model only CLASSIFIES the image (JSON); code skips photos and logos. Asked to "reply
        SKIP" in free text, it described identifiable people anyway, and wrote "2. Skip" mid-answer.
      * text items that echo the prompt's own instructions are dropped (p11: it listed the prompt
        as "the text in the image").
      * every number must also be seen by OCR in the same region, or that item is dropped (p3: it
        turned garbled source text into an invented threshold, ">= 4,000 T/day").
"""

import difflib
import hashlib
import json
import re
import time
from pathlib import Path

import pymupdf

from app import config, llm

TRANSCRIBE_PROMPT = ("Transcribe ALL the text on this page exactly as printed, line by line, in reading "
                     "order. Do not summarise, translate, correct spelling, or add anything. "
                     "Output only the transcription.")
FIGURE_PROMPT = ("This image is a figure from a document{caption}. Fill in the JSON fields. "
                 "kind: what the image is. text_in_image: every piece of text written IN the image, "
                 "exactly as written, in reading order (an empty list if there is none). "
                 "explanation: two or three sentences on what it shows (steps, flows, comparisons). "
                 "Describe only what is visible; add no outside knowledge.")
FIGURE_SCHEMA = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": ["diagram", "chart", "table", "photo", "logo", "other"]},
    "text_in_image": {"type": "array", "items": {"type": "string"}},
    "explanation": {"type": "string"}},
    "required": ["kind", "text_in_image", "explanation"]}
SKIP_KINDS = {"photo", "logo"}        # decided by CODE from the model's classification
# Per KIND: bump only the kind whose prompt or post-processing changed. (8.3: one shared version
# was bumped for the figure prompt, and all 4 scanned pages were needlessly re-transcribed: 9 min.)
PROMPT_VERSIONS = {"page": "1", "figure": "2"}
# Phrases from our own prompts: if a "text in the image" item contains one, the model is
# reporting the PROMPT, not the image (8.3, p11).
_PROMPT_ECHO = ("one sentence", "every piece of text", "reading order", "what kind of figure",
                "two or three sentences", "fill in the json", "text_in_image", "describe only what")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CAPTION = re.compile(r"^\s*(figure|fig\.)\s*\d+", re.IGNORECASE)


# --------------------------------------------------------------------------- cache
def _cached(kind: str, png: bytes, prompt: str, num_predict: int, fmt: dict = None) -> tuple:
    """(text, seconds, from_cache). One VLM call per unique (image, model, prompt), ever."""
    key = hashlib.sha256(png + config.VISION_MODEL.encode() + prompt.encode()
                         + PROMPT_VERSIONS[kind].encode()).hexdigest()[:20]
    path = Path(config.VISION_CACHE_DIR) / f"{kind}_{key}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return d["text"], d["seconds"], True
    msg = {"role": "user", "content": prompt, "images": [llm.image_b64(png)]}
    t0 = time.time()
    text, _ = llm.chat([msg], num_predict=num_predict, model=config.VISION_MODEL, fmt=fmt)
    secs = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text.strip(), "seconds": secs, "model": config.VISION_MODEL},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    return text.strip(), secs, False


def _render(page, clip=None, width: int = None) -> pymupdf.Pixmap:
    """Render as DISPLAYED (applies rotation and placement), scaled to `width` pixels."""
    width = width or config.VISION_PAGE_WIDTH
    rect = clip or page.rect
    zoom = width / rect.width
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)


# --------------------------------------------------------------------------- pages
def _ocr_text(pix: pymupdf.Pixmap):
    """RapidOCR's reading of an image, or None if RapidOCR isn't installed."""
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    if not hasattr(_ocr_text, "engine"):
        _ocr_text.engine = RapidOCR()
    if pix.n == 1 or pix.n > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    result, _ = _ocr_text.engine(arr)
    return " ".join(r[1] for r in (result or []))


def _ocr_agreement(page, vlm_text: str):
    """8.2's audit: share of words where OCR and VLM agree. None if RapidOCR isn't installed."""
    ocr = _ocr_text(_render(page, width=2000))
    if ocr is None:
        return None
    norm = lambda t: re.sub(r"[^\w\s]", " ", t.lower()).split()
    a, b = norm(ocr), norm(vlm_text)
    if not a and not b:
        return 1.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / max(len(a), len(b))


def transcribe_page(page) -> dict:
    png = _render(page).tobytes("png")
    text, secs, hit = _cached("page", png, TRANSCRIBE_PROMPT, 1500)
    agree = _ocr_agreement(page, text) if text else None
    return {"text": text, "seconds": secs, "cached": hit, "ocr_agreement": agree}


# --------------------------------------------------------------------------- figures
def _caption_near(page, rect) -> str:
    """A 'Figure N ...' line within 80 pt above or below the image, if there is one."""
    best, best_d = "", None
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for line in b["lines"]:
            t = "".join(s["text"] for s in line["spans"]).strip()
            if not _CAPTION.match(t):
                continue
            y0, y1 = line["bbox"][1], line["bbox"][3]
            d = min(abs(y0 - rect.y1), abs(rect.y0 - y1))
            if d <= 80 and (best_d is None or d < best_d):
                best, best_d = t, d
    return best


def find_figures(page) -> list:
    """Images covering at least config.VISION_MIN_FIGURE_SHARE of the page (skips logos/icons)."""
    area = page.rect.width * page.rect.height
    out, seen = [], set()
    for img in page.get_images(full=True):
        for r in page.get_image_rects(img[0]):
            key = (round(r.x0), round(r.y0))
            if r.width * r.height / area >= config.VISION_MIN_FIGURE_SHARE and key not in seen:
                seen.add(key)
                out.append(r)
    return sorted(out, key=lambda r: (r.y0, r.x0))


def _numbers(text: str) -> set:
    """Numbers as DIGITS ONLY: OCR read the figure's "20,000" as "20.000", and comparing them as
    strings dropped a correct threshold. Single digits are ignored (list numbers, "m2")."""
    out = set()
    for n in _NUM.findall(text):
        digits = re.sub(r"[,.]", "", n)
        if len(digits) > 1:
            out.add(digits)
    return out


def describe_figure(page, rect) -> dict:
    caption = _caption_near(page, rect)
    hint = f', captioned "{caption}"' if caption else ""
    png = _render(page, clip=rect, width=min(config.VISION_PAGE_WIDTH, max(448, int(rect.width * 3)))).tobytes("png")
    raw, secs, hit = _cached("figure", png, FIGURE_PROMPT.format(caption=hint), 700, FIGURE_SCHEMA)
    base = {"caption": caption, "seconds": secs, "cached": hit, "notes": []}
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return {**base, "text": "", "skipped": True, "notes": ["unreadable JSON from the model: skipped"]}
    kind = str(d.get("kind", "other"))
    if kind in SKIP_KINDS:
        return {**base, "text": "", "skipped": True, "notes": [f"classified as {kind}: not indexed"]}

    items = [str(t).strip() for t in d.get("text_in_image", []) if str(t).strip()]
    explanation = str(d.get("explanation", "")).strip()
    notes = []
    echo = [t for t in items if any(p in t.lower() for p in _PROMPT_ECHO)]
    if echo:
        notes.append(f"dropped {len(echo)} item(s) echoing the prompt: {echo[:2]}")
        items = [t for t in items if t not in echo]

    ocr = _ocr_text(_render(page, clip=rect, width=2000))
    if ocr is None:
        notes.append("numbers NOT checked (RapidOCR not installed)")
    else:
        seen = _numbers(ocr)
        bad = [t for t in items if _numbers(t) - seen]
        if bad:
            notes.append(f"dropped {len(bad)} item(s) with numbers OCR did not see: {bad[:3]}")
            items = [t for t in items if t not in bad]
        sentences = re.split(r"(?<=[.!?])\s+", explanation)
        keep = [x for x in sentences if not (_numbers(x) - seen - _numbers(" ".join(items)))]
        if len(keep) < len(sentences):
            notes.append(f"dropped {len(sentences) - len(keep)} explanation sentence(s) with unseen numbers")
        explanation = " ".join(keep)

    text = (f"Kind: {kind}\n"
            + ("Text in the figure:\n" + "\n".join(f"- {t}" for t in items) + "\n" if items else "")
            + (f"What it shows: {explanation}" if explanation else ""))
    return {**base, "text": text.strip(), "skipped": not (items or explanation), "notes": notes}