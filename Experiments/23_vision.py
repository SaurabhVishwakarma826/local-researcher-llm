"""
Phase 8 / Topic 8.1 — What an image costs, and can a small VLM read a diagram?

    python 23_vision.py 1                               # cost vs resolution (~5-10 min on CPU)
    python 23_vision.py 2 [--width 1036]                # read Figure 1 ITSELF (image-only facts)
    python 23_vision.py 3 --image photo.jpg --ask "What road defect is visible?" [--width 896]

Needs:  ollama pull qwen2.5vl:3b   (config.VISION_MODEL)
Images go to Ollama as base64 in the message's "images" list. Ollama reports the prompt
size INCLUDING image tokens, so image tokens = (with image) - (same prompt, no image).
"""

import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

from app import config, llm  # noqa: E402

PDF = ROOT / config.DOCS_DIR / "solid_waste_management_rules_2026.pdf"
FIG_PAGE = 2                     # page with "Figure 1: Four Stream Segregation"
WIDTHS = [448, 672, 896, 1344]


def render_page(pdf: Path, page_no: int, width: int) -> tuple:
    """PNG bytes of one PDF page at a given pixel width (height keeps the aspect ratio)."""
    page = pymupdf.open(pdf)[page_no - 1]
    zoom = width / page.rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    return pix.tobytes("png"), pix.width, pix.height


def extract_figure(pdf: Path, page_no: int) -> bytes:
    """The first EMBEDDED image on a page, as PNG bytes: the figure without the page's text."""
    doc = pymupdf.open(pdf)
    xref = doc[page_no - 1].get_images()[0][0]
    pix = pymupdf.Pixmap(doc, xref)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    return pix.tobytes("png")


def resize_image(path, width: int) -> tuple:
    """An image file path or PNG bytes, shrunk to `width` if wider (keeps aspect ratio)."""
    pix = pymupdf.Pixmap(path) if isinstance(path, (bytes, bytearray)) else pymupdf.Pixmap(str(path))
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)                     # drop transparency
    if width and pix.width > width:
        doc = pymupdf.open()
        page = doc.new_page(width=width, height=pix.height * width / pix.width)
        page.insert_image(page.rect, pixmap=pix)
        pix = page.get_pixmap()
    return pix.tobytes("png"), pix.width, pix.height


def predicted_tokens(w: int, h: int) -> int:
    """Qwen2.5-VL: 14x14 patches, 2x2 merged -> one token per 28x28 pixels (rounded)."""
    return round(w / 28) * round(h / 28)


def ask(question: str, png: bytes = None, num_predict: int = 120) -> tuple:
    msg = {"role": "user", "content": question}
    if png is not None:
        msg["images"] = [llm.image_b64(png)]
    t0 = time.time()
    text, s = llm.chat([msg], num_predict=num_predict, model=config.VISION_MODEL)
    return text.strip(), s, time.time() - t0


# ---------------------------------------------------------------------------
def exp1_cost():
    q = "What is the title of the figure on this page? Reply with the title only."
    _, base, _ = ask(q, None, num_predict=1)              # warm up + text-only prompt size
    print(f"model {config.VISION_MODEL}. Text-only prompt: {base['prompt_tokens']} tokens\n")
    print(f"{'size':>11} {'predicted':>10} {'measured':>9} {'seconds':>8}  reads title?  answer")
    for w in WIDTHS:
        png, pw, ph = render_page(PDF, FIG_PAGE, w)
        text, s, secs = ask(q, png, num_predict=40)
        img_tok = s["prompt_tokens"] - base["prompt_tokens"]
        ok = "four stream" in text.lower()
        print(f"{pw:>5}x{ph:<5} {predicted_tokens(pw, ph):>10} {img_tok:>9} {secs:>8.1f}  "
              f"{'yes' if ok else 'NO ':<12}  {text[:60]!r}")
        for warn in s["warnings"]:
            print(f"{'':>13}! {warn}")
    text_tokens = len(pymupdf.open(PDF)[FIG_PAGE - 1].get_text().split()) * 1.3
    print(f"\nFor comparison: the same page's extracted TEXT is roughly {text_tokens:.0f} tokens.")
    print("If 'measured' differs a lot from 'predicted', Ollama is resizing images itself.")


# Facts that exist ONLY inside Figure 1's pixels (checked: not in the PDF's text layer),
# so the model cannot answer from surrounding page text.
FIGURE_QUESTIONS = [
    ("According to this diagram, how is dry waste processed?", ["secondary segregation", "baling", "mrf"]),
    ("According to this diagram, how is sanitary waste handled?", ["wrapped", "labelled", "labeled"]),
    ("According to this diagram, where do the minimal residual rejects go?", ["engineered landfill"]),
    ("According to this diagram, what is the final outcome for wet waste?", ["compost", "biogas", "resource recovery"]),
]


def exp2_read(width: int):
    png, pw, ph = resize_image(extract_figure(PDF, FIG_PAGE), width)
    print(f"Figure 1 ONLY (no page text), {pw}x{ph}, ~{predicted_tokens(pw, ph)} image tokens predicted\n")
    ok_n = 0
    for q, want in FIGURE_QUESTIONS:
        text, s, secs = ask(q + " Answer in one sentence.", png, num_predict=80)
        ok = any(w in text.lower() for w in want)
        ok_n += ok
        print(f"  {'OK  ' if ok else 'FAIL'} {q}\n       -> {text[:150]!r}  ({secs:.0f}s, {s['prompt_tokens']} tok)")
    print(f"\n{ok_n}/{len(FIGURE_QUESTIONS)} answered from the diagram.")
    print("None of these facts are in the PDF's text layer: Phase 3's ingestion never saw them.")


def exp3_own(path: str, question: str, width: int):
    png, pw, ph = resize_image(Path(path), width)
    text, s, secs = ask(question, png, num_predict=200)
    print(f"{pw}x{ph}, ~{predicted_tokens(pw, ph)} image tokens predicted, "
          f"{s['prompt_tokens']} prompt tokens measured, {secs:.1f}s\n\n{text}")


if __name__ == "__main__":
    args = sys.argv[1:]
    width = int(args[args.index("--width") + 1]) if "--width" in args else (1036 if args[:1] == ["2"] else 896)
    if not llm.is_up():
        sys.exit("Ollama is not running. Start it with: ollama serve")
    key = args[0] if args else ""
    if key == "1":
        exp1_cost()
    elif key == "2":
        exp2_read(width)
    elif key == "3" and "--image" in args and "--ask" in args:
        exp3_own(args[args.index("--image") + 1], args[args.index("--ask") + 1], width)
    else:
        sys.exit(__doc__)
