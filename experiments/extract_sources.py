from pathlib import Path
from zipfile import ZipFile
import json

from docx import Document
from docx.document import Document as _Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source_materials"
OUT = ROOT / "analysis"
MEDIA = OUT / "media"
OUT.mkdir(exist_ok=True)
MEDIA.mkdir(exist_ok=True)


def iter_blocks(parent):
    body = parent.element.body
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, parent)
        elif child.tag.endswith("}tbl"):
            yield Table(child, parent)


def clean(text):
    return " ".join(text.replace("\xa0", " ").split())


manifest = {"docx": [], "pdf": []}
for path in sorted(SRC.glob("*.docx")):
    doc = Document(path)
    lines = [f"FILE: {path.name}"]
    for block in iter_blocks(doc):
        if isinstance(block, Paragraph):
            text = clean(block.text)
            if text:
                style = block.style.name if block.style else ""
                lines.append(f"[P|{style}] {text}")
        else:
            lines.append("[TABLE]")
            for row in block.rows:
                cells = [clean(cell.text) for cell in row.cells]
                lines.append(" | ".join(cells))
            lines.append("[/TABLE]")
    target_media = MEDIA / path.stem
    target_media.mkdir(exist_ok=True)
    media_files = []
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if name.startswith("word/media/") and not name.endswith("/"):
                data = archive.read(name)
                target = target_media / Path(name).name
                target.write_bytes(data)
                media_files.append(str(target.relative_to(ROOT)))
    text_path = OUT / f"{path.stem}.txt"
    text_path.write_text("\n".join(lines), encoding="utf-8")
    manifest["docx"].append({
        "file": path.name,
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "inline_shapes": len(doc.inline_shapes),
        "media": media_files,
        "text": str(text_path.relative_to(ROOT)),
    })

for path in sorted(SRC.glob("*.pdf")):
    reader = PdfReader(path)
    lines = [f"FILE: {path.name}", f"PAGES: {len(reader.pages)}"]
    page_info = []
    for index, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        lines.append(f"\n===== PAGE {index} =====\n{text}")
        page_info.append({"page": index, "chars": len(text), "start": clean(text)[:180]})
    text_path = OUT / f"{path.stem}.txt"
    text_path.write_text("\n".join(lines), encoding="utf-8")
    manifest["pdf"].append({
        "file": path.name,
        "pages": len(reader.pages),
        "text": str(text_path.relative_to(ROOT)),
        "page_info": page_info,
    })

(OUT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False, indent=2))
