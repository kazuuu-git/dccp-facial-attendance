"""
Locked exports and tamper checks.

- locked_pdf(): a PDF whose pages are pictures of the table. Its text cannot
  be selected or edited in a PDF reader (made with Pillow; no extra package).
- Every download (PDF or CSV) is fingerprinted with SHA-256 when HR clicks
  it: the fingerprint, file name and row count go in the exports table and
  the audit log.
- check_file(): HR uploads a file that was handed back (for example by
  payroll). If its fingerprint matches an export, the file is exactly as it
  was exported; if not, it was changed (even saving it again in Excel
  changes it) or it was not exported from this system.

A CSV can always be opened and edited; what this adds is that any change
can be detected.
"""

import hashlib
import io
import math
from datetime import datetime
from typing import List, Optional

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.database.db_manager import AttendanceDatabase

KIND_PDF, KIND_CSV = "PDF", "CSV"
DPI = 120
PAGE = (1403, 992)  # A4 landscape at 120 dpi
MARGIN = 48
_TS = "%Y-%m-%d %H:%M:%S"


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_export(db: AttendanceDatabase, data: bytes, file_name: str, kind: str, rows: int, actor: str) -> str:
    """Saves the fingerprint of a downloaded file (and audits it); returns the fingerprint."""
    digest = fingerprint(data)
    with db._write_transaction() as cursor:
        cursor.execute(
            "INSERT INTO exports (sha256, file_name, kind, rows, created_at, created_by) VALUES (?, ?, ?, ?, ?, ?);",
            (digest, file_name, kind, int(rows), datetime.now().strftime(_TS), actor),
        )
        db._write_audit(cursor, actor, "EXPORT_DOWNLOADED", file_name,
                        {"kind": kind, "rows": int(rows), "sha256": digest})
    return digest


def check_file(db: AttendanceDatabase, data: bytes) -> List[dict]:
    """Exports with exactly these bytes, oldest first (empty: changed, or not exported here)."""
    conn = db._get_connection()
    try:
        return [dict(r) for r in conn.execute(
            "SELECT file_name, kind, rows, created_at, created_by FROM exports WHERE sha256 = ? ORDER BY id;",
            (fingerprint(data),)).fetchall()]
    finally:
        conn.close()


def _font(size: int, bold: bool = False):
    for name in (("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _fit(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    """The text, shortened with an ellipsis to fit `width` pixels."""
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def locked_pdf(df: pd.DataFrame, title: str, subtitle: str = "", footer: str = "",
               column_labels: Optional[dict] = None) -> bytes:
    """The table as a PDF of page images (not editable text)."""
    labels = [str((column_labels or {}).get(c, c)) for c in df.columns]
    values = [["" if pd.isna(v) else str(v) for v in row] for row in df.itertuples(index=False)]
    title_font, head_font, body_font, small_font = _font(26, True), _font(15, True), _font(15), _font(13)
    probe = ImageDraw.Draw(Image.new("L", (10, 10)))

    # Column widths from the header and the longest values, scaled down to fit the page.
    usable = PAGE[0] - 2 * MARGIN
    pad = 16
    widths = []
    for i, label in enumerate(labels):
        longest = max([probe.textlength(label, font=head_font)]
                      + [probe.textlength(r[i], font=body_font) for r in values[:500]])
        widths.append(min(longest, 420) + pad)
    if widths and sum(widths) > usable:
        # Shorten only the widest columns: find the largest cap that makes everything fit.
        low, high = 0.0, max(widths)
        for _ in range(40):
            cap = (low + high) / 2
            low, high = (cap, high) if sum(min(w, cap) for w in widths) <= usable else (low, cap)
        widths = [min(w, low) for w in widths]

    row_h, head_h = 28, 32
    top = MARGIN + 70
    bottom = PAGE[1] - MARGIN - 30
    per_page = max(1, int((bottom - top - head_h) // row_h))
    chunks = [values[i:i + per_page] for i in range(0, len(values), per_page)] or [[]]
    stamp = datetime.now().strftime("%Y-%m-%d %I:%M %p")
    pages = []
    for n, chunk in enumerate(chunks, start=1):
        page = Image.new("L", PAGE, 255)
        draw = ImageDraw.Draw(page)
        draw.text((MARGIN, MARGIN), title, font=title_font, fill=0)
        draw.text((MARGIN, MARGIN + 36), subtitle or f"{len(values)} row(s)", font=small_font, fill=90)
        y = top
        draw.rectangle([MARGIN, y, PAGE[0] - MARGIN, y + head_h], fill=225)
        x = MARGIN
        for label, w in zip(labels, widths):
            draw.text((x + pad / 2, y + 7), _fit(draw, label, head_font, math.ceil(w - pad)), font=head_font, fill=0)
            x += w
        y += head_h
        if not chunk:
            draw.text((MARGIN + 8, y + 8), "No records.", font=body_font, fill=90)
        for i, row in enumerate(chunk):
            if i % 2:
                draw.rectangle([MARGIN, y, PAGE[0] - MARGIN, y + row_h], fill=244)
            x = MARGIN
            for value, w in zip(row, widths):
                draw.text((x + pad / 2, y + 5), _fit(draw, value, body_font, math.ceil(w - pad)), font=body_font, fill=0)
                x += w
            y += row_h
        draw.line([MARGIN, y, PAGE[0] - MARGIN, y], fill=180)
        note = f"Page {n} of {len(chunks)} · Exported {stamp}" + (f" · {footer}" if footer else "")
        draw.text((MARGIN, PAGE[1] - MARGIN - 14), note, font=small_font, fill=90)
        pages.append(page)

    buf = io.BytesIO()
    pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:], resolution=DPI, title=title,
                  author="DCCP Attendance System", producer="DCCP Attendance System")
    return buf.getvalue()
