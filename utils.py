from io import BytesIO
import re
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def extract_resume_text(uploaded_file) -> str:
    """Extract text from an uploaded PDF resume."""
    reader = PdfReader(uploaded_file)
    pages = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages.append(page_text)

    return "\n".join(pages).strip()


def _markdown_inline_to_reportlab(text: str) -> str:
    """Escape XML characters and convert basic Markdown bold/italic to ReportLab tags."""
    safe = escape(text)
    safe = re.sub(r"\*\*\*(.+?)\*\*\*", r"<b><i>\1</i></b>", safe)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", safe)
    return safe


def _safe_paragraph(markup: str, fallback_text: str, style: ParagraphStyle) -> Paragraph:
    """Create a ReportLab Paragraph, falling back to escaped plain text on XML errors."""
    try:
        return Paragraph(markup, style)
    except Exception:
        return Paragraph(escape(fallback_text), style)


def create_resume_pdf(resume_text: str) -> BytesIO:
    """Convert improved resume text (including Markdown) into a clean PDF."""
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "ResumeBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
    )
    heading_style = ParagraphStyle(
        "ResumeHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        spaceBefore=8,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "ResumeBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
    )

    story = []

    for raw_line in resume_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```") or re.fullmatch(r"[-*_]{3,}", line):
            continue

        heading_match = re.match(r"^#{1,6}\s+(.*)$", line)
        bullet_match = re.match(r"^[-*•]\s+(.*)$", line)

        if heading_match:
            content = heading_match.group(1)
            story.append(
                _safe_paragraph(
                    _markdown_inline_to_reportlab(content),
                    content,
                    heading_style,
                )
            )
        elif bullet_match:
            content = bullet_match.group(1)
            story.append(
                _safe_paragraph(
                    f"&bull; {_markdown_inline_to_reportlab(content)}",
                    f"• {content}",
                    bullet_style,
                )
            )
            story.append(Spacer(1, 4))
        else:
            story.append(
                _safe_paragraph(
                    _markdown_inline_to_reportlab(line),
                    line,
                    body_style,
                )
            )
            story.append(Spacer(1, 5))

    doc.build(story)
    buffer.seek(0)
    return buffer
