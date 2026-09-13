from io import BytesIO

from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet



def extract_resume_text(uploaded_file):
    """
    Extract text from uploaded PDF resume.
    """

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text.strip()


def create_resume_pdf(resume_text):
    """
    Convert improved resume text into a PDF.
    """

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

    style = styles["Normal"]
    style.fontName = "Helvetica"
    style.fontSize = 10
    style.leading = 14

    story = []

    for line in resume_text.split("\n"):
        line = line.strip()

        if line:
            story.append(
                Paragraph(line, style)
            )
            story.append(
                Spacer(1, 6)
            )

    doc.build(story)

    buffer.seek(0)

    return buffer