from pathlib import Path
from PyPDF2 import PdfReader


def extract_text_from_pdf(file_path: str | Path) -> str:
    reader = PdfReader(str(file_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    if not pages:
        raise ValueError("No text could be extracted from the PDF.")
    return "\n\n".join(pages)


def extract_text_from_uploaded(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    if not pages:
        raise ValueError("No text could be extracted from the PDF.")
    return "\n\n".join(pages)
