from typing import Optional
import io

from werkzeug.datastructures import FileStorage


def extract_text_from_upload(file: FileStorage) -> Optional[str]:
    filename = (file.filename or "").lower()
    if filename.endswith(".txt"):
        return file.stream.read().decode("utf-8", errors="ignore")
    if filename.endswith(".docx"):
        try:
            import docx  # python-docx

            doc = docx.Document(file)
            paras = [p.text for p in doc.paragraphs]
            return "\n".join(paras)
        except Exception:
            return None
    if filename.endswith(".pdf"):
        try:
            import PyPDF2

            reader = PyPDF2.PdfReader(file)
            texts = []
            for page in reader.pages:
                texts.append(page.extract_text() or "")
            return "\n".join(texts)
        except Exception:
            return None
    return None



