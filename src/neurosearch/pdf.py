import hashlib
from dataclasses import dataclass
from io import BytesIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


@dataclass(frozen=True)
class ParsedPdf:
    doc_id: str
    filename: str
    pages: list[str]  # pages[0] is page 1

    @property
    def text(self) -> str:
        return "\n\n".join(f"[Page {n}]\n{page}" for n, page in enumerate(self.pages, start=1))


def parse_pdf(data: bytes, filename: str) -> ParsedPdf:
    reader = PdfReader(BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    # Content hash: the same PDF always gets the same id, so re-uploading it is idempotent.
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    return ParsedPdf(doc_id=doc_id, filename=filename, pages=pages)


def chunk_pdf(pdf: ParsedPdf, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # Split page by page so every chunk maps to exactly one page for citations.
    return [
        Document(
            page_content=piece,
            metadata={"doc_id": pdf.doc_id, "filename": pdf.filename, "page": page_no},
        )
        for page_no, text in enumerate(pdf.pages, start=1)
        for piece in splitter.split_text(text)
    ]
