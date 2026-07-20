import os
import re
import csv
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.schema import Document


def clean_text(text: str) -> str:
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()
    return text


def load_pdf(filepath: str, filename: str) -> list:
    documents = []
    reader = PdfReader(filepath)
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = clean_text(text)
        if text.strip():
            documents.append(Document(
                page_content=text,
                metadata={"source": filename, "page": i + 1, "type": "pdf"}
            ))
    return documents


def load_txt(filepath: str, filename: str) -> list:
    loader = TextLoader(filepath, encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
        doc.metadata["source"] = filename
        doc.metadata["type"] = "txt"
    return docs


def load_docx(filepath: str, filename: str) -> list:
    documents = []
    doc = DocxDocument(filepath)
    full_text = ""
    for para in doc.paragraphs:
        if para.text.strip():
            full_text += para.text + "\n"
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                full_text += row_text + "\n"
    full_text = clean_text(full_text)
    if full_text.strip():
        documents.append(Document(
            page_content=full_text,
            metadata={"source": filename, "type": "docx"}
        ))
    return documents


def load_csv(filepath: str, filename: str) -> list:
    documents = []
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            rows = list(reader)
        if not rows:
            return documents
        headers = rows[0] if rows else []
        for i, row in enumerate(rows[1:], start=1):
            row_text = ""
            for j, cell in enumerate(row):
                header = headers[j] if j < len(headers) else f"Column_{j+1}"
                if cell.strip():
                    row_text += f"{header}: {cell.strip()}\n"
            row_text = clean_text(row_text)
            if row_text.strip():
                documents.append(Document(
                    page_content=row_text,
                    metadata={"source": filename, "row": i, "type": "csv"}
                ))
    except Exception:
        with open(filepath, "r", encoding="latin-1", errors="ignore") as f:
            content = f.read()
        content = clean_text(content)
        if content.strip():
            documents.append(Document(
                page_content=content,
                metadata={"source": filename, "type": "csv"}
            ))
    return documents


def load_pptx(filepath: str, filename: str) -> list:
    documents = []
    prs = Presentation(filepath)
    for i, slide in enumerate(prs.slides, start=1):
        slide_text = ""
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    if para.text.strip():
                        slide_text += para.text + "\n"
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        slide_text += row_text + "\n"
        slide_text = clean_text(slide_text)
        if slide_text.strip():
            documents.append(Document(
                page_content=slide_text,
                metadata={"source": filename, "slide": i, "type": "pptx"}
            ))
    return documents


LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_txt,
    ".docx": load_docx,
    ".csv": load_csv,
    ".pptx": load_pptx,
}


def load_documents(upload_folder: str) -> list:
    documents = []
    for filename in os.listdir(upload_folder):
        filepath = os.path.join(upload_folder, filename)
        ext = os.path.splitext(filename)[1].lower()
        loader_fn = LOADERS.get(ext)
        if loader_fn:
            try:
                docs = loader_fn(filepath, filename)
                documents.extend(docs)
            except Exception as e:
                print(f"Warning: Could not load {filename}: {e}")
    return documents


def split_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    return chunks
