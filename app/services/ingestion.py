
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from docx import Document as DocxDocument


SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


def load_file(path: Path) -> list[Document]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = path.suffix.lower()

    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        docs = PyPDFLoader(str(path)).load()

    elif suffix in {".txt", ".md"}:
        docs = TextLoader(str(path), encoding="utf-8").load()

    elif suffix == ".docx":
        doc = DocxDocument(str(path))

        text = "\n".join(
            p.text for p in doc.paragraphs if p.text.strip()
        )

        docs = [
            Document(
                page_content=text,
                metadata={"source": str(path)}
            )
        ]

    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    docs = [
        doc for doc in docs
        if doc.page_content and doc.page_content.strip()
    ]

    if not docs:
        raise ValueError(f"No readable text found in file: {path}")

    return docs


def chunk_documents(docs: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        add_start_index=True,
    )

    chunks = splitter.split_documents(list(docs))

    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise ValueError("No text chunks were generated from the documents.")

    return chunks