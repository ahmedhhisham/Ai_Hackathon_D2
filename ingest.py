import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_chroma import Chroma
import config
import shutil


def load_pdfs(data_dir: Path):
    all_pages = []
    pdf_files = list(data_dir.glob("*.pdf"))
    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()
        for idx, page in enumerate(pages):
            page.metadata["document_name"] = pdf_file.name
            page.metadata["page_number"] = idx + 1
            page.metadata["page"] = idx
        all_pages.extend(pages)
    return all_pages

def chunk_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE * 4,
        chunk_overlap=config.CHUNK_OVERLAP * 4,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(pages)
    
    for idx, chunk in enumerate(chunks):
        doc_name = chunk.metadata.get("document_name", "doc")
        page_num = chunk.metadata.get("page_number", 1)
        chunk.metadata["chunk_id"] = f"{doc_name}:p{page_num}:c{idx}"
    return chunks

def get_embedding_function():
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

def build_index(chunks):
    embedding_fn = get_embedding_function()

    if os.path.exists(config.CHROMA_PERSIST_DIR):
        shutil.rmtree(config.CHROMA_PERSIST_DIR)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        persist_directory=config.CHROMA_PERSIST_DIR
    )
    return vectordb