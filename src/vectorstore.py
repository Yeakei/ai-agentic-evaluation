"""
Prétraitement et vectorisation de la base documentaire.

Étapes :
  1. Chargement des documents JSON.
  2. Découpage en chunks (RecursiveCharacterTextSplitter).
  3. Calcul des embeddings (modèle multilingue local).
  4. Indexation dans une base vectorielle Chroma persistante.
"""
import json
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def load_raw_documents(path: str = config.KB_PATH):
    """Charge les documents bruts depuis le fichier JSON."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    docs = []
    for item in raw:
        docs.append(
            Document(
                page_content=item["content"],
                metadata={
                    "id": item["id"],
                    "title": item["title"],
                    "category": item["category"],
                },
            )
        )
    return docs


def build_chunks(documents):
    """Découpe les documents en passages plus petits pour la recherche."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embeddings():
    """Instancie le modèle d'embedding multilingue."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(force_rebuild: bool = False) -> Chroma:
    """Construit (ou recharge) la base vectorielle Chroma."""
    embeddings = get_embeddings()

    if os.path.isdir(config.VECTORSTORE_DIR) and not force_rebuild:
        return Chroma(
            persist_directory=config.VECTORSTORE_DIR,
            embedding_function=embeddings,
            collection_name="tourism_kb",
        )

    documents = load_raw_documents()
    chunks = build_chunks(documents)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=config.VECTORSTORE_DIR,
        collection_name="tourism_kb",
    )
    print(f"[vectorstore] {len(chunks)} chunks indexés depuis {len(documents)} documents.")
    return vectorstore


if __name__ == "__main__":
    build_vectorstore(force_rebuild=True)
