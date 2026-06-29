"""
Outils (tools) exposés à l'agent.

L'approche Agentic RAG repose sur la capacité de l'agent à choisir et appeler
des outils. Nous définissons ici trois outils décorés avec @tool :

  1. retrieve_documents : recherche sémantique dans la base vectorielle.
  2. list_categories     : liste les catégories disponibles (méta-connaissance).
  3. calculate           : petit calculateur pour les questions quantitatives
                           (ex : durée totale d'un circuit, conversions simples).
"""
from typing import List

from langchain_core.tools import tool

from . import config
from .vectorstore import build_vectorstore

# La base vectorielle est construite une seule fois et réutilisée.
_VECTORSTORE = None


def _get_store():
    global _VECTORSTORE
    if _VECTORSTORE is None:
        _VECTORSTORE = build_vectorstore()
    return _VECTORSTORE


@tool
def retrieve_documents(query: str) -> str:
    """Recherche les passages les plus pertinents de la base documentaire
    touristique pour répondre à une question. À utiliser pour toute question
    portant sur les destinations, activités, gastronomie ou informations
    pratiques du Maroc."""
    store = _get_store()
    results = store.similarity_search_with_relevance_scores(query, k=config.TOP_K)

    kept = [(doc, score) for doc, score in results if score >= config.RELEVANCE_THRESHOLD]
    if not kept:
        return "AUCUN_DOCUMENT_PERTINENT"

    formatted = []
    for doc, score in kept:
        formatted.append(
            f"[Source: {doc.metadata['title']} "
            f"(catégorie={doc.metadata['category']}, score={score:.2f})]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


@tool
def list_categories() -> str:
    """Retourne la liste des catégories thématiques disponibles dans la base
    documentaire. Utile pour orienter l'utilisateur ou cadrer une recherche."""
    cats = {"destination", "activite", "gastronomie", "pratique"}
    return "Catégories disponibles : " + ", ".join(sorted(cats))


@tool
def calculate(expression: str) -> str:
    """Évalue une expression arithmétique simple (ex : '9 + 2.5', '3 * 24').
    À utiliser pour les calculs de durée, de distance ou de budget."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression).issubset(allowed):
        return "ERREUR : expression non autorisée."
    try:
        # eval restreint : pas de builtins, uniquement de l'arithmétique.
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Résultat : {result}"
    except Exception as exc:  # noqa: BLE001
        return f"ERREUR de calcul : {exc}"


def get_tools() -> List:
    """Renvoie la liste des outils disponibles pour l'agent."""
    return [retrieve_documents, list_categories, calculate]
