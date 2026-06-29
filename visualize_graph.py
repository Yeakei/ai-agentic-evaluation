"""Visualisation du graphe LangGraph (PNG via Mermaid)."""
import os

from src.agent import build_graph
from src.config import BASE_DIR


def main():
    graph = build_graph(with_memory=False)
    out_path = os.path.join(BASE_DIR, "docs", "graph.png")
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open(out_path, "wb") as f:
            f.write(png_bytes)
        print(f"Graphe enregistré : {out_path}")
    except Exception as exc:  # nécessite un accès réseau (mermaid.ink)
        print(f"Rendu PNG indisponible ({exc}). Voici le code Mermaid :\n")
        print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
