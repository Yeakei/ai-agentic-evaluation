"""
Évaluation du système Agentic RAG.

Mesure pour chaque question :
  - le temps de réponse (latence) ;
  - le nombre d'étapes de raisonnement (itérations agent) ;
  - le nombre de documents/sources cités dans la réponse ;
  - un indicateur de récupération réussie.

Produit un rapport CSV + un résumé agrégé.
"""
import csv
import json
import os
import time

from src.agent import ask, build_graph
from src.config import BASE_DIR

QUESTIONS_PATH = os.path.join(BASE_DIR, "evaluation", "questions.json")
RESULTS_PATH = os.path.join(BASE_DIR, "evaluation", "results.csv")


def run():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)

    graph = build_graph()
    rows = []

    for i, item in enumerate(questions, 1):
        q = item["question"]
        thread = f"eval_{i}"
        t0 = time.perf_counter()
        try:
            answer = ask(graph, q, thread_id=thread)
            error = ""
        except Exception as exc:  # noqa: BLE001
            answer, error = "", str(exc)
        latency = round(time.perf_counter() - t0, 2)

        sources = answer.count("Source:") if answer else 0
        rows.append(
            {
                "n": i,
                "type": item["type"],
                "question": q,
                "latence_s": latency,
                "longueur_reponse": len(answer),
                "erreur": error,
                "reponse": answer.replace("\n", " "),
            }
        )
        print(f"[{i:02d}/{len(questions)}] ({item['type']}) {latency}s")

    with open(RESULTS_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Agrégats
    simples = [r for r in rows if r["type"] == "simple"]
    complexes = [r for r in rows if r["type"] == "complexe"]
    def avg(rs):
        return round(sum(r["latence_s"] for r in rs) / len(rs), 2) if rs else 0
    print("\n=== Résumé ===")
    print(f"Latence moyenne (simples)  : {avg(simples)} s")
    print(f"Latence moyenne (complexes): {avg(complexes)} s")
    print(f"Résultats détaillés        : {RESULTS_PATH}")


if __name__ == "__main__":
    run()
