# Agentic RAG avec LangGraph — Assistant touristique (Maroc)

Système RAG agentique complet construit avec **LangGraph** (et non `create_agent`),
sur une base documentaire touristique. L'agent raisonne, choisit des outils,
évalue la pertinence des documents récupérés et reformule sa requête si besoin.

## Architecture

```
START → agent ──(tool_calls?)──→ tools → grade
          │                                 │
          │ (réponse finale)                ├─ pertinent ─────────────→ agent
          ▼                                 └─ non pertinent + budget → rewrite → agent
         END
```

- **State** typé (`AgentState`) : messages, compteur d'étapes, indicateur de récupération.
- **Mémoire** : `MemorySaver` (checkpointer) indexé par `thread_id` → suivi multi-tours.
- **Nœuds** : `agent`, `tools`, `grade` (auto-évaluation), `rewrite` (query rewriting).
- **Outils** : `retrieve_documents`, `list_categories`, `calculate`.

## Installation

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="votre_clé"   # ou LLM_PROVIDER=openai / ollama
```

## Utilisation

```bash
python -m src.vectorstore          # construit l'index vectoriel
python main.py "Meilleure période pour Marrakech ?"
python main.py -i                  # mode conversationnel (avec mémoire)
python visualize_graph.py          # exporte docs/graph.png
python -m evaluation.run_eval      # lance l'évaluation (20 questions)
```

## Structure

```
agentic_rag/
├── src/
│   ├── config.py        # paramètres
│   ├── vectorstore.py   # prétraitement + vectorisation (Chroma)
│   ├── tools.py         # outils de l'agent
│   ├── llm.py           # fabrique LLM (Anthropic/OpenAI/Ollama)
│   └── agent.py         # graphe LangGraph (state, nœuds, arêtes, mémoire)
├── data/knowledge_base.json
├── evaluation/          # questions + runner + résultats
├── docs/graph.png       # visualisation du graphe
├── main.py
└── visualize_graph.py
```

## Choix techniques

- Embeddings multilingues locaux (`paraphrase-multilingual-MiniLM-L12-v2`) → aucun coût d'API pour l'indexation.
- Base vectorielle Chroma persistante.
- `bind_tools` + `ToolNode` pour l'orchestration des outils.
- Garde-fou `MAX_AGENT_STEPS` contre les boucles infinies.
