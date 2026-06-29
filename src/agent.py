"""
Architecture du graphe Agentic RAG avec LangGraph.

Contrairement à create_agent de LangChain qui fournit une boucle ReAct
préconstruite, nous bâtissons explicitement le graphe avec :

  - un STATE typé (AgentState) qui circule entre les nœuds ;
  - une MÉMOIRE conversationnelle (MemorySaver / checkpointer) indexée par
    thread_id, ce qui permet le suivi multi-tours ;
  - des NŒUDS : agent (raisonnement), tools (exécution d'outils),
    grade (évaluation de pertinence), rewrite (reformulation de requête) ;
  - des ARÊTES CONDITIONNELLES qui orchestrent le raisonnement et la décision.

Flux :

  START -> agent --(tool_calls ?)--> tools -> grade
                       |                          |
                       | (réponse finale)         |--(pertinent)--> agent
                       v                          |--(non pertinent & budget)--> rewrite -> agent
                      END                         |--(budget épuisé)--> agent
"""
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from . import config
from .llm import get_llm
from .tools import get_tools


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
class AgentState(TypedDict):
    """État partagé entre les nœuds du graphe."""
    messages: Annotated[list, add_messages]  # historique (réduit par add_messages)
    steps: int          # nombre d'itérations agent (garde-fou)
    retrieval_ok: bool  # dernier appel de récupération jugé pertinent ?


SYSTEM_PROMPT = """Tu es un assistant touristique spécialisé sur le Maroc.

Règles :
- Pour toute question factuelle, utilise l'outil retrieve_documents AVANT de répondre.
- Pour les calculs (durées, budgets), utilise l'outil calculate.
- Réponds uniquement à partir des documents récupérés. Si l'information n'est pas
  disponible, dis-le honnêtement sans inventer.
- Cite la destination/catégorie concernée et réponds en français, de façon concise.
"""


# --------------------------------------------------------------------------- #
# Nœuds
# --------------------------------------------------------------------------- #
_TOOLS = get_tools()
_LLM_WITH_TOOLS = get_llm(tools=_TOOLS)


def agent_node(state: AgentState) -> dict:
    """Nœud de raisonnement : le LLM décide d'appeler un outil ou de répondre."""
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    # Garde-fou : si le budget d'étapes est épuisé, on force une réponse directe.
    if state.get("steps", 0) >= config.MAX_AGENT_STEPS:
        llm = get_llm()  # sans outils -> oblige une réponse textuelle
        response = llm.invoke(
            messages + [SystemMessage(content="Budget d'outils épuisé : "
                                              "réponds maintenant au mieux.")]
        )
    else:
        response = _LLM_WITH_TOOLS.invoke(messages)

    return {"messages": [response], "steps": state.get("steps", 0) + 1}


tool_node = ToolNode(_TOOLS)


def grade_node(state: AgentState) -> dict:
    """Évalue si la dernière récupération a renvoyé des documents pertinents."""
    last = state["messages"][-1]
    ok = True
    if isinstance(last, ToolMessage):
        if "AUCUN_DOCUMENT_PERTINENT" in str(last.content):
            ok = False
    return {"retrieval_ok": ok}


def rewrite_node(state: AgentState) -> dict:
    """Reformule la question de l'utilisateur pour améliorer la récupération."""
    # On récupère la dernière question humaine.
    human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    question = human.content if human else ""
    llm = get_llm()
    prompt = (
        "La recherche documentaire n'a rien renvoyé de pertinent. "
        "Reformule la question suivante en termes plus généraux et avec des "
        "mots-clés alternatifs, en une seule phrase, sans préambule :\n\n"
        f"{question}"
    )
    reformulated = llm.invoke([HumanMessage(content=prompt)]).content
    # On injecte la reformulation comme nouveau tour utilisateur.
    return {"messages": [HumanMessage(content=f"(reformulé) {reformulated}")]}


# --------------------------------------------------------------------------- #
# Arêtes conditionnelles
# --------------------------------------------------------------------------- #
def route_after_agent(state: AgentState) -> Literal["tools", "end"]:
    """Après l'agent : appel d'outil ou fin ?"""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "end"


def route_after_grade(state: AgentState) -> Literal["agent", "rewrite"]:
    """Après évaluation : reprendre le raisonnement ou reformuler ?"""
    if state.get("retrieval_ok", True):
        return "agent"
    # Récupération ratée : reformuler tant que le budget le permet.
    if state.get("steps", 0) < config.MAX_AGENT_STEPS:
        return "rewrite"
    return "agent"


# --------------------------------------------------------------------------- #
# Construction du graphe
# --------------------------------------------------------------------------- #
def build_graph(with_memory: bool = True):
    """Assemble et compile le graphe LangGraph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("rewrite", rewrite_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "end": END}
    )
    workflow.add_edge("tools", "grade")
    workflow.add_conditional_edges(
        "grade", route_after_grade, {"agent": "agent", "rewrite": "rewrite"}
    )
    workflow.add_edge("rewrite", "agent")

    checkpointer = MemorySaver() if with_memory else None
    return workflow.compile(checkpointer=checkpointer)


def ask(graph, question: str, thread_id: str = "default") -> str:
    """Pose une question au graphe (avec mémoire par thread_id)."""
    config_dict = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=question)], "steps": 0, "retrieval_ok": True},
        config=config_dict,
    )
    return result["messages"][-1].content


if __name__ == "__main__":
    g = build_graph()
    print(ask(g, "Quelle est la meilleure période pour visiter Marrakech ?"))
