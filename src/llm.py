"""Fabrique du modèle de langage (LLM).

Par défaut on utilise Claude via langchain_anthropic. Une variable
d'environnement permet de basculer vers OpenAI ou un modèle Ollama local
sans changer le reste du code.
"""
from . import config


def get_llm(tools=None):
    """Retourne un LLM configuré, éventuellement lié à des outils (bind_tools)."""
    provider = config.LLM_PROVIDER.lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
    else:
        raise ValueError(f"Fournisseur LLM inconnu : {provider}")

    if tools:
        return llm.bind_tools(tools)
    return llm
