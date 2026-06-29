"""Interface en ligne de commande pour interroger l'agent."""
import argparse
import uuid

from src.agent import ask, build_graph


def main():
    parser = argparse.ArgumentParser(description="Agent touristique Agentic RAG (Maroc)")
    parser.add_argument("question", nargs="?", help="Question à poser")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Mode conversationnel avec mémoire")
    args = parser.parse_args()

    graph = build_graph()
    thread = str(uuid.uuid4())

    if args.interactive:
        print("Mode interactif (Ctrl+C pour quitter). La mémoire est conservée.\n")
        while True:
            try:
                q = input("Vous > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nAu revoir !")
                break
            if not q:
                continue
            print("Agent >", ask(graph, q, thread_id=thread), "\n")
    elif args.question:
        print(ask(graph, args.question, thread_id=thread))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
