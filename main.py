"""Run the same queries through vector RAG, Graph RAG, and Agentic RAG.

Usage:  python main.py
"""

from agentic_rag import AgenticRAG
from corpus import DOCUMENTS
from graph_rag import GraphRAG
from vector_rag import VectorRAG

QUERIES = [
    # Single-hop lookup: vector similarity is enough.
    "When is cluster-3 scheduled for maintenance?",
    # Multi-hop: the middle fact (payments API -> cluster-3) shares no
    # vocabulary with the query, so vector search misses it.
    "Will the checkout service be affected by Friday's maintenance?",
    # Dynamic multi-source question: an agent should traverse the graph
    # AND pull supporting detail (the escalation fact) via vector search.
    "Who is on the escalation path if the checkout service is affected by the Friday maintenance?",
]


def banner(text: str, char: str = "=") -> None:
    print(f"\n{char * 78}\n{text}\n{char * 78}")


def main() -> None:
    vector = VectorRAG(DOCUMENTS)
    graph = GraphRAG(DOCUMENTS)
    agentic = AgenticRAG(DOCUMENTS)

    for query in QUERIES:
        banner(f"QUERY: {query}")

        v = vector.answer(query)
        print("\n--- vector RAG (top-k cosine similarity) ---")
        for line in v["retrieved"]:
            print(f"  {line}")

        g = graph.answer(query)
        print("\n--- Graph RAG (entity extraction + traversal) ---")
        print(f"  seed entities: {g['seeds']}")
        for line in g["paths"]:
            print(f"  {line}")

        a = agentic.answer(query)
        print("\n--- Agentic RAG (planner decides tools at query time) ---")
        for line in a["trace"]:
            print(f"  {line}")
        print("  gathered context:")
        for doc in a["retrieved"]:
            print(f"    - {doc}")

    banner("TAKEAWAY", "-")
    print("Single-hop factual lookups      -> standard RAG")
    print("Multi-hop relationship queries  -> Graph RAG")
    print("Dynamic multi-source tasks      -> Agentic RAG")
    print("\nNote how, for the multi-hop query, vector RAG retrieves the two")
    print("chunks that share words with the question but misses the middle")
    print("fact linking the payments API to cluster-3 — while graph traversal")
    print("finds the whole chain from the seed entity in one pass.")


if __name__ == "__main__":
    main()
