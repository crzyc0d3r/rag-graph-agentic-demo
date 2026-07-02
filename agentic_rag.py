"""Pattern 3 — Agentic RAG.

There is no fixed retrieval pipeline. An agent inspects the query at run
time, decides which tools to invoke and in what order, checks whether the
gathered context is sufficient, and only then composes an answer.

The "planner" here is a small rule-based policy standing in for an LLM,
so the demo runs fully offline — but the control flow (plan -> act ->
observe -> re-plan) is exactly the agentic-RAG loop.
"""

from graph_rag import GraphRAG
from vector_rag import VectorRAG

RELATIONAL_CUES = ("affected", "impact", "depends", "connected", "downstream",
                   "upstream", "because", "cause", "will")


class AgenticRAG:
    def __init__(self, documents: list[str]):
        self.vector = VectorRAG(documents)
        self.graph = GraphRAG(documents)

    def answer(self, query: str) -> dict:
        trace: list[str] = []
        context: list[str] = []
        q = query.lower()

        mentions_entity = bool(self.graph._seed_entities(query))
        relational = any(cue in q for cue in RELATIONAL_CUES)

        # --- plan ------------------------------------------------------ #
        if mentions_entity and relational:
            trace.append("plan: query is relational and names known entities "
                         "-> call graph_traverse first")
            graph_out = self.graph.answer(query)
            trace.append(f"act: graph_traverse -> {len(graph_out['retrieved'])} "
                         "facts along entity paths")
            context.extend(graph_out["retrieved"])
        else:
            trace.append("plan: query looks like a direct lookup "
                         "-> call vector_search")
            vec_hits = self.vector.retrieve(query, k=3)
            trace.append(f"act: vector_search -> {len(vec_hits)} similar chunks")
            context.extend(doc for _, doc in vec_hits)

        # --- observe & re-plan ------------------------------------------ #
        if len(context) < 2 and mentions_entity:
            trace.append("observe: context still thin -> also call graph_traverse")
            for doc in self.graph.answer(query)["retrieved"]:
                if doc not in context:
                    context.append(doc)
        else:
            trace.append("observe: enough primary context, augmenting with "
                         "one vector pass for supporting detail")
            for _, doc in self.vector.retrieve(query, k=2):
                if doc not in context:
                    context.append(doc)

        trace.append("finish: composing answer from gathered context")
        return {
            "pattern": "Agentic RAG",
            "trace": trace,
            "retrieved": context,
            "answer": " ".join(context) if context else "No context gathered.",
        }
