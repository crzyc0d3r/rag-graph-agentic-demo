"""Pattern 2 — Graph RAG.

At indexing time, entities and relations are extracted from every document
(here with rule-based patterns standing in for an LLM extractor) and stored
as a knowledge graph. At query time the system finds the entities mentioned
in the question and *traverses* their connections, so facts that share no
vocabulary with the query — the middle hops — still get pulled in.
"""

import re
from collections import deque


class GraphRAG:
    def __init__(self, documents: list[str]):
        self.documents = documents
        # adjacency: entity -> list of (relation, other_entity, source_doc)
        self.graph: dict[str, list[tuple[str, str, str]]] = {}
        self.entities: set[str] = set()
        for doc in documents:
            for rel, a, b in self._extract(doc):
                self._add_edge(a, rel, b, doc)

    # -------------------------- indexing --------------------------- #
    @staticmethod
    def _extract(doc: str) -> list[tuple[str, str, str]]:
        """Rule-based stand-in for LLM entity/relation extraction."""
        text = doc.strip().rstrip(".").lower()
        triples = []
        m = re.match(r"(?:the )?(.+?) uses (?:the )?(.+?) to ", text)
        if m:
            triples.append(("uses", m.group(1), m.group(2)))
        m = re.match(r"(?:the )?(.+?) runs on (cluster-\d+)", text)
        if m:
            triples.append(("runs on", m.group(1), m.group(2)))
        m = re.match(r"(cluster-\d+) is scheduled for maintenance (.+)", text)
        if m:
            triples.append(("has maintenance", m.group(1), m.group(2)))
        return triples

    def _add_edge(self, a: str, rel: str, b: str, doc: str) -> None:
        self.entities.update([a, b])
        self.graph.setdefault(a, []).append((rel, b, doc))
        self.graph.setdefault(b, []).append((f"inverse:{rel}", a, doc))

    # -------------------------- querying --------------------------- #
    def _seed_entities(self, query: str) -> list[str]:
        q = query.lower()
        return [e for e in self.entities if e in q]

    def traverse(self, start: str, max_depth: int = 4) -> list[tuple[str, str, str, str]]:
        """BFS from a seed entity; returns (from, relation, to, source_doc)."""
        seen = {start}
        frontier = deque([(start, 0)])
        edges = []
        while frontier:
            node, depth = frontier.popleft()
            if depth >= max_depth:
                continue
            for rel, other, doc in self.graph.get(node, []):
                if rel.startswith("inverse:"):
                    continue  # walk forward edges only, for readable paths
                edges.append((node, rel, other, doc))
                if other not in seen:
                    seen.add(other)
                    frontier.append((other, depth + 1))
        return edges

    def answer(self, query: str) -> dict:
        seeds = self._seed_entities(query)
        retrieved_docs: list[str] = []
        path_lines: list[str] = []
        for seed in seeds:
            for a, rel, b, doc in self.traverse(seed):
                line = f"{a} --{rel}--> {b}"
                if line not in path_lines:
                    path_lines.append(line)
                if doc not in retrieved_docs:
                    retrieved_docs.append(doc)
        answer = (" ".join(retrieved_docs)
                  if retrieved_docs else "No graph path found.")
        return {
            "pattern": "Graph RAG",
            "seeds": seeds,
            "paths": path_lines,
            "retrieved": retrieved_docs,
            "answer": answer,
        }
