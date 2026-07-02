# rag-graph-agentic-demo

An offline, dependency-light comparison of the three dominant RAG
architectures — **standard (vector) RAG**, **Graph RAG**, and **Agentic
RAG** — on one shared mini-corpus of infrastructure facts. No LLM or API
key required: the point is to make the *retrieval* differences observable.

## The core idea

The three patterns are not maturity levels; they solve different query types:

| Query type | Best fit | Why |
|------------|----------|-----|
| Single-hop factual lookup | standard RAG | cosine similarity finds the one relevant chunk |
| Multi-hop relationship query | Graph RAG | traversal follows entity links that similarity search cannot see |
| Dynamic multi-source task | Agentic RAG | a planner picks tools and iterates at query time |

The corpus is engineered to expose the classic multi-hop failure. It
contains, among others:

1. "The checkout service uses the payments API …"
2. "The payments API runs on cluster-3 …"
3. "Cluster-3 is scheduled for maintenance on Friday night."

Ask *"Will the checkout service be affected by Friday's maintenance?"* and
vector search retrieves facts 1 and 3 (they share words with the query) but
misses fact 2 — the bridge — because it mentions neither "checkout" nor
"maintenance" and sits far from the query in embedding space. The knowledge
graph stores those same facts as linked entities, so a single traversal
from the seed entity recovers the whole chain.

## Code map

| File | Responsibility |
|------|----------------|
| `corpus.py` | 12 single-sentence infrastructure facts, engineered to include a multi-hop chain |
| `vector_rag.py` | `VectorRAG` — TF-IDF embeddings + cosine-similarity top-k retrieval |
| `graph_rag.py` | `GraphRAG` — rule-based entity/relation extraction (LLM stand-in), knowledge graph, BFS traversal from seed entities |
| `agentic_rag.py` | `AgenticRAG` — rule-based planner (LLM stand-in) that picks tools at query time, observes, re-plans, and composes context |
| `main.py` | Runs three representative queries through all three patterns and prints the side-by-side comparison |

## Architecture

```mermaid
flowchart TD
    Q[Query] --> V[Vector RAG]
    Q --> G[Graph RAG]
    Q --> A[Agentic RAG]

    subgraph V1 [vector path]
        V --> TF[TF-IDF cosine top-k] --> C1[retrieved chunks]
    end

    subgraph G1 [graph path]
        G --> SE[find seed entities] --> BFS[BFS traversal] --> C2[facts along paths]
    end

    subgraph A1 [agentic path]
        A --> PL[planner: which tool?]
        PL -->|relational query| BFS
        PL -->|direct lookup| TF
        PL --> OB[observe: enough context?] --> PL
        OB --> C3[gathered context]
    end

    KG[(knowledge graph<br/>built at indexing)] --- BFS
    DOCS[(corpus.py)] --- TF
    DOCS -->|entity/relation extraction| KG
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

The output shows, per query: the chunks vector search scored highest, the
entity paths graph traversal walked, and the agent's plan/act/observe trace.

## Caveats (on purpose)

- Entity extraction and the agent's planner are rule-based stand-ins for
  LLM calls, so the demo is deterministic and offline. In production you
  would swap them for an LLM extractor (as in
  [Microsoft GraphRAG](https://github.com/microsoft/graphrag)) and an LLM
  planner (as in agent frameworks like
  [LangGraph](https://github.com/langchain-ai/langgraph) or
  [CrewAI](https://github.com/crewAIInc/crewAI)).
- TF-IDF stands in for dense embeddings; the vocabulary-gap failure it
  exhibits is the same one dense retrievers show on harder corpora.
