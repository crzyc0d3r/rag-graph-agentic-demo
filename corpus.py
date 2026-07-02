"""A mini corpus of internal infrastructure facts.

Each document is a single-sentence fact. The corpus is deliberately built
so that answering some questions requires *connecting* facts that share no
vocabulary with the question — the failure mode that separates plain
vector RAG from Graph RAG.
"""

DOCUMENTS = [
    "The checkout service uses the payments API to process card transactions.",
    "The payments API runs on cluster-3 in the us-east region.",
    "Cluster-3 is scheduled for maintenance on Friday night.",
    "The search service runs on cluster-1.",
    "The recommendations service uses the search service to fetch candidate items.",
    "Cluster-1 was upgraded to a new Kubernetes version last month.",
    "The notifications service uses the message queue to deliver order emails.",
    "The message queue runs on cluster-2.",
    "Cluster-2 is scheduled for maintenance in six weeks.",
    "The billing dashboard uses the payments API to display invoice status.",
    "The checkout service emits an order-created event for every purchase.",
    "On-call escalation for infrastructure incidents goes to the platform team.",
]
