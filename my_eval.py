import chromadb

# Setting up a ChromaDB collection with 15 documents

client = chromadb.PersistentClient(path="./search_db")

knowledge_base = client.get_or_create_collection(
    name="knowledge_base",
    metadata={"description": "A collection of documents for search evaluation.", "hnsw:space": "cosine"}
)

# Adding documents to the collection
documents = [
    "SQL JOINs combine rows from multiple tables based on a related column, while GROUP BY aggregates rows and HAVING filters those aggregates.",
    "SQLAlchemy ORM maps Python classes to database tables, letting you perform CRUD operations through objects instead of raw SQL.",
    "Relationships in SQLAlchemy, like one-to-many between students and enrollments, are defined with relationship() and foreign keys.",
    "Subqueries allow a query result to be used inside another query, useful for filtering against computed values.",
    "FastAPI builds REST APIs with automatic validation through Pydantic models and generates interactive docs at /docs.",
    "JWT authentication issues a signed token at login, which the client attaches to the Authorization header on protected requests.",
    "IDOR ownership checks verify that the authenticated user owns the resource they are trying to access or modify.",
    "Rate limiting with slowapi restricts how many requests a client can make, returning a 429 status when the limit is exceeded.",
    "The requests library consumes external APIs like PokeAPI, handling status codes, query parameters, and JSON responses.",
    "Streamlit re-runs the entire script on every widget interaction, so session state is needed to persist data across re-runs.",
    "A Streamlit frontend connects to a FastAPI backend by sending HTTP requests and storing the JWT token in session state.",
    "The Fetch API with async/await retrieves data from an endpoint in JavaScript, and DOM manipulation renders it on the page.",
    "CORS middleware must be configured on the backend so a frontend running on a different origin can make requests to it.",
    "Embeddings convert text into numerical vectors so semantic similarity between texts can be measured with cosine similarity.",
    "Chunking splits a document into smaller pieces before embedding; strategy choice like fixed-size versus paragraph affects search quality.",
]


# Adding metadata for each document
metadatas = [
    {"module": "3", "topic": "database"},
    {"module": "3", "topic": "database"},
    {"module": "3", "topic": "database"},
    {"module": "3", "topic": "database"},
    {"module": "5", "topic": "api"},
    {"module": "5", "topic": "api"},
    {"module": "5", "topic": "api"},
    {"module": "5", "topic": "api"},
    {"module": "5", "topic": "api"},
    {"module": "6", "topic": "frontend"},
    {"module": "6", "topic": "frontend"},
    {"module": "6", "topic": "frontend"},
    {"module": "6", "topic": "frontend"},
    {"module": "7", "topic": "ai"},
    {"module": "7", "topic": "ai"},
]


# Adding unique IDs for each document
ids = [f"doc_{i}" for i in range(len(documents))]


# Adding it all to the collection
knowledge_base.upsert(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)


# Evaluation Set
eval_set = [
    {
        "query": "How do I combine data from two tables?",
        "expected_ids": ["doc_0", "doc_3"]
    },
    {
        "query": "How does login with tokens work?",
        "expected_ids": ["doc_5", "doc_10"]
    },
    {
        "query": "How do I protect my API from abuse and unauthorized access?",
        "expected_ids": ["doc_6", "doc_7"]
    },
    {
        "query": "Why does my Streamlit app lose data when I click a button?",
        "expected_ids": ["doc_9", "doc_10"]
    },
    {
        "query": "How do I measure how similar two texts are?",
        "expected_ids": ["doc_13", "doc_14"]
    },
    {
        "query": "How do I call an external API from JavaScript and show the result?",
        "expected_ids": ["doc_11", "doc_12"]
    },
    {
        "query": "How do I map Python classes to database tables?",
        "expected_ids": ["doc_1", "doc_2"]
    },
]

def search(query, top_k=3, threshold=0.7):
    """
    Search the ChromaDB collection. Returns (doc_id, distance) pairs
    where distance <= threshold (lower = more similar).
    """
    res = knowledge_base.query(query_texts=[query], n_results=top_k)

    results = []
    for doc_id, dist in zip(res["ids"][0], res["distances"][0]):
        if dist <= threshold:
            results.append((doc_id, dist))

    return results

def evaluate(eval_set, top_k=3, threshold=0.7):
    """
    Evaluate each test query against the collection.
    Computes precision and recall per query plus averages, and displays results.
    """
    total_precision = 0
    total_recall = 0

    print(f"\n=== Evaluation at threshold={threshold}, n_results={top_k} ===")

    for i, item in enumerate(eval_set, start=1):
        query = item["query"]
        expected_ids = set(item["expected_ids"])
        results = search(query, top_k, threshold)
        returned_ids = set([doc_id for doc_id, _ in results])

        true_positives = returned_ids & expected_ids
        precision = len(true_positives) / len(returned_ids) if returned_ids else 0
        recall = len(true_positives) / len(expected_ids) if expected_ids else 0

        total_precision += precision
        total_recall += recall

        print(f"Query {i}: P={precision:.1%} R={recall:.1%}")

    avg_precision = total_precision / len(eval_set)
    avg_recall = total_recall / len(eval_set)

    print(f"AVERAGE: P={avg_precision:.1%} R={avg_recall:.1%}")

    return avg_precision, avg_recall


# Running Evaluation at 3 different settings
print("\n" + "═" * 60)
print("Running evaluation at different settings...")
print("=" * 60)

settings = [
    {"top_k": 3, "threshold": 0.5},   # strict threshold
    {"top_k": 3, "threshold": 0.7},   # baseline
    {"top_k": 5, "threshold": 0.7},   # more results
]

for s in settings:
    evaluate(eval_set, **s)

analysis = """
What worked well: 4 of 7 queries hit 100% precision and recall at threshold
0.7 — including "Streamlit lose data when I click a button", which matched
doc_9 purely semantically.

What failed: "protect my API from abuse and unauthorized access" scored 0%
at every setting. It retrieved doc_8 (requests library) instead of
doc_6/doc_7. Also, doc_3 and doc_14 were never retrieved for
their queries.

Improvements: reword the failed query with concrete terms ("rate limiting",
"ownership checks") or split it in two; remove the abstract doc_3 and
doc_14 labels; keep threshold around 0.7.

Settings: threshold 0.5 -> 0.7 lifted recall 35.7% -> 71.4%; top_k 3 -> 5
changed nothing, so the threshold is the binding constraint based on this test.
"""

print(f"\nAnalysis: {analysis}")