import json
import os
import time
import numpy as np

from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_FILE = "document_dataset.json"
EMBEDDINGS_FILE = "document_embeddings.npz"
METADATA_FILE = "embedding_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

K = 3


# --------------------------------------------------
# 2. Evaluation dataset
# --------------------------------------------------

evaluation_dataset = [

    {
        "query": "I cannot remember my login password.",
        "relevant_documents": ["DOC001"]
    },

    {
        "query": "My order is taking longer than expected.",
        "relevant_documents": ["DOC003"]
    },

    {
        "query": "How can I track my package?",
        "relevant_documents": ["DOC002"]
    }

]


# --------------------------------------------------
# 3. Check required files
# --------------------------------------------------

print("\nSTEP 1: Checking required files")

required_files = [
    DATASET_FILE,
    EMBEDDINGS_FILE,
    METADATA_FILE
]

for filename in required_files:

    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Required file not found: {filename}"
        )

print("All required files found.")


# --------------------------------------------------
# 4. Load document dataset
# --------------------------------------------------

print("\nSTEP 2: Loading documents")

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

document_lookup = {
    str(document["id"]): document
    for document in documents
}


# --------------------------------------------------
# 5. Load stored embeddings
# --------------------------------------------------

print("\nSTEP 3: Loading document embeddings")

saved_data = np.load(EMBEDDINGS_FILE)

document_embeddings = saved_data["embeddings"]
document_ids = saved_data["document_ids"]

print("Embedding shape:", document_embeddings.shape)


# --------------------------------------------------
# 6. Validate model configuration
# --------------------------------------------------

print("\nSTEP 4: Validating model configuration")

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

if metadata["model_name"] != MODEL_NAME:
    raise ValueError("Embedding model mismatch.")

if len(document_ids) != len(document_embeddings):
    raise ValueError("Embedding and ID count mismatch.")

if set(map(str, document_ids)) != set(document_lookup):
    raise ValueError("Dataset and embedding IDs do not match.")

for test_case in evaluation_dataset:

    for doc_id in test_case["relevant_documents"]:

        if doc_id not in document_lookup:
            raise ValueError(
                f"Ground-truth document not found: {doc_id}"
            )

print("Evaluation dataset validated.")


# --------------------------------------------------
# 7. Load embedding model
# --------------------------------------------------

print("\nSTEP 5: Loading embedding model")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded successfully.")


# --------------------------------------------------
# 8. Define retrieval function
# --------------------------------------------------

def retrieve_documents(query, top_k=K):

    start_time = time.perf_counter()

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarity_scores = np.dot(
        document_embeddings,
        query_embedding
    )

    ranked_indices = np.argsort(
        similarity_scores
    )[::-1]

    top_indices = ranked_indices[:top_k]

    retrieved_ids = [
        str(document_ids[index])
        for index in top_indices
    ]

    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    return retrieved_ids, latency_ms


# --------------------------------------------------
# 9. Evaluation metric functions
# --------------------------------------------------

def precision_at_k(retrieved, relevant, k):

    retrieved_top_k = retrieved[:k]

    relevant_count = sum(
        1 for doc_id in retrieved_top_k
        if doc_id in relevant
    )

    return relevant_count / k


def recall_at_k(retrieved, relevant, k):

    retrieved_top_k = retrieved[:k]

    relevant_count = sum(
        1 for doc_id in retrieved_top_k
        if doc_id in relevant
    )

    return relevant_count / len(relevant)


def reciprocal_rank(retrieved, relevant):

    for rank, doc_id in enumerate(retrieved, start=1):

        if doc_id in relevant:
            return 1 / rank

    return 0.0


# --------------------------------------------------
# 10. Evaluate all queries
# --------------------------------------------------

print("\nSTEP 6: Evaluating search quality")

precision_scores = []
recall_scores = []
reciprocal_ranks = []
latency_scores = []

for index, test_case in enumerate(
    evaluation_dataset,
    start=1
):

    query = test_case["query"]

    relevant_documents = set(
        test_case["relevant_documents"]
    )

    retrieved_documents, latency = retrieve_documents(
        query,
        K
    )

    precision = precision_at_k(
        retrieved_documents,
        relevant_documents,
        K
    )

    recall = recall_at_k(
        retrieved_documents,
        relevant_documents,
        K
    )

    rr = reciprocal_rank(
        retrieved_documents,
        relevant_documents
    )

    precision_scores.append(precision)
    recall_scores.append(recall)
    reciprocal_ranks.append(rr)
    latency_scores.append(latency)

    print("\n" + "=" * 55)

    print(f"Query {index}: {query}")

    print("Expected relevant documents:",
          sorted(relevant_documents))

    print("Retrieved documents:",
          retrieved_documents)

    print(f"Precision@{K}: {precision:.4f}")

    print(f"Recall@{K}: {recall:.4f}")

    print(f"Reciprocal Rank: {rr:.4f}")

    print(f"Search Latency: {latency:.2f} ms")


# --------------------------------------------------
# 11. Calculate overall metrics
# --------------------------------------------------

mean_precision = np.mean(precision_scores)

mean_recall = np.mean(recall_scores)

mrr = np.mean(reciprocal_ranks)

average_latency = np.mean(latency_scores)


# --------------------------------------------------
# 12. Display final evaluation report
# --------------------------------------------------

print("\n" + "=" * 55)

print("SEMANTIC SEARCH EVALUATION REPORT")

print("=" * 55)

print(f"Number of evaluation queries: {len(evaluation_dataset)}")

print(f"Precision@{K}: {mean_precision:.4f}")

print(f"Recall@{K}: {mean_recall:.4f}")

print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")

print(f"Average Search Latency: {average_latency:.2f} ms")

print("\nEVALUATION COMPLETED")