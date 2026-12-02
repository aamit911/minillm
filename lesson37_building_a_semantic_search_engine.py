import json
import os
import numpy as np

from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_FILE = "document_dataset.json"
EMBEDDINGS_FILE = "document_embeddings.npz"
METADATA_FILE = "embedding_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_TOP_K = 3


# --------------------------------------------------
# 2. Load and validate required files
# --------------------------------------------------

print("\nINITIALIZING SEMANTIC SEARCH ENGINE")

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


# --------------------------------------------------
# 3. Load document dataset
# --------------------------------------------------

print("\nLoading document dataset...")

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

document_lookup = {
    str(document["id"]): document
    for document in documents
}


# --------------------------------------------------
# 4. Load stored embeddings
# --------------------------------------------------

print("Loading document embeddings...")

saved_data = np.load(EMBEDDINGS_FILE)

document_embeddings = saved_data["embeddings"]
document_ids = saved_data["document_ids"]


# --------------------------------------------------
# 5. Load embedding metadata
# --------------------------------------------------

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

if metadata["model_name"] != MODEL_NAME:
    raise ValueError("Embedding model mismatch.")

if document_embeddings.shape[1] != metadata["embedding_dimension"]:
    raise ValueError("Embedding dimension mismatch.")

if len(document_ids) != len(document_embeddings):
    raise ValueError("Document ID and embedding count mismatch.")

if len(document_ids) != len(documents):
    raise ValueError("Document dataset and embedding count mismatch.")

if len(set(document_lookup)) != len(documents):
    raise ValueError("Duplicate document IDs detected.")

for document_id in document_ids:

    if str(document_id) not in document_lookup:
        raise ValueError(
            f"Document not found: {document_id}"
        )

print(f"Documents loaded: {len(documents)}")
print(f"Embedding dimensions: {document_embeddings.shape[1]}")


# --------------------------------------------------
# 6. Load pretrained embedding model
# --------------------------------------------------

print("\nLoading pretrained embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully.")


# --------------------------------------------------
# 7. Define semantic search function
# --------------------------------------------------

def semantic_search(query, top_k=DEFAULT_TOP_K):

    query = query.strip()

    if not query:
        print("Please enter a valid search query.")
        return []

    if top_k < 1:
        print("top_k must be at least 1.")
        return []

    # Generate query embedding

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Calculate cosine similarity

    similarity_scores = np.dot(
        document_embeddings,
        query_embedding
    )

    # Rank documents

    ranked_indices = np.argsort(
        similarity_scores
    )[::-1]

    # Select top K results

    top_indices = ranked_indices[:min(
        top_k,
        len(documents)
    )]

    results = []

    # Retrieve document information

    for index in top_indices:

        document_id = str(document_ids[index])

        document = document_lookup[document_id]

        result = {
            "id": document["id"],
            "title": document["title"],
            "category": document["category"],
            "content": document["content"],
            "similarity": float(similarity_scores[index])
        }

        results.append(result)

    return results


# --------------------------------------------------
# 8. Search interface
# --------------------------------------------------

print("\n" + "=" * 60)

print("SEMANTIC SEARCH ENGINE READY")

print("=" * 60)

print("\nYou can now search customer-support documents.")

print("Type 'exit' to stop the application.")


while True:

    print("\n" + "-" * 60)

    query = input("\nEnter your search query: ").strip()

    if query.lower() in ["exit", "quit"]:
        print("\nClosing semantic search engine.")
        break

    if not query:
        print("Please enter a valid query.")
        continue

    top_k_input = input(
        "How many results do you want? Press Enter for 3: "
    ).strip()

    if not top_k_input:
        top_k = DEFAULT_TOP_K

    else:

        try:
            top_k = int(top_k_input)

            if top_k < 1:
                print("Please enter a positive number.")
                continue

        except ValueError:
            print("Please enter a valid integer.")
            continue

    # Execute semantic search

    results = semantic_search(
        query,
        top_k
    )

    # Display results

    print("\nSEARCH RESULTS")

    if not results:
        print("No results returned.")

    else:

        for rank, result in enumerate(results, start=1):

            print("\n" + "=" * 60)

            print(f"Rank: {rank}")

            print(f"Document ID: {result['id']}")

            print(f"Title: {result['title']}")

            print(f"Category: {result['category']}")

            print(
                f"Similarity: {result['similarity']:.4f}"
            )

            print("\nContent:")

            print(result["content"])


print("\nSEMANTIC SEARCH ENGINE STOPPED.")