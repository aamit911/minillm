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

TOP_K = 3

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. Check required files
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

    print(f"Found: {filename}")


# --------------------------------------------------
# 3. Load document dataset
# --------------------------------------------------

print("\nSTEP 2: Loading document dataset")

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

print(f"Documents loaded: {len(documents)}")


# --------------------------------------------------
# 4. Load stored embeddings
# --------------------------------------------------

print("\nSTEP 3: Loading document embeddings")

saved_data = np.load(EMBEDDINGS_FILE)

document_embeddings = saved_data["embeddings"]
document_ids = saved_data["document_ids"]

print("Embedding matrix shape:", document_embeddings.shape)

print("Number of document IDs:", len(document_ids))


# --------------------------------------------------
# 5. Verify model configuration
# --------------------------------------------------

print("\nSTEP 4: Checking embedding model")

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

stored_model_name = metadata["model_name"]

if stored_model_name != MODEL_NAME:
    raise ValueError(
        "Model mismatch between stored embeddings and query model."
    )

print("Embedding model:", stored_model_name)


# --------------------------------------------------
# 6. Load pretrained embedding model
# --------------------------------------------------

print("\nSTEP 5: Loading pretrained model")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded successfully")


# --------------------------------------------------
# 7. Accept customer query
# --------------------------------------------------

print("\nSTEP 6: Enter customer query")

query = input("\nEnter your search query: ").strip()

if not query:
    raise ValueError("Search query cannot be empty.")


# --------------------------------------------------
# 8. Convert query into embedding
# --------------------------------------------------

print("\nSTEP 7: Generating query embedding")

query_embedding = model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Query embedding shape:", query_embedding.shape)


# --------------------------------------------------
# 9. Calculate cosine similarity
# --------------------------------------------------

print("\nSTEP 8: Calculating similarity scores")

similarity_scores = np.dot(
    document_embeddings,
    query_embedding
)

print("Similarity calculations completed")

print("Number of scores:", len(similarity_scores))


# --------------------------------------------------
# 10. Rank documents
# --------------------------------------------------

print("\nSTEP 9: Ranking documents")

ranked_indices = np.argsort(similarity_scores)[::-1]

top_k = min(TOP_K, len(documents))

top_indices = ranked_indices[:top_k]


# --------------------------------------------------
# 11. Create document lookup
# --------------------------------------------------

document_lookup = {
    str(document["id"]): document
    for document in documents
}


# --------------------------------------------------
# 12. Retrieve and display results
# --------------------------------------------------

print("\nSTEP 10: Retrieving top documents")

print("\nCUSTOMER QUERY:")
print(query)

print("\nTOP MATCHING DOCUMENTS")

for rank, index in enumerate(top_indices, start=1):

    document_id = str(document_ids[index])

    if document_id not in document_lookup:
        raise ValueError(
            f"Document ID not found in dataset: {document_id}"
        )

    document = document_lookup[document_id]

    score = similarity_scores[index]

    print("\n" + "=" * 55)

    print(f"Rank: {rank}")
    print(f"Document ID: {document['id']}")
    print(f"Title: {document['title']}")
    print(f"Category: {document['category']}")
    print(f"Similarity Score: {score:.4f}")

    print("\nDocument Content:")
    print(document["content"])


print("\n" + "=" * 55)

print("\nLESSON 36 EXECUTION COMPLETED")