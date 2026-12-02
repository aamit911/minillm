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


# --------------------------------------------------
# 2. Load document dataset
# --------------------------------------------------

print("\nSTEP 1: Loading document dataset")

if not os.path.exists(DATASET_FILE):
    raise FileNotFoundError(
        f"{DATASET_FILE} not found. "
        "Run Lesson 34 first."
    )

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

if not isinstance(documents, list) or len(documents) == 0:
    raise ValueError("Dataset must be a non-empty list.")

print(f"Documents loaded: {len(documents)}")


# --------------------------------------------------
# 3. Validate document structure
# --------------------------------------------------

print("\nSTEP 2: Validating documents")

required_fields = ["id", "title", "category", "content"]

for document in documents:
    for field in required_fields:
        if field not in document:
            raise ValueError(
                f"Document {document} is missing field: {field}"
            )

        if not str(document[field]).strip():
            raise ValueError(
                f"Document {document['id']} has an empty {field}."
            )

print("Document validation: PASSED")


# --------------------------------------------------
# 4. Prepare text for embedding
# --------------------------------------------------

print("\nSTEP 3: Preparing document text")

document_texts = []

for document in documents:

    text = (
        f"Title: {document['title']}. "
        f"Content: {document['content']}"
    )

    document_texts.append(text)

print(f"Texts prepared: {len(document_texts)}")

print("\nExample text:")
print(document_texts[0])


# --------------------------------------------------
# 5. Load pretrained embedding model
# --------------------------------------------------

print("\nSTEP 4: Loading embedding model")

model = SentenceTransformer(MODEL_NAME)

print(f"Model loaded: {MODEL_NAME}")


# --------------------------------------------------
# 6. Convert documents into embeddings
# --------------------------------------------------

print("\nSTEP 5: Generating document embeddings")

embeddings = model.encode(
    document_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("\nEmbedding generation completed.")

print("Embedding shape:", embeddings.shape)


# --------------------------------------------------
# 7. Inspect embedding dimensions
# --------------------------------------------------

print("\nSTEP 6: Inspecting embeddings")

print("Number of documents:", embeddings.shape[0])
print("Dimensions per document:", embeddings.shape[1])

print("\nFirst document embedding (first 10 values):")
print(embeddings[0][:10])

print("\nFirst embedding vector norm:")
print(np.linalg.norm(embeddings[0]))


# --------------------------------------------------
# 8. Save embeddings and document IDs
# --------------------------------------------------

print("\nSTEP 7: Saving embeddings")

document_ids = np.array(
    [document["id"] for document in documents]
)

np.savez_compressed(
    EMBEDDINGS_FILE,
    embeddings=embeddings,
    document_ids=document_ids
)

metadata = {
    "model_name": MODEL_NAME,
    "number_of_documents": len(documents),
    "embedding_dimension": int(embeddings.shape[1]),
    "normalized": True
}

with open(METADATA_FILE, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print(f"Embeddings saved: {EMBEDDINGS_FILE}")
print(f"Metadata saved: {METADATA_FILE}")


# --------------------------------------------------
# 9. Verify saved embeddings
# --------------------------------------------------

print("\nSTEP 8: Verifying saved embeddings")

saved_data = np.load(EMBEDDINGS_FILE)

saved_embeddings = saved_data["embeddings"]
saved_document_ids = saved_data["document_ids"]

print("Saved embedding shape:", saved_embeddings.shape)

print(
    "Embedding verification:",
    np.allclose(embeddings, saved_embeddings)
)

print(
    "Document ID verification:",
    np.array_equal(document_ids, saved_document_ids)
)

print(
    "Metadata file exists:",
    os.path.exists(METADATA_FILE)
)

print("\nLESSON 35 EXECUTION COMPLETED")