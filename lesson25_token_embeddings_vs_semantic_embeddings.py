import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 65)
print("LESSON 25: TOKEN EMBEDDINGS VS. SEMANTIC EMBEDDINGS")
print("=" * 65)

# --------------------------------------------------
# PART 1: TOKEN EMBEDDINGS
# --------------------------------------------------

print("\nPART 1: TOKEN EMBEDDINGS")
print("-" * 65)

# Imagine our vocabulary contains four tokens.
vocabulary = {
    "cat": 0,
    "dog": 1,
    "car": 2,
    "runs": 3
}

vocab_size = len(vocabulary)
embedding_dim = 4

# Create a token embedding layer.
token_embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)

# Convert token IDs into vectors.
words = ["cat", "dog", "car"]

token_ids = torch.tensor([
    vocabulary[word] for word in words
])

token_vectors = token_embedding(token_ids)

for word, vector in zip(words, token_vectors):
    print(f"\nWord: {word}")
    print(f"Token ID: {vocabulary[word]}")
    print(f"Token embedding: {vector.detach().tolist()}")

print("\nWhat does this demonstrate?")
print("- Each token ID maps to a learned vector.")
print("- These vectors are randomly initialized here.")
print("- We have NOT trained this embedding layer.")
print("- Similar meanings are NOT guaranteed.")


# --------------------------------------------------
# PART 2: SEMANTIC EMBEDDINGS
# --------------------------------------------------

print("\n\nPART 2: SEMANTIC EMBEDDINGS")
print("-" * 65)

# These vectors are manually designed for demonstration.
# They are NOT produced by a trained semantic model.

semantic_vectors = {
    "How can I reset my password?":
        torch.tensor([0.9, 0.8, 0.1, 0.2]),

    "I forgot my password and need a new one.":
        torch.tensor([0.85, 0.75, 0.15, 0.25]),

    "How do I prepare for the CAT exam?":
        torch.tensor([0.1, 0.2, 0.9, 0.8]),
}

query = "How can I reset my password?"

print(f"\nQuery: {query}")

query_vector = semantic_vectors[query]

for sentence, vector in semantic_vectors.items():

    similarity = F.cosine_similarity(
        query_vector.unsqueeze(0),
        vector.unsqueeze(0)
    ).item()

    print(f"\nSentence: {sentence}")
    print(f"Cosine similarity: {similarity:.4f}")

print("\nWhat does this demonstrate?")
print("- Text can be represented using vectors.")
print("- Cosine similarity compares vector directions.")
print("- Similarity can help rank retrieval candidates.")
print("- Our vectors are illustrative, not learned.")


# --------------------------------------------------
# PART 3: KEY DIFFERENCES
# --------------------------------------------------

print("\n\nPART 3: KEY DIFFERENCES")
print("-" * 65)

print("""
TOKEN EMBEDDINGS
1. Map token IDs to vectors.
2. Are commonly used inside language models.
3. Are learned during model training.
4. Do not automatically guarantee semantic similarity.

SEMANTIC EMBEDDINGS
1. Represent text for similarity-based applications.
2. Are trained or designed for useful representations.
3. Can represent words, sentences, or documents.
4. Can support semantic search and retrieval.

IMPORTANT:
Both approaches use vectors. The main difference is their
intended use and how the representations are trained.
""")

print("=" * 65)
print("LESSON 25 COMPLETE")
print("=" * 65)