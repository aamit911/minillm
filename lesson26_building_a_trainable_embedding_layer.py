import torch
import torch.nn as nn

# ============================================================
# LESSON 26: BUILDING A TRAINABLE EMBEDDING LAYER
# ============================================================

print("=" * 65)
print("LESSON 26: BUILDING A TRAINABLE EMBEDDING LAYER")
print("=" * 65)

# ------------------------------------------------------------
# STEP 1: DEFINE THE VOCABULARY
# ------------------------------------------------------------

vocabulary = {
    "cat": 0,
    "dog": 1,
    "car": 2,
    "runs": 3
}

vocab_size = len(vocabulary)
embedding_dim = 4

print("\nSTEP 1: VOCABULARY")
print("-" * 65)

for word, token_id in vocabulary.items():
    print(f"Word: {word:5} | Token ID: {token_id}")

print(f"\nVocabulary size: {vocab_size}")
print(f"Embedding dimensions: {embedding_dim}")


# ------------------------------------------------------------
# STEP 2: CREATE THE EMBEDDING LAYER
# ------------------------------------------------------------

embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)

print("\nSTEP 2: EMBEDDING MATRIX")
print("-" * 65)

print("Embedding matrix:")
print(embedding_layer.weight.detach())

print("\nMatrix shape:")
print(tuple(embedding_layer.weight.shape))


# ------------------------------------------------------------
# STEP 3: CONVERT TOKEN IDS INTO VECTORS
# ------------------------------------------------------------

print("\nSTEP 3: TOKEN IDS TO VECTORS")
print("-" * 65)

words = ["cat", "dog", "car", "runs"]

token_ids = torch.tensor(
    [vocabulary[word] for word in words],
    dtype=torch.long
)

vectors = embedding_layer(token_ids)

for word, token_id, vector in zip(words, token_ids, vectors):
    print(f"\nWord: {word}")
    print(f"Token ID: {token_id.item()}")
    print(f"Vector: {vector.detach().tolist()}")
    print(f"Vector dimensions: {vector.numel()}")


# ------------------------------------------------------------
# STEP 4: CHECK THE OUTPUT SHAPE
# ------------------------------------------------------------

print("\nSTEP 4: OUTPUT SHAPE")
print("-" * 65)

print(f"Input shape:  {tuple(token_ids.shape)}")
print(f"Output shape: {tuple(vectors.shape)}")

print("\nExplanation:")
print("4 token IDs were supplied.")
print("Each token produces a vector of 4 numbers.")
print("Therefore, the output shape is (4, 4).")


# ------------------------------------------------------------
# STEP 5: CHECK WHETHER THE EMBEDDINGS ARE TRAINABLE
# ------------------------------------------------------------

print("\nSTEP 5: TRAINABLE PARAMETERS")
print("-" * 65)

print("Requires gradients:", embedding_layer.weight.requires_grad)

print("\nTrainable embedding parameters:")
print(embedding_layer.weight.numel())

print("\nExplanation:")
print("The embedding matrix contains 4 rows and 4 columns.")
print("Each row represents one vocabulary item.")
print("Each column is one embedding dimension.")
print("All 16 values are trainable parameters.")


# ------------------------------------------------------------
# STEP 6: VERIFY THAT REPEATED IDS GIVE THE SAME VECTOR
# ------------------------------------------------------------

print("\nSTEP 6: REPEATED TOKEN")
print("-" * 65)

cat_id = torch.tensor(vocabulary["cat"], dtype=torch.long)

cat_vector_1 = embedding_layer(cat_id)
cat_vector_2 = embedding_layer(cat_id)

print("First cat vector:")
print(cat_vector_1.detach())

print("\nSecond cat vector:")
print(cat_vector_2.detach())

print("\nAre the vectors equal?",
      torch.equal(cat_vector_1, cat_vector_2))


# ------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("LESSON 26 SUMMARY")
print("=" * 65)

print("""
1. A vocabulary maps tokens to integer IDs.
2. nn.Embedding maps IDs to numerical vectors.
3. The embedding matrix contains trainable parameters.
4. Each vocabulary item has its own embedding vector.
5. Repeated token IDs return the same vector unless the
   model parameters change.
6. The vectors are randomly initialized at this stage.

IMPORTANT:
We have created a trainable embedding layer, but we have NOT
trained it to understand semantic relationships.
""")

print("=" * 65)
print("LESSON 26 COMPLETE")
print("=" * 65)