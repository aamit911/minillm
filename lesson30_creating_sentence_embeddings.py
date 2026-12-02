# Lesson 30: Creating Sentence Embeddings
#
# Objective:
# Convert an entire sentence into a single numerical vector.
#
# We will:
# 1. Tokenize sentences.
# 2. Create token embeddings.
# 3. Apply mean pooling.
# 4. Generate sentence embeddings.
# 5. Compare sentence embeddings using cosine similarity.
#
# Important:
# This is an educational implementation.
# The token embeddings are randomly initialized.
# They are NOT trained semantic embeddings.

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# 1. Define sentences
# --------------------------------------------------

sentences = [
    "I love artificial intelligence",
    "I enjoy artificial intelligence",
    "I love playing cricket",
    "Artificial intelligence is interesting",
]


# --------------------------------------------------
# 2. Create a simple vocabulary
# --------------------------------------------------

vocabulary = {
    "<UNK>": 0
}

for sentence in sentences:

    for word in sentence.lower().split():

        if word not in vocabulary:

            vocabulary[word] = len(vocabulary)


print("=" * 65)
print("VOCABULARY")
print("=" * 65)

print(vocabulary)


# --------------------------------------------------
# 3. Convert sentences into token IDs
# --------------------------------------------------

def tokenize_sentence(sentence):

    words = sentence.lower().split()

    token_ids = []

    for word in words:

        token_id = vocabulary.get(word, 0)

        token_ids.append(token_id)

    return torch.tensor(token_ids, dtype=torch.long)


print("\n" + "=" * 65)
print("TOKENIZATION")
print("=" * 65)

for sentence in sentences:

    token_ids = tokenize_sentence(sentence)

    print("\nSentence:", sentence)

    print("Token IDs:", token_ids.tolist())


# --------------------------------------------------
# 4. Create an embedding layer
# --------------------------------------------------

vocab_size = len(vocabulary)

embedding_dimension = 8

embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dimension
)


print("\n" + "=" * 65)
print("EMBEDDING LAYER")
print("=" * 65)

print("Vocabulary size:", vocab_size)

print("Embedding dimension:", embedding_dimension)

print(
    "Embedding matrix shape:",
    embedding_layer.weight.shape
)


# --------------------------------------------------
# 5. Create sentence embeddings using mean pooling
# --------------------------------------------------

def create_sentence_embedding(sentence):

    token_ids = tokenize_sentence(sentence)

    # Convert token IDs into embedding vectors

    token_vectors = embedding_layer(token_ids)

    # Average all token vectors

    sentence_vector = torch.mean(
        token_vectors,
        dim=0
    )

    return sentence_vector


print("\n" + "=" * 65)
print("SENTENCE EMBEDDINGS")
print("=" * 65)

sentence_embeddings = []

for sentence in sentences:

    sentence_vector = create_sentence_embedding(sentence)

    sentence_embeddings.append(sentence_vector)

    print("\nSentence:", sentence)

    print("Sentence embedding:")

    print(sentence_vector.detach().tolist())

    print("Vector shape:", sentence_vector.shape)


# --------------------------------------------------
# 6. Compare sentence embeddings
# --------------------------------------------------

print("\n" + "=" * 65)
print("SENTENCE SIMILARITY")
print("=" * 65)

for i in range(len(sentences)):

    for j in range(i + 1, len(sentences)):

        similarity = F.cosine_similarity(
            sentence_embeddings[i].unsqueeze(0),
            sentence_embeddings[j].unsqueeze(0)
        ).item()

        print(
            f"\nSentence {i + 1} vs Sentence {j + 1}"
        )

        print(f"Similarity: {similarity:.4f}")

        print(sentences[i])

        print(sentences[j])


# --------------------------------------------------
# 7. Important observations
# --------------------------------------------------

print("\n" + "=" * 65)
print("KEY LEARNINGS")
print("=" * 65)

print("1. A sentence contains multiple tokens.")

print("2. Each token has an embedding vector.")

print("3. Mean pooling combines token vectors.")

print("4. The result is one sentence-level vector.")

print(
    "5. Random token embeddings do not guarantee "
    "meaningful semantic similarity."
)