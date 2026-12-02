import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os


# ============================================================
# LESSON 32: SAVING AND LOADING EMBEDDINGS
# ============================================================

torch.manual_seed(42)

MODEL_FILE = "embedding_model.pth"
VOCAB_FILE = "embedding_vocabulary.json"


# ============================================================
# 1. SAMPLE DATASET
# ============================================================

sentences = [
    "I love artificial intelligence",
    "I enjoy artificial intelligence",
    "I love playing cricket",
    "Artificial intelligence is interesting",
    "Machine learning is powerful"
]


# ============================================================
# 2. BUILD VOCABULARY
# ============================================================

vocabulary = {"<UNK>": 0}

for sentence in sentences:
    for word in sentence.lower().split():

        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)


print("=" * 65)
print("VOCABULARY")
print("=" * 65)

print(vocabulary)

print("Vocabulary size:", len(vocabulary))


# ============================================================
# 3. CREATE EMBEDDING MODEL
# ============================================================

embedding_dimension = 8


class EmbeddingModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

    def forward(self, token_ids):

        return self.embedding(token_ids)


model = EmbeddingModel(
    vocab_size=len(vocabulary),
    embedding_dim=embedding_dimension
)


print("\n" + "=" * 65)
print("MODEL CREATED")
print("=" * 65)

print(model)


# ============================================================
# 4. GENERATE SENTENCE EMBEDDING
# ============================================================

def create_sentence_embedding(sentence, model, vocabulary):

    tokens = sentence.lower().split()

    token_ids = [
        vocabulary.get(word, vocabulary["<UNK>"])
        for word in tokens
    ]

    token_ids = torch.tensor(token_ids)

    with torch.no_grad():

        token_vectors = model(token_ids)

        sentence_vector = torch.mean(
            token_vectors,
            dim=0
        )

    return sentence_vector


test_sentence = "I love artificial intelligence"

original_embedding = create_sentence_embedding(
    test_sentence,
    model,
    vocabulary
)


print("\n" + "=" * 65)
print("ORIGINAL SENTENCE EMBEDDING")
print("=" * 65)

print("Sentence:", test_sentence)
print("Embedding:", original_embedding.tolist())
print("Shape:", original_embedding.shape)


# ============================================================
# 5. SAVE MODEL PARAMETERS
# ============================================================

torch.save(
    model.state_dict(),
    MODEL_FILE
)


# ============================================================
# 6. SAVE VOCABULARY
# ============================================================

with open(VOCAB_FILE, "w", encoding="utf-8") as file:

    json.dump(
        vocabulary,
        file,
        indent=4
    )


print("\n" + "=" * 65)
print("MODEL AND VOCABULARY SAVED")
print("=" * 65)

print("Model file:", MODEL_FILE)
print("Vocabulary file:", VOCAB_FILE)


# ============================================================
# 7. CREATE A NEW MODEL
# ============================================================

loaded_model = EmbeddingModel(
    vocab_size=len(vocabulary),
    embedding_dim=embedding_dimension
)


# ============================================================
# 8. LOAD SAVED MODEL PARAMETERS
# ============================================================

state_dict = torch.load(
    MODEL_FILE,
    map_location="cpu",
    weights_only=True
)

loaded_model.load_state_dict(state_dict)

loaded_model.eval()


# ============================================================
# 9. LOAD SAVED VOCABULARY
# ============================================================

with open(VOCAB_FILE, "r", encoding="utf-8") as file:

    loaded_vocabulary = json.load(file)


print("\n" + "=" * 65)
print("MODEL AND VOCABULARY LOADED")
print("=" * 65)

print("Loaded vocabulary size:", len(loaded_vocabulary))


# ============================================================
# 10. GENERATE EMBEDDING USING LOADED MODEL
# ============================================================

loaded_embedding = create_sentence_embedding(
    test_sentence,
    loaded_model,
    loaded_vocabulary
)


print("\n" + "=" * 65)
print("LOADED SENTENCE EMBEDDING")
print("=" * 65)

print("Sentence:", test_sentence)
print("Embedding:", loaded_embedding.tolist())


# ============================================================
# 11. VERIFY BOTH EMBEDDINGS
# ============================================================

are_identical = torch.allclose(
    original_embedding,
    loaded_embedding
)

print("\n" + "=" * 65)
print("VERIFICATION")
print("=" * 65)

print("Original embedding:", original_embedding.tolist())
print("Loaded embedding:", loaded_embedding.tolist())

print("Are embeddings identical?", are_identical)

if are_identical:
    print("SUCCESS: Model was saved and loaded correctly.")
else:
    print("ERROR: Embeddings are different.")


# ============================================================
# 12. VERIFY FILES EXIST
# ============================================================

print("\n" + "=" * 65)
print("SAVED FILES")
print("=" * 65)

print("Model exists:", os.path.exists(MODEL_FILE))
print("Vocabulary exists:", os.path.exists(VOCAB_FILE))