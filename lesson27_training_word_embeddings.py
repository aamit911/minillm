import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# ============================================================
# LESSON 27: TRAINING WORD EMBEDDINGS
# ============================================================

torch.manual_seed(42)

print("=" * 65)
print("LESSON 27: TRAINING WORD EMBEDDINGS")
print("=" * 65)

# ------------------------------------------------------------
# STEP 1: DEFINE THE VOCABULARY AND TRAINING DATA
# ------------------------------------------------------------

vocabulary = {
    "cat": 0,
    "dog": 1,
    "kitten": 2,
    "car": 3,
    "truck": 4,
    "bus": 5
}

# Category 0 = Animal
# Category 1 = Vehicle

training_words = [
    "cat",
    "dog",
    "kitten",
    "car",
    "truck",
    "bus"
]

training_labels = [
    0,  # cat -> Animal
    0,  # dog -> Animal
    0,  # kitten -> Animal
    1,  # car -> Vehicle
    1,  # truck -> Vehicle
    1   # bus -> Vehicle
]

word_ids = torch.tensor(
    [vocabulary[word] for word in training_words],
    dtype=torch.long
)

labels = torch.tensor(
    training_labels,
    dtype=torch.long
)

print("\nSTEP 1: TRAINING DATA")
print("-" * 65)

for word, label in zip(training_words, training_labels):
    category = "Animal" if label == 0 else "Vehicle"
    print(f"{word:10} -> {category}")

# ------------------------------------------------------------
# STEP 2: DEFINE THE MODEL
# ------------------------------------------------------------

class WordEmbeddingClassifier(nn.Module):

    def __init__(self, vocab_size, embedding_dim, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

        self.classifier = nn.Linear(
            in_features=embedding_dim,
            out_features=num_classes
        )

    def forward(self, token_ids):

        # Convert token IDs into embedding vectors.
        vectors = self.embedding(token_ids)

        # Predict the category using the vectors.
        logits = self.classifier(vectors)

        return logits


model = WordEmbeddingClassifier(
    vocab_size=len(vocabulary),
    embedding_dim=4,
    num_classes=2
)

print("\nSTEP 2: MODEL ARCHITECTURE")
print("-" * 65)

print(model)

# ------------------------------------------------------------
# STEP 3: INSPECT INITIAL EMBEDDINGS
# ------------------------------------------------------------

print("\nSTEP 3: INITIAL EMBEDDINGS")
print("-" * 65)

initial_embeddings = model.embedding.weight.detach().clone()

for word, token_id in vocabulary.items():
    vector = model.embedding.weight[token_id].detach()

    print(f"\nWord: {word}")
    print(f"Embedding: {vector.tolist()}")

# ------------------------------------------------------------
# STEP 4: DEFINE LOSS AND OPTIMIZER
# ------------------------------------------------------------

loss_function = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.05
)

print("\nSTEP 4: TRAINING CONFIGURATION")
print("-" * 65)

print("Loss function: CrossEntropyLoss")
print("Optimizer: Adam")
print("Learning rate: 0.05")
print("Embedding dimensions: 4")
print("Training examples: 6")

# ------------------------------------------------------------
# STEP 5: TRAIN THE MODEL
# ------------------------------------------------------------

print("\nSTEP 5: TRAINING")
print("-" * 65)

epochs = 300

for epoch in range(epochs):

    # Forward pass.
    logits = model(word_ids)

    # Calculate prediction error.
    loss = loss_function(logits, labels)

    # Clear gradients from the previous update.
    optimizer.zero_grad()

    # Calculate gradients.
    loss.backward()

    # Update model parameters.
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch {epoch + 1:3}/{epochs} "
            f"| Loss: {loss.item():.6f}"
        )

# ------------------------------------------------------------
# STEP 6: EVALUATE CLASSIFICATION
# ------------------------------------------------------------

print("\nSTEP 6: CLASSIFICATION RESULTS")
print("-" * 65)

model.eval()

with torch.no_grad():

    logits = model(word_ids)

    probabilities = F.softmax(logits, dim=1)

    predictions = torch.argmax(logits, dim=1)

    correct = (predictions == labels).sum().item()

    accuracy = correct / len(labels) * 100

    for index, word in enumerate(training_words):

        predicted_label = predictions[index].item()

        category = (
            "Animal"
            if predicted_label == 0
            else "Vehicle"
        )

        confidence = probabilities[index, predicted_label].item()

        print(
            f"{word:10} | "
            f"Predicted: {category:7} | "
            f"Confidence: {confidence:.4f}"
        )

    print(f"\nTraining accuracy: {accuracy:.2f}%")

# ------------------------------------------------------------
# STEP 7: INSPECT TRAINED EMBEDDINGS
# ------------------------------------------------------------

print("\nSTEP 7: TRAINED EMBEDDINGS")
print("-" * 65)

trained_embeddings = model.embedding.weight.detach().clone()

for word, token_id in vocabulary.items():

    vector = trained_embeddings[token_id]

    print(f"\nWord: {word}")
    print(f"Embedding: {vector.tolist()}")

# ------------------------------------------------------------
# STEP 8: MEASURE HOW MUCH EMBEDDINGS CHANGED
# ------------------------------------------------------------

print("\nSTEP 8: EMBEDDING CHANGES")
print("-" * 65)

embedding_changes = torch.norm(
    trained_embeddings - initial_embeddings,
    dim=1
)

for word, token_id in vocabulary.items():

    change = embedding_changes[token_id].item()

    print(f"{word:10} | Change magnitude: {change:.6f}")

# ------------------------------------------------------------
# STEP 9: CALCULATE COSINE SIMILARITIES
# ------------------------------------------------------------

print("\nSTEP 9: COSINE SIMILARITY")
print("-" * 65)

def cosine_similarity_between(word_a, word_b):

    id_a = vocabulary[word_a]
    id_b = vocabulary[word_b]

    vector_a = trained_embeddings[id_a].unsqueeze(0)
    vector_b = trained_embeddings[id_b].unsqueeze(0)

    return F.cosine_similarity(
        vector_a,
        vector_b
    ).item()


pairs = [
    ("cat", "dog"),
    ("cat", "kitten"),
    ("car", "truck"),
    ("car", "bus"),
    ("cat", "car"),
    ("dog", "truck")
]

for word_a, word_b in pairs:

    similarity = cosine_similarity_between(
        word_a,
        word_b
    )

    print(
        f"{word_a:8} vs {word_b:8} "
        f"| Cosine similarity: {similarity:.4f}"
    )

# ------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("LESSON 27 COMPLETE")
print("=" * 65)

print("""
What we learned:

1. Embedding vectors are trainable parameters.
2. A training objective provides a learning signal.
3. Backpropagation calculates gradients.
4. The optimizer updates embedding and classifier parameters.
5. We can inspect how embeddings change during training.
6. Classification success does not guarantee semantic quality.
7. Similar categories do not necessarily produce similar vectors.

Important limitation:

This is a tiny classification experiment, not a complete
semantic embedding model.

The model has only six training examples and no independent
test dataset. High training accuracy would demonstrate that
it learned this small task, not that it generalizes to new words.
""")