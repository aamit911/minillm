import torch
import torch.nn.functional as F

# Illustrative embeddings.
# These vectors are manually chosen for learning purposes.
# They are NOT produced by a trained embedding model.

embeddings = {
    "cat": torch.tensor([0.8, 0.7, 0.1]),
    "dog": torch.tensor([0.7, 0.8, 0.2]),
    "car": torch.tensor([0.1, 0.2, 0.9]),
}

print("=" * 50)
print("LESSON 24: UNDERSTANDING EMBEDDINGS")
print("=" * 50)

# Display each vector.
for word, vector in embeddings.items():
    print(f"\nWord: {word}")
    print(f"Embedding: {vector.tolist()}")
    print(f"Dimensions: {vector.numel()}")

print("\n" + "=" * 50)
print("COSINE SIMILARITY")
print("=" * 50)

# Compare the cat and dog vectors.
cat_vector = embeddings["cat"]
dog_vector = embeddings["dog"]

cat_dog_similarity = F.cosine_similarity(
    cat_vector.unsqueeze(0),
    dog_vector.unsqueeze(0)
).item()

# Compare the cat and car vectors.
car_vector = embeddings["car"]

cat_car_similarity = F.cosine_similarity(
    cat_vector.unsqueeze(0),
    car_vector.unsqueeze(0)
).item()

print(f"\nCat vs Dog similarity: {cat_dog_similarity:.4f}")
print(f"Cat vs Car similarity: {cat_car_similarity:.4f}")

print("\n" + "=" * 50)
print("INTERPRETATION")
print("=" * 50)

print("These vectors were manually designed.")
print("A real model learns its embeddings from data.")
print("Higher cosine similarity indicates greater")
print("directional similarity between the vectors.")