import torch
import torch.nn.functional as F

# ============================================================
# LESSON 28: COSINE SIMILARITY VS EUCLIDEAN DISTANCE
# ============================================================

print("=" * 70)
print("LESSON 28: COSINE SIMILARITY VS EUCLIDEAN DISTANCE")
print("=" * 70)

# ------------------------------------------------------------
# STEP 1: DEFINE VECTORS
# ------------------------------------------------------------

vectors = {
    "A": torch.tensor([1.0, 2.0]),
    "B": torch.tensor([10.0, 20.0]),
    "C": torch.tensor([2.0, -1.0]),
}

print("\nSTEP 1: VECTORS")
print("-" * 70)

for name, vector in vectors.items():
    print(f"Vector {name}: {vector.tolist()}")

# ------------------------------------------------------------
# STEP 2: DEFINE COMPARISON FUNCTIONS
# ------------------------------------------------------------

def cosine_similarity(vector_a, vector_b):
    return F.cosine_similarity(
        vector_a.unsqueeze(0),
        vector_b.unsqueeze(0)
    ).item()


def euclidean_distance(vector_a, vector_b):
    return torch.dist(vector_a, vector_b, p=2).item()


# ------------------------------------------------------------
# STEP 3: COMPARE A AND B
# ------------------------------------------------------------

print("\nSTEP 2: VECTOR A VS VECTOR B")
print("-" * 70)

a = vectors["A"]
b = vectors["B"]

print(f"Cosine similarity: {cosine_similarity(a, b):.4f}")
print(f"Euclidean distance: {euclidean_distance(a, b):.4f}")

print("\nInterpretation:")
print("A and B point in the same direction.")
print("Their magnitudes differ.")
print("Cosine similarity measures direction.")
print("Euclidean distance measures separation.")

# ------------------------------------------------------------
# STEP 4: COMPARE A AND C
# ------------------------------------------------------------

print("\nSTEP 3: VECTOR A VS VECTOR C")
print("-" * 70)

c = vectors["C"]

print(f"Cosine similarity: {cosine_similarity(a, c):.4f}")
print(f"Euclidean distance: {euclidean_distance(a, c):.4f}")

print("\nInterpretation:")
print("A and C point in different directions.")
print("Their cosine similarity is lower than A vs B.")

# ------------------------------------------------------------
# STEP 5: COMPARE ALL PAIRS
# ------------------------------------------------------------

print("\nSTEP 4: ALL PAIRWISE COMPARISONS")
print("-" * 70)

pairs = [
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
]

for name_a, name_b in pairs:

    vector_a = vectors[name_a]
    vector_b = vectors[name_b]

    similarity = cosine_similarity(vector_a, vector_b)
    distance = euclidean_distance(vector_a, vector_b)

    print(f"\n{name_a} vs {name_b}")
    print(f"Cosine similarity: {similarity:.4f}")
    print(f"Euclidean distance: {distance:.4f}")

# ------------------------------------------------------------
# STEP 6: KEY TAKEAWAYS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)

print("""
1. Cosine similarity compares vector directions.
2. Euclidean distance measures straight-line separation.
3. Scaling a nonzero vector by a positive number preserves
   its direction and therefore its cosine similarity to
   another vector in the same direction.
4. Scaling can change Euclidean distance.
5. Neither metric automatically guarantees semantic relevance.
6. The appropriate metric depends on the embedding model
   and retrieval system.
""")

print("=" * 70)
print("LESSON 28 COMPLETE")
print("=" * 70)