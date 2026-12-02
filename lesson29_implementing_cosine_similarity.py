# Lesson 29: Implementing Cosine Similarity
#
# Objective:
# Implement cosine similarity mathematically using PyTorch.
#
# We will:
# 1. Calculate dot product.
# 2. Calculate vector magnitudes.
# 3. Calculate cosine similarity manually.
# 4. Compare our result with PyTorch's built-in function.
# 5. Test different vector relationships.

import torch
import torch.nn.functional as F


# --------------------------------------------------
# 1. Create a function to calculate dot product
# --------------------------------------------------

def calculate_dot_product(vector_a, vector_b):

    return torch.sum(vector_a * vector_b)


# --------------------------------------------------
# 2. Create a function to calculate vector magnitude
# --------------------------------------------------

def calculate_magnitude(vector):

    return torch.sqrt(torch.sum(vector ** 2))


# --------------------------------------------------
# 3. Implement cosine similarity manually
# --------------------------------------------------

def calculate_cosine_similarity(vector_a, vector_b):

    dot_product = calculate_dot_product(
        vector_a,
        vector_b
    )

    magnitude_a = calculate_magnitude(vector_a)

    magnitude_b = calculate_magnitude(vector_b)

    denominator = magnitude_a * magnitude_b

    if denominator.item() == 0:
        raise ValueError(
            "Cosine similarity is undefined for a zero vector."
        )

    similarity = dot_product / denominator

    return similarity.item()


# --------------------------------------------------
# 4. Create test vectors
# --------------------------------------------------

test_cases = [

    {
        "name": "Similar direction",
        "vector_a": [1, 2],
        "vector_b": [3, 4],
    },

    {
        "name": "Identical direction",
        "vector_a": [1, 2],
        "vector_b": [2, 4],
    },

    {
        "name": "Opposite direction",
        "vector_a": [1, 2],
        "vector_b": [-1, -2],
    },

    {
        "name": "Perpendicular direction",
        "vector_a": [1, 0],
        "vector_b": [0, 1],
    },

]


# --------------------------------------------------
# 5. Run the experiments
# --------------------------------------------------

print("=" * 65)
print("IMPLEMENTING COSINE SIMILARITY")
print("=" * 65)


for test in test_cases:

    vector_a = torch.tensor(
        test["vector_a"],
        dtype=torch.float32
    )

    vector_b = torch.tensor(
        test["vector_b"],
        dtype=torch.float32
    )

    # Calculate individual components

    dot_product = calculate_dot_product(
        vector_a,
        vector_b
    )

    magnitude_a = calculate_magnitude(vector_a)

    magnitude_b = calculate_magnitude(vector_b)

    # Our manual implementation

    manual_similarity = calculate_cosine_similarity(
        vector_a,
        vector_b
    )

    # PyTorch built-in implementation

    pytorch_similarity = F.cosine_similarity(
        vector_a.unsqueeze(0),
        vector_b.unsqueeze(0)
    ).item()

    # Display results

    print("\nTest:", test["name"])

    print("Vector A:", vector_a.tolist())

    print("Vector B:", vector_b.tolist())

    print(f"Dot product: {dot_product.item():.4f}")

    print(f"Magnitude A: {magnitude_a.item():.4f}")

    print(f"Magnitude B: {magnitude_b.item():.4f}")

    print(f"Manual cosine similarity: {manual_similarity:.4f}")

    print(f"PyTorch cosine similarity: {pytorch_similarity:.4f}")

    print("-" * 65)


# --------------------------------------------------
# 6. Test zero-vector handling
# --------------------------------------------------

print("\nZERO VECTOR TEST")

try:

    zero_vector = torch.tensor([0.0, 0.0])

    normal_vector = torch.tensor([1.0, 2.0])

    calculate_cosine_similarity(
        zero_vector,
        normal_vector
    )

except ValueError as error:

    print("Handled correctly:", error)


# --------------------------------------------------
# 7. Final learning
# --------------------------------------------------

print("\nKEY LEARNINGS")

print("1. Dot product measures the relationship between vectors.")

print("2. Magnitude represents the length of a vector.")

print("3. Cosine similarity measures directional alignment.")

print("4. Positive scaling does not change cosine similarity.")

print("5. Cosine similarity is undefined for zero vectors.")