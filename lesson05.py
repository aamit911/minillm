# ============================================================
# MiniLLM - Lesson 7
# Causal Self-Attention
# ============================================================

import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)

print("=" * 60)
print("MiniLLM - Causal Self-Attention")
print("=" * 60)


# ------------------------------------------------------------
# PART 1: CREATE INPUT REPRESENTATIONS
# ------------------------------------------------------------

# Three tokens, each represented by two numbers.

X = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])

print("\nInput representations:")
print(X)


# ------------------------------------------------------------
# PART 2: CREATE QUERY, KEY AND VALUE VECTORS
# ------------------------------------------------------------

# Identity matrices keep this example simple.
# Q, K and V are not learned in this demonstration.

W_Q = torch.eye(2)
W_K = torch.eye(2)
W_V = torch.eye(2)

Q = X @ W_Q
K = X @ W_K
V = X @ W_V

print("\nQueries:")
print(Q)

print("\nKeys:")
print(K)

print("\nValues:")
print(V)


# ------------------------------------------------------------
# PART 3: CALCULATE ATTENTION SCORES
# ------------------------------------------------------------

key_dimension = K.shape[-1]

scores = Q @ K.T / math.sqrt(key_dimension)

print("\nOriginal attention scores:")
print(scores)


# ------------------------------------------------------------
# PART 4: CREATE A CAUSAL MASK
# ------------------------------------------------------------

sequence_length = X.shape[0]

# Lower-triangular matrix.
#
# True  = attention is allowed.
# False = attention is blocked.

mask = torch.tril(
    torch.ones(
        sequence_length,
        sequence_length,
        dtype=torch.bool
    )
)

print("\nCausal mask:")
print(mask)


# ------------------------------------------------------------
# PART 5: BLOCK FUTURE POSITIONS
# ------------------------------------------------------------

# Replace blocked scores with negative infinity.

masked_scores = scores.masked_fill(
    ~mask,
    float("-inf")
)

print("\nMasked attention scores:")
print(masked_scores)


# ------------------------------------------------------------
# PART 6: CALCULATE ATTENTION WEIGHTS
# ------------------------------------------------------------

weights = F.softmax(
    masked_scores,
    dim=-1
)

print("\nCausal attention weights:")
print(weights)

print("\nRow sums:")
print(weights.sum(dim=-1))


# ------------------------------------------------------------
# PART 7: COMBINE VALUE VECTORS
# ------------------------------------------------------------

output = weights @ V

print("\nCausal self-attention output:")
print(output)

print("\nOutput shape:", output.shape)

print("\nCausal self-attention experiment completed!")