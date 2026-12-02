# ============================================================
# MiniLLM - Lesson 6
# First Self-Attention Experiment
# ============================================================

import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)

print("=" * 60)
print("MiniLLM - Self-Attention")
print("=" * 60)

# ------------------------------------------------------------
# PART 1: CREATE SIMPLE INPUT REPRESENTATIONS
# ------------------------------------------------------------

# Three tokens, each represented by a vector of dimension 2.
#
# These values are illustrative, not learned embeddings.

X = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])

print("\nInput representations (X):")
print(X)

print("\nShape of X:", X.shape)


# ------------------------------------------------------------
# PART 2: CREATE QUERY, KEY, AND VALUE PROJECTIONS
# ------------------------------------------------------------

# For this first experiment, use identity matrices.
# This makes Q, K, and V equal to X so we can focus
# on understanding the attention calculation.

W_Q = torch.eye(2)
W_K = torch.eye(2)
W_V = torch.eye(2)

Q = X @ W_Q
K = X @ W_K
V = X @ W_V

print("\nQueries (Q):")
print(Q)

print("\nKeys (K):")
print(K)

print("\nValues (V):")
print(V)


# ------------------------------------------------------------
# PART 3: CALCULATE ATTENTION SCORES
# ------------------------------------------------------------

key_dimension = K.shape[-1]

scores = Q @ K.T / math.sqrt(key_dimension)

print("\nAttention scores:")
print(scores)


# ------------------------------------------------------------
# PART 4: CONVERT SCORES INTO ATTENTION WEIGHTS
# ------------------------------------------------------------

weights = F.softmax(scores, dim=-1)

print("\nAttention weights:")
print(weights)

print("\nRow sums of attention weights:")
print(weights.sum(dim=-1))


# ------------------------------------------------------------
# PART 5: COMBINE VALUE VECTORS
# ------------------------------------------------------------

output = weights @ V

print("\nSelf-attention output:")
print(output)

print("\nOutput shape:", output.shape)

print("\nSelf-attention experiment completed!")