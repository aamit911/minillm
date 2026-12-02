import torch
import torch.nn as nn

# Reproducible random values
torch.manual_seed(42)

# Model configuration
vocab_size = 10
embedding_dim = 8
context_length = 5

# Two input sequences, each containing five token IDs
token_ids = torch.tensor([
    [1, 3, 5, 2, 4],
    [2, 4, 1, 6, 3]
])

# Step 1: Create the token embedding layer
token_embedding = nn.Embedding(vocab_size, embedding_dim)

# Step 2: Create the positional embedding layer
position_embedding = nn.Embedding(context_length, embedding_dim)

# Step 3: Convert token IDs into vectors
token_vectors = token_embedding(token_ids)

# Step 4: Create position IDs: 0, 1, 2, 3, 4
position_ids = torch.arange(context_length)

# Step 5: Convert position IDs into vectors
position_vectors = position_embedding(position_ids)

# Step 6: Add token and positional embeddings
input_vectors = token_vectors + position_vectors

# Display the shapes
print("Token IDs shape:", token_ids.shape)
print("Token embeddings shape:", token_vectors.shape)
print("Position IDs shape:", position_ids.shape)
print("Position embeddings shape:", position_vectors.shape)
print("Final input shape:", input_vectors.shape)

# Display one token's representations
print("\nFirst token embedding:")
print(token_vectors[0, 0])

print("\nFirst position embedding:")
print(position_vectors[0])

print("\nCombined representation:")
print(input_vectors[0, 0])