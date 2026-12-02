import torch
import torch.nn as nn

torch.manual_seed(42)

# Three tokens, each with four features
x = torch.tensor([
    [10.0, 20.0, 30.0, 40.0],
    [ 2.0,  4.0,  6.0,  8.0],
    [ 5.0,  5.0,  5.0,  5.0]
])

# Normalize across the four features of each token
layer_norm = nn.LayerNorm(4)

output = layer_norm(x)

print("Input:")
print(x)

print("\nNormalized output:")
print(output)

print("\nOutput shape:", output.shape)

# Inspect the mean and variance for each token
print("\nMean of each output row:")
print(output.mean(dim=-1))

print("\nVariance of each output row:")
print(output.var(dim=-1, unbiased=False))