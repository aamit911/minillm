import torch
import torch.nn as nn

torch.manual_seed(42)

# Example input: batch=2, sequence=3, features=4
x = torch.randn(2, 3, 4)

# A neural network transformation
network = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 4)
)

# Transform the input
transformed = network(x)

# Add the original input through a residual connection
output = x + transformed

print("Input shape:", x.shape)
print("Transformed shape:", transformed.shape)
print("Output shape:", output.shape)

# Verify gradient flow
loss = output.square().mean()
loss.backward()

print(
    "First layer gradient exists:",
    network[0].weight.grad is not None
)