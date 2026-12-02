import torch
import torch.nn as nn

torch.manual_seed(42)

# Model configuration
embedding_dim = 8
hidden_dim = 32

# Feed-forward network
ffn = nn.Sequential(
    nn.Linear(embedding_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, embedding_dim)
)

# Example input:
# Batch size = 2
# Sequence length = 5
# Embedding dimension = 8
x = torch.randn(2, 5, embedding_dim)

# Pass the input through the FFN
output = ffn(x)

# Inspect dimensions
print("Input shape:", x.shape)
print("Output shape:", output.shape)

# Inspect parameter count
parameter_count = sum(
    parameter.numel()
    for parameter in ffn.parameters()
)

print("Trainable parameters:", parameter_count)

# Verify gradient flow
loss = output.square().mean()
loss.backward()

print(
    "First layer gradient exists:",
    ffn[0].weight.grad is not None
)