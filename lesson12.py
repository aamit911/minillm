import torch
import torch.nn as nn
import torch.nn.functional as F


torch.manual_seed(42)


class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, context_length):
        super().__init__()

        assert embedding_dim % num_heads == 0, (
            "Embedding dimension must be divisible by number of heads."
        )

        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.output_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        # Lower-triangular mask prevents attention to future tokens.
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):
        batch_size, sequence_length, embedding_dim = x.shape

        # Project input into queries, keys, and values.
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Split embedding dimensions across attention heads.
        q = q.view(
            batch_size, sequence_length,
            self.num_heads, self.head_size
        ).transpose(1, 2)

        k = k.view(
            batch_size, sequence_length,
            self.num_heads, self.head_size
        ).transpose(1, 2)

        v = v.view(
            batch_size, sequence_length,
            self.num_heads, self.head_size
        ).transpose(1, 2)

        # Calculate scaled attention scores.
        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_size ** 0.5)

        # Mask future positions.
        mask = self.causal_mask[:sequence_length, :sequence_length]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # Convert scores into attention weights.
        weights = F.softmax(scores, dim=-1)

        # Combine value vectors.
        output = weights @ v

        # Merge attention heads.
        output = output.transpose(1, 2).contiguous()
        output = output.view(
            batch_size, sequence_length, embedding_dim
        )

        return self.output_projection(output)


class FeedForwardNetwork(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.ReLU(),
            nn.Linear(4 * embedding_dim, embedding_dim)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, context_length):
        super().__init__()

        self.ln1 = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadCausalSelfAttention(
            embedding_dim, num_heads, context_length
        )

        self.ln2 = nn.LayerNorm(embedding_dim)
        self.feed_forward = FeedForwardNetwork(embedding_dim)

    def forward(self, x):
        # Sublayer 1: attention + residual connection.
        x = x + self.attention(self.ln1(x))

        # Sublayer 2: feed-forward network + residual connection.
        x = x + self.feed_forward(self.ln2(x))

        return x


# ------------------------------------------
# Test the Transformer block
# ------------------------------------------

batch_size = 2
sequence_length = 5
embedding_dim = 16
num_heads = 4
context_length = 8

model = TransformerBlock(
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=context_length
)

# Example input representing two sequences of five tokens.
x = torch.randn(batch_size, sequence_length, embedding_dim)

# Forward pass.
output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print(
    "Number of trainable parameters:",
    sum(p.numel() for p in model.parameters() if p.requires_grad)
)

# Test gradient flow.
loss = output.square().mean()
loss.backward()

print(
    "Attention gradients exist:",
    model.attention.query.weight.grad is not None
)

print(
    "Feed-forward gradients exist:",
    model.feed_forward.network[0].weight.grad is not None
)

# Check whether the input and output shapes match.
assert output.shape == x.shape

print("Transformer block test passed!")