import torch
import torch.nn as nn
import torch.nn.functional as F


torch.manual_seed(42)


# ==========================================
# 1. Multi-Head Causal Self-Attention
# ==========================================

class MultiHeadCausalSelfAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_length):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.output_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(context_length, context_length)
            )
        )

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Split into attention heads.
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

        # Scaled dot-product attention.
        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_size ** 0.5)

        mask = self.causal_mask[
            :sequence_length, :sequence_length
        ]

        scores = scores.masked_fill(
            mask == 0, float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        output = weights @ v

        # Combine attention heads.
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size, sequence_length, embedding_dim
        )

        return self.output_projection(output)


# ==========================================
# 2. Feed-Forward Network
# ==========================================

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


# ==========================================
# 3. Transformer Block
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_length):
        super().__init__()

        self.ln1 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadCausalSelfAttention(
            embedding_dim,
            num_heads,
            context_length
        )

        self.ln2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = FeedForwardNetwork(embedding_dim)

    def forward(self, x):

        # Attention with residual connection.
        x = x + self.attention(self.ln1(x))

        # Feed-forward network with residual connection.
        x = x + self.feed_forward(self.ln2(x))

        return x


# ==========================================
# 4. Complete GPT Model
# ==========================================

class MiniGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        context_length,
        num_layers
    ):
        super().__init__()

        self.context_length = context_length

        # Token embeddings.
        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        # Learnable positional embeddings.
        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
        )

        # Stack Transformer blocks.
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim,
                    num_heads,
                    context_length
                )
                for _ in range(num_layers)
            ]
        )

        # Final normalization.
        self.final_norm = nn.LayerNorm(embedding_dim)

        # Predict a score for every vocabulary token.
        self.language_model_head = nn.Linear(
            embedding_dim, vocab_size, bias=False
        )

    def forward(self, token_ids):

        batch_size, sequence_length = token_ids.shape

        if sequence_length > self.context_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"context length {self.context_length}."
            )

        # Token embeddings.
        token_vectors = self.token_embedding(token_ids)

        # Position embeddings.
        position_ids = torch.arange(
            sequence_length, device=token_ids.device
        )

        position_vectors = self.position_embedding(position_ids)

        # Combine token and position information.
        x = token_vectors + position_vectors

        # Process through Transformer blocks.
        x = self.blocks(x)

        # Normalize final representations.
        x = self.final_norm(x)

        # Produce vocabulary logits at every position.
        logits = self.language_model_head(x)

        return logits


# ==========================================
# 5. Test the Complete GPT Model
# ==========================================

vocab_size = 50
embedding_dim = 32
num_heads = 4
context_length = 16
num_layers = 2

model = MiniGPT(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=context_length,
    num_layers=num_layers
)

# Two sequences, each containing eight token IDs.
token_ids = torch.randint(
    0, vocab_size, (2, 8)
)

# Forward pass.
logits = model(token_ids)

print("Input token IDs shape:", token_ids.shape)
print("Output logits shape:", logits.shape)

print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters() if p.requires_grad)
)

# Get predictions for the final position.
last_token_logits = logits[:, -1, :]

probabilities = F.softmax(last_token_logits, dim=-1)

predicted_token_ids = probabilities.argmax(dim=-1)

print("Last-position logits shape:", last_token_logits.shape)
print("Probability shape:", probabilities.shape)
print("Predicted next-token IDs:", predicted_token_ids)

# Check that probabilities sum to approximately 1.
print(
    "Probability sums:",
    probabilities.sum(dim=-1)
)

# Verify gradient flow through the entire model.
loss = logits.square().mean()
loss.backward()

print(
    "Token embedding gradients exist:",
    model.token_embedding.weight.grad is not None
)

print(
    "Transformer gradients exist:",
    model.blocks[0].attention.query.weight.grad is not None
)

print("Complete GPT architecture test passed!")