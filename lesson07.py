# ============================================================
# MiniLLM - Lesson 9
# Multi-Head Causal Self-Attention
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

print("=" * 60)
print("MiniLLM - Multi-Head Attention")
print("=" * 60)


# ------------------------------------------------------------
# PART 1: CONFIGURATION
# ------------------------------------------------------------

batch_size = 2
sequence_length = 4
embedding_dim = 8

num_heads = 2
head_size = embedding_dim // num_heads

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\nDevice: {device}")
print(f"Embedding dimension: {embedding_dim}")
print(f"Number of heads: {num_heads}")
print(f"Head dimension: {head_size}")


# ------------------------------------------------------------
# PART 2: INPUT REPRESENTATIONS
# ------------------------------------------------------------

# Two sequences, four tokens per sequence,
# eight features per token.

X = torch.randn(
    batch_size,
    sequence_length,
    embedding_dim,
    device=device
)

print("\nInput shape:")
print(X.shape)


# ------------------------------------------------------------
# PART 3: SINGLE CAUSAL ATTENTION HEAD
# ------------------------------------------------------------

class CausalSelfAttentionHead(nn.Module):

    def __init__(self, embedding_dim, head_size, block_size):
        super().__init__()

        self.query = nn.Linear(embedding_dim, head_size)
        self.key = nn.Linear(embedding_dim, head_size)
        self.value = nn.Linear(embedding_dim, head_size)

        self.head_size = head_size

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        batch_size_actual, seq_len, channels = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / (self.head_size ** 0.5)

        mask = self.tril[:seq_len, :seq_len]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        output = weights @ V

        return output, weights


# ------------------------------------------------------------
# PART 4: MULTI-HEAD ATTENTION
# ------------------------------------------------------------

class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        block_size
    ):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        head_size = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            CausalSelfAttentionHead(
                embedding_dim,
                head_size,
                block_size
            )
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        # Each head returns:
        # (batch_size, sequence_length, head_size)

        head_outputs = []
        all_weights = []

        for head in self.heads:

            output, weights = head(x)

            head_outputs.append(output)
            all_weights.append(weights)

        # Concatenate outputs along the feature dimension.
        combined = torch.cat(head_outputs, dim=-1)

        # Combine the heads using a learned projection.
        output = self.projection(combined)

        return output, all_weights


# ------------------------------------------------------------
# PART 5: CREATE THE MODEL
# ------------------------------------------------------------

model = MultiHeadAttention(
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    block_size=sequence_length
).to(device)

parameter_count = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"\nTrainable parameters: {parameter_count}")


# ------------------------------------------------------------
# PART 6: FORWARD PASS
# ------------------------------------------------------------

output, attention_weights = model(X)

print("\nOutput shape:")
print(output.shape)

print("\nNumber of attention heads:")
print(len(attention_weights))

for index, weights in enumerate(attention_weights):

    print(f"\nHead {index + 1} attention-weight shape:")
    print(weights.shape)

    print(f"Head {index + 1} weights for sequence 1:")
    print(weights[0].detach())


# ------------------------------------------------------------
# PART 7: VERIFY CAUSAL MASKING
# ------------------------------------------------------------

for index, weights in enumerate(attention_weights):

    future_weights = torch.triu(
        weights,
        diagonal=1
    )

    assert torch.allclose(
        future_weights,
        torch.zeros_like(future_weights)
    ), f"Future attention detected in head {index + 1}!"

print("\nCausal masking verified for every head!")


# ------------------------------------------------------------
# PART 8: VERIFY GRADIENTS
# ------------------------------------------------------------

# This dummy loss checks gradient flow only.
# It does not train the model to predict language.

loss = output.square().mean()

model.zero_grad(set_to_none=True)

loss.backward()

print("\nGradient verification:")

for name, parameter in model.named_parameters():

    if parameter.grad is not None:
        print(
            f"{name}: "
            f"{parameter.grad.norm().item():.6f}"
        )

print("\nMulti-head attention experiment completed!")