# ============================================================
# MiniLLM - Lesson 8
# Trainable Causal Self-Attention
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

print("=" * 60)
print("MiniLLM - Trainable Causal Self-Attention")
print("=" * 60)


# ------------------------------------------------------------
# PART 1: CONFIGURATION
# ------------------------------------------------------------

batch_size = 2
sequence_length = 4
embedding_dim = 8
head_size = 8

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\nDevice: {device}")


# ------------------------------------------------------------
# PART 2: CREATE INPUT REPRESENTATIONS
# ------------------------------------------------------------

# Two sequences, each containing four tokens.
# Each token has an 8-dimensional representation.

X = torch.randn(
    batch_size,
    sequence_length,
    embedding_dim,
    device=device
)

print("\nInput shape:")
print(X.shape)


# ------------------------------------------------------------
# PART 3: DEFINE TRAINABLE SELF-ATTENTION
# ------------------------------------------------------------

class CausalSelfAttention(nn.Module):

    def __init__(self, embedding_dim, head_size):
        super().__init__()

        # Trainable projections.
        self.query = nn.Linear(embedding_dim, head_size)
        self.key = nn.Linear(embedding_dim, head_size)
        self.value = nn.Linear(embedding_dim, head_size)

        self.head_size = head_size

        # Causal mask: each position can attend to itself
        # and preceding positions, but not future positions.
        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(
                    sequence_length,
                    sequence_length
                )
            )
        )

    def forward(self, x):

        batch_size_actual, seq_len, channels = x.shape

        # Project the input into queries, keys and values.
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate scaled attention scores.
        scores = Q @ K.transpose(-2, -1)

        scores = scores / (self.head_size ** 0.5)

        # Block future positions.
        mask = self.tril[:seq_len, :seq_len]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        # Convert scores into attention weights.
        weights = F.softmax(scores, dim=-1)

        # Combine value vectors.
        output = weights @ V

        return output, weights


# ------------------------------------------------------------
# PART 4: CREATE THE ATTENTION LAYER
# ------------------------------------------------------------

attention = CausalSelfAttention(
    embedding_dim=embedding_dim,
    head_size=head_size
).to(device)

print("\nAttention layer created.")

trainable_parameters = sum(
    p.numel()
    for p in attention.parameters()
    if p.requires_grad
)

print(f"Trainable parameters: {trainable_parameters}")


# ------------------------------------------------------------
# PART 5: FORWARD PASS
# ------------------------------------------------------------

output, weights = attention(X)

print("\nAttention weights shape:")
print(weights.shape)

print("\nAttention weights for the first sequence:")
print(weights[0].detach())

print("\nAttention output shape:")
print(output.shape)


# ------------------------------------------------------------
# PART 6: VERIFY CAUSAL MASKING
# ------------------------------------------------------------

print("\nChecking whether future attention is blocked...")

upper_triangle = torch.triu(
    weights,
    diagonal=1
)

future_attention_sum = upper_triangle.sum().item()

print("Total attention assigned to future positions:")
print(future_attention_sum)

assert torch.allclose(
    upper_triangle,
    torch.zeros_like(upper_triangle)
), "Future attention was not blocked!"

print("Causal masking verified successfully!")


# ------------------------------------------------------------
# PART 7: VERIFY GRADIENTS
# ------------------------------------------------------------

# This artificial objective is only for testing whether
# gradients flow through the attention layer.
# It is not a language-model training objective.

dummy_loss = output.square().mean()

attention.zero_grad(set_to_none=True)

dummy_loss.backward()

print("\nGradient verification:")

for name, parameter in attention.named_parameters():

    if parameter.grad is not None:

        print(
            f"{name}: "
            f"gradient norm = {parameter.grad.norm().item():.6f}"
        )

    else:

        print(f"{name}: No gradient")


print("\nTrainable causal self-attention experiment completed!")