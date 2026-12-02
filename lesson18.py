import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# LESSON 18: MODEL EVALUATION, BEST CHECKPOINT & EARLY STOPPING
# ============================================================

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("MINIGPT - LESSON 18")
print("Model Evaluation, Best Checkpoint & Early Stopping")
print("=" * 60)

print(f"\nDevice: {device}")


# ============================================================
# 1. DATASET
# ============================================================

text = """
the cat sat on the mat.
the cat ate a rat.
the dog sat on the rug.
the dog ate the food.
the cat and the dog sat.
the dog and the cat ate.
the cat sat.
the dog ran.
the cat ran.
the dog sat on the mat.

the cat slept on the mat.
the dog slept on the rug.
the cat ran to the mat.
the dog ran to the park.
the cat ate the food.
the dog ate a bone.
the cat sat near the dog.
the dog sat near the cat.
the cat played with a ball.
the dog played with a ball.
the cat ran and the dog ran.
the dog slept near the mat.
the cat looked at the dog.
the dog looked at the cat.
the cat sat by the door.
the dog sat by the door.
the cat ate and the dog slept.
the dog ran and the cat sat.
the cat played on the mat.
the dog played in the park.
"""

# Build character-level vocabulary.
chars = sorted(list(set(text)))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# Encode the text into integer token IDs.
data = torch.tensor(
    [stoi[ch] for ch in text],
    dtype=torch.long
)

# Split data into training and validation portions.
split_index = int(0.90 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print(f"\nVocabulary size: {vocab_size}")
print(f"Total characters: {len(data)}")
print(f"Training characters: {len(train_data)}")
print(f"Validation characters: {len(val_data)}")


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

batch_size = 32
context_length = 16

embedding_dim = 32
num_heads = 4
num_layers = 2

learning_rate = 0.001

max_steps = 1000
evaluation_interval = 100

# Average this many randomly sampled batches during evaluation.
evaluation_batches = 20

# Stop after this many consecutive evaluations without
# improvement in validation loss.
patience = 5

best_checkpoint_path = "lesson18_best_model.pth"


# ============================================================
# 3. BATCH GENERATION
# ============================================================

def get_batch(split):
    if split == "train":
        source = train_data
    else:
        source = val_data

    if len(source) <= context_length:
        raise ValueError(
            f"{split} dataset must contain more than "
            f"{context_length} characters."
        )

    # Randomly select starting positions.
    ix = torch.randint(
        len(source) - context_length,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + context_length]
        for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + context_length + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


# ============================================================
# 4. MULTI-HEAD CAUSAL SELF-ATTENTION
# ============================================================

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
            embedding_dim,
            embedding_dim
        )

        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(context_length, context_length)
            )
        )

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        # Split embedding dimensions into multiple attention heads.
        query = query.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_size
        ).transpose(1, 2)

        key = key.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_size
        ).transpose(1, 2)

        value = value.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_size
        ).transpose(1, 2)

        # Attention scores.
        attention_scores = (
            query @ key.transpose(-2, -1)
        ) / (self.head_size ** 0.5)

        # Prevent tokens from looking at future tokens.
        mask = self.causal_mask[
            :sequence_length,
            :sequence_length
        ]

        attention_scores = attention_scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        attention_weights = F.softmax(
            attention_scores,
            dim=-1
        )

        attention_output = attention_weights @ value

        # Combine attention heads.
        attention_output = attention_output.transpose(
            1, 2
        ).contiguous().view(
            batch_size,
            sequence_length,
            embedding_dim
        )

        return self.output_projection(attention_output)


# ============================================================
# 5. FEED-FORWARD NETWORK
# ============================================================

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


# ============================================================
# 6. TRANSFORMER BLOCK
# ============================================================

class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        context_length
    ):

        super().__init__()

        self.ln1 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadCausalSelfAttention(
            embedding_dim,
            num_heads,
            context_length
        )

        self.ln2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = FeedForwardNetwork(
            embedding_dim
        )

    def forward(self, x):

        # First residual connection: attention.
        x = x + self.attention(self.ln1(x))

        # Second residual connection: feed-forward network.
        x = x + self.feed_forward(self.ln2(x))

        return x


# ============================================================
# 7. MINIGPT MODEL
# ============================================================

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

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embedding_dim,
                num_heads,
                context_length
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.language_model_head = nn.Linear(
            embedding_dim,
            vocab_size,
            bias=False
        )

    def forward(self, idx, targets=None):

        batch_size, sequence_length = idx.shape

        token_vectors = self.token_embedding(idx)

        positions = torch.arange(
            sequence_length,
            device=idx.device
        )

        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_model_head(x)

        loss = None

        if targets is not None:

            batch_size, sequence_length, vocab_size = logits.shape

            logits = logits.view(
                batch_size * sequence_length,
                vocab_size
            )

            targets = targets.view(
                batch_size * sequence_length
            )

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):

        for _ in range(max_new_tokens):

            # Keep only the most recent context.
            idx_cond = idx[:, -self.context_length:]

            logits, loss = self(idx_cond)

            # Use the final position to predict the next token.
            logits = logits[:, -1, :]

            # Apply temperature.
            logits = logits / temperature

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx


# ============================================================
# 8. INITIALIZE MODEL AND OPTIMIZER
# ============================================================

model = MiniGPT(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=context_length,
    num_layers=num_layers
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"\nTrainable parameters: {total_parameters:,}")


# ============================================================
# 9. EVALUATION FUNCTION
# ============================================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(evaluation_batches)

        for k in range(evaluation_batches):

            x, y = get_batch(split)

            logits, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ============================================================
# 10. TRAINING WITH BEST CHECKPOINT AND EARLY STOPPING
# ============================================================

best_val_loss = float("inf")
best_step = 0

evaluations_without_improvement = 0

print("\nStarting training...")
print("-" * 60)

for step in range(max_steps):

    # Evaluate periodically.
    if step % evaluation_interval == 0 or step == max_steps - 1:

        losses = estimate_loss()

        train_loss = losses["train"]
        val_loss = losses["val"]

        print(
            f"Step {step:4d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {val_loss:.4f}"
        )

        # Save the model whenever validation loss improves.
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_step = step

            evaluations_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "vocab_size": vocab_size,
                "embedding_dim": embedding_dim,
                "num_heads": num_heads,
                "context_length": context_length,
                "num_layers": num_layers,
                "stoi": stoi,
                "itos": itos,
                "best_val_loss": best_val_loss,
                "best_step": best_step
            }

            torch.save(
                checkpoint,
                best_checkpoint_path
            )

            print(
                f"  Best checkpoint saved! "
                f"Validation loss: {best_val_loss:.4f}"
            )

        else:

            evaluations_without_improvement += 1

            print(
                "  No improvement. "
                f"Patience: "
                f"{evaluations_without_improvement}/{patience}"
            )

        # Stop if validation loss has stopped improving.
        if evaluations_without_improvement >= patience:

            print("\nEarly stopping triggered!")

            print(
                "Validation loss did not improve for "
                f"{patience} consecutive evaluations."
            )

            break

    # Sample a training batch.
    x, y = get_batch("train")

    # Forward pass.
    logits, loss = model(x, y)

    # Reset old gradients.
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation.
    loss.backward()

    # Update model parameters.
    optimizer.step()


# ============================================================
# 11. TRAINING SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)

print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Best checkpoint step: {best_step}")
print(f"Checkpoint file: {best_checkpoint_path}")

print("\nLoading the best checkpoint for final evaluation...")

checkpoint = torch.load(
    best_checkpoint_path,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

final_losses = estimate_loss()

print(f"Best model train loss: {final_losses['train']:.4f}")
print(f"Best model validation loss: {final_losses['val']:.4f}")


# ============================================================
# 12. GENERATE TEXT USING THE BEST CHECKPOINT
# ============================================================

model.eval()

prompt = "the cat"

# Ensure every prompt character exists in the vocabulary.
if not all(ch in stoi for ch in prompt):

    print(
        f"\nPrompt {prompt!r} contains characters "
        "outside the vocabulary."
    )

else:

    prompt_ids = torch.tensor(
        [[stoi[ch] for ch in prompt]],
        dtype=torch.long,
        device=device
    )

    generated_ids = model.generate(
        prompt_ids,
        max_new_tokens=100,
        temperature=0.8
    )

    generated_text = "".join(
        itos[token_id]
        for token_id in generated_ids[0].tolist()
    )

    print("\nGenerated text from the best checkpoint:")
    print("-" * 60)
    print(generated_text)

print("\nLesson 18 completed!")
print("=" * 60)