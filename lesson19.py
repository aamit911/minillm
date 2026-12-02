import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# LESSON 19: CONTROLLING OVERFITTING
# Comparing a small dataset with an expanded dataset
# ============================================================

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 65)
print("MINIGPT - LESSON 19")
print("Controlling Overfitting: Dataset Comparison")
print("=" * 65)

print(f"\nDevice: {device}")


# ============================================================
# 1. DATASETS
# ============================================================

original_text = """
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

# Add new examples while keeping the original vocabulary.
additional_text = """
the cat played with the dog.
the dog played with the cat.
the cat slept near the door.
the dog slept by the door.
the cat ran near the park.
the dog ran near the mat.
the cat looked at the ball.
the dog looked at the bone.
the cat ate a bone.
the dog ate a rat.
the cat sat by the rug.
the dog sat by the mat.
the cat slept and the dog ran.
the dog slept and the cat ran.
the cat played and the dog ate.
the dog played and the cat ate.
the cat ran to the door.
the dog ran to the door.
the cat sat near the ball.
the dog sat near the bone.
the cat looked at the mat.
the dog looked at the rug.
the cat ate and the dog ran.
the dog ate and the cat slept.
the cat played near the door.
the dog played near the mat.
the cat slept on the rug.
the dog slept on the mat.
the cat ran and the dog slept.
the dog ran and the cat played.
"""

expanded_text = original_text + additional_text

print("\nDataset sizes:")
print(f"Original dataset: {len(original_text)} characters")
print(f"Expanded dataset: {len(expanded_text)} characters")


# ============================================================
# 2. MODEL AND TRAINING CONFIGURATION
# ============================================================

batch_size = 32
context_length = 16

embedding_dim = 32
num_heads = 4
num_layers = 2

learning_rate = 0.001
max_steps = 1000
evaluation_interval = 100
evaluation_batches = 20
patience = 5


# ============================================================
# 3. MODEL ARCHITECTURE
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
            embedding_dim, embedding_dim
        )

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        query = query.view(
            batch_size, sequence_length,
            self.num_heads, self.head_size
        ).transpose(1, 2)

        key = key.view(
            batch_size, sequence_length,
            self.num_heads, self.head_size
        ).transpose(1, 2)

        value = value.view(
            batch_size, sequence_length,
            self.num_heads, self.head_size
        ).transpose(1, 2)

        scores = (
            query @ key.transpose(-2, -1)
        ) / (self.head_size ** 0.5)

        mask = self.causal_mask[
            :sequence_length, :sequence_length
        ]

        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        output = weights @ value

        output = output.transpose(1, 2).contiguous().view(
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

        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))

        return x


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
            vocab_size, embedding_dim
        )

        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embedding_dim, num_heads, context_length
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.language_model_head = nn.Linear(
            embedding_dim, vocab_size, bias=False
        )

    def forward(self, idx, targets=None):

        batch_size, sequence_length = idx.shape

        token_vectors = self.token_embedding(idx)

        positions = torch.arange(
            sequence_length, device=idx.device
        )

        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors
        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.language_model_head(x)

        loss = None

        if targets is not None:

            logits = logits.reshape(
                batch_size * sequence_length, -1
            )

            targets = targets.reshape(
                batch_size * sequence_length
            )

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8):

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -self.context_length:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :] / temperature

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

            idx = torch.cat((idx, next_token), dim=1)

        return idx


# ============================================================
# 4. PREPARE DATA
# ============================================================

def prepare_dataset(text):

    chars = sorted(set(text))

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    data = torch.tensor(
        [stoi[ch] for ch in text],
        dtype=torch.long
    )

    split_index = int(0.90 * len(data))

    train_data = data[:split_index]
    val_data = data[split_index:]

    return train_data, val_data, stoi, itos, len(chars)


# ============================================================
# 5. TRAINING FUNCTION
# ============================================================

def train_experiment(name, text, checkpoint_path):

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {name}")
    print("=" * 65)

    train_data, val_data, stoi, itos, vocab_size = (
        prepare_dataset(text)
    )

    print(f"Vocabulary size: {vocab_size}")
    print(f"Training characters: {len(train_data)}")
    print(f"Validation characters: {len(val_data)}")

    def get_batch(split):

        source = train_data if split == "train" else val_data

        ix = torch.randint(
            len(source) - context_length,
            (batch_size,)
        )

        x = torch.stack([
            source[i:i + context_length] for i in ix
        ])

        y = torch.stack([
            source[i + 1:i + context_length + 1] for i in ix
        ])

        return x.to(device), y.to(device)

    model = MiniGPT(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        context_length=context_length,
        num_layers=num_layers
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate
    )

    best_val_loss = float("inf")
    best_step = 0
    no_improvement = 0

    @torch.no_grad()
    def estimate_loss():

        model.eval()

        results = {}

        for split in ["train", "val"]:

            losses = torch.zeros(evaluation_batches)

            for k in range(evaluation_batches):

                x, y = get_batch(split)

                _, loss = model(x, y)

                losses[k] = loss.item()

            results[split] = losses.mean().item()

        model.train()

        return results

    print("\nStarting training...")

    for step in range(max_steps):

        if step % evaluation_interval == 0 or step == max_steps - 1:

            losses = estimate_loss()

            train_loss = losses["train"]
            val_loss = losses["val"]

            print(
                f"Step {step:4d} | "
                f"Train loss: {train_loss:.4f} | "
                f"Validation loss: {val_loss:.4f}"
            )

            if val_loss < best_val_loss:

                best_val_loss = val_loss
                best_step = step
                no_improvement = 0

                torch.save(
                    {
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
                    },
                    checkpoint_path
                )

                print("  Best checkpoint saved.")

            else:

                no_improvement += 1

                print(
                    f"  No improvement: "
                    f"{no_improvement}/{patience}"
                )

            if no_improvement >= patience:

                print("Early stopping triggered.")
                break

        x, y = get_batch("train")

        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        optimizer.step()

    # Load the best checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    final_losses = estimate_loss()

    # Generate text.
    model.eval()

    prompt = "the cat"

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

    result = {
        "name": name,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "train_loss": final_losses["train"],
        "val_loss": final_losses["val"],
        "generated_text": generated_text,
        "checkpoint_path": checkpoint_path
    }

    print("\nBest checkpoint step:", best_step)
    print(f"Best recorded validation loss: {best_val_loss:.4f}")
    print(f"Reloaded model train loss: {result['train_loss']:.4f}")
    print(f"Reloaded model validation loss: {result['val_loss']:.4f}")
    print("\nGenerated text:")
    print("-" * 50)
    print(generated_text)

    return result


# ============================================================
# 6. RUN BOTH EXPERIMENTS
# ============================================================

# Reset the random seed before each experiment so the initial
# model initialization and sampling begin comparably.
torch.manual_seed(42)

result_a = train_experiment(
    name="A - Original Dataset",
    text=original_text,
    checkpoint_path="lesson19_original_best.pth"
)

torch.manual_seed(42)

result_b = train_experiment(
    name="B - Expanded Dataset",
    text=expanded_text,
    checkpoint_path="lesson19_expanded_best.pth"
)


# ============================================================
# 7. COMPARE RESULTS
# ============================================================

print("\n" + "=" * 65)
print("LESSON 19 - EXPERIMENT COMPARISON")
print("=" * 65)

print(
    f"\n{'Metric':<32}"
    f"{'Original':>15}"
    f"{'Expanded':>15}"
)

print("-" * 62)

print(
    f"{'Best recorded validation loss':<32}"
    f"{result_a['best_val_loss']:>15.4f}"
    f"{result_b['best_val_loss']:>15.4f}"
)

print(
    f"{'Reloaded model train loss':<32}"
    f"{result_a['train_loss']:>15.4f}"
    f"{result_b['train_loss']:>15.4f}"
)

print(
    f"{'Reloaded model validation loss':<32}"
    f"{result_a['val_loss']:>15.4f}"
    f"{result_b['val_loss']:>15.4f}"
)

print(
    f"{'Best checkpoint step':<32}"
    f"{result_a['best_step']:>15}"
    f"{result_b['best_step']:>15}"
)

print("\nCheckpoint files:")
print(result_a["checkpoint_path"])
print(result_b["checkpoint_path"])

print("\nLesson 19 completed!")