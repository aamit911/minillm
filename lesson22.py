import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# MINIGPT - LESSON 22
# Learning Rate and Training Stability
# ============================================================

torch.set_num_threads(2)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 72)
print("MINIGPT - LESSON 22")
print("Learning Rate and Training Stability")
print("=" * 72)
print("\nDevice:", device)


# ============================================================
# 1. TRAINING DATA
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
the cat played with a ball.
the dog played in the park.
the cat slept near the door.
the dog slept on the rug.
the cat ate the food.
the dog ate a bone.
the cat ran to the door.
the dog ran to the park.
the cat and the dog played.
the dog sat near the cat.
the cat sat near the dog.
the cat played on the rug.
the dog played with a ball.
the cat ate a meal.
the dog ran and the cat ran.
the cat slept on the mat.
the dog slept near the door.
the cat and the dog ate.
the dog played near the rug.
the cat ran to the mat.
"""


# ============================================================
# 2. CHARACTER-LEVEL TOKENIZER
# ============================================================

chars = sorted(set(text))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}


def encode(s):
    return [stoi[ch] for ch in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


data = torch.tensor(encode(text), dtype=torch.long)

split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print("\nVocabulary size:", vocab_size)
print("Total characters:", len(data))
print("Training characters:", len(train_data))
print("Validation characters:", len(val_data))


# ============================================================
# 3. MODEL CONFIGURATION
# ============================================================

batch_size = 32
context_length = 16

embedding_dim = 32
num_heads = 4
num_layers = 2

max_steps = 1000
evaluation_interval = 100
evaluation_batches = 20

learning_rates = [
    ("A: LOW LEARNING RATE", 0.0001),
    ("B: BASELINE LEARNING RATE", 0.001),
    ("C: HIGH LEARNING RATE", 0.01),
]


# ============================================================
# 4. BATCH GENERATION
# ============================================================

def get_batch(split):
    source = train_data if split == "train" else val_data

    starts = torch.randint(
        0,
        len(source) - context_length,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + context_length]
        for i in starts
    ])

    y = torch.stack([
        source[i + 1:i + context_length + 1]
        for i in starts
    ])

    return x.to(device), y.to(device)


# ============================================================
# 5. CREATE FIXED EVALUATION BATCHES
# ============================================================

print("\nCreating fixed evaluation batches...")

torch.manual_seed(123)

fixed_batches = {}

for split in ["train", "val"]:
    fixed_batches[split] = [
        get_batch(split)
        for _ in range(evaluation_batches)
    ]

print("Fixed evaluation batches created.")


# ============================================================
# 6. CAUSAL SELF-ATTENTION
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

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_size
        ).transpose(1, 2)

        k = k.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_size
        ).transpose(1, 2)

        v = v.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_size
        ).transpose(1, 2)

        scores = q @ k.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_size)

        mask = self.causal_mask[
            :sequence_length,
            :sequence_length
        ]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        output = weights @ v

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            embedding_dim
        )

        return self.output_projection(output)


# ============================================================
# 7. FEED-FORWARD NETWORK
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
# 8. TRANSFORMER BLOCK
# ============================================================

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

        x = x + self.attention(self.ln1(x))

        x = x + self.feed_forward(self.ln2(x))

        return x


# ============================================================
# 9. COMPLETE MINIGPT MODEL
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

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.language_model_head = nn.Linear(
            embedding_dim,
            vocab_size,
            bias=False
        )

    def forward(self, token_ids):

        _, sequence_length = token_ids.shape

        if sequence_length > self.context_length:
            raise ValueError("Sequence exceeds context length.")

        token_vectors = self.token_embedding(token_ids)

        position_ids = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        position_vectors = self.position_embedding(position_ids)

        x = token_vectors + position_vectors

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_model_head(x)

        return logits


# ============================================================
# 10. FIXED-BATCH EVALUATION
# ============================================================

@torch.no_grad()
def estimate_loss(model):

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = []

        for x, y in fixed_batches[split]:

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                y.reshape(-1)
            )

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    return results


# ============================================================
# 11. TEXT GENERATION
# ============================================================

@torch.no_grad()
def generate(model, start_text, max_new_tokens=100):

    model.eval()

    context = torch.tensor(
        [encode(start_text)],
        dtype=torch.long,
        device=device
    )

    for _ in range(max_new_tokens):

        context_window = context[:, -model.context_length:]

        logits = model(context_window)

        logits = logits[:, -1, :]

        probabilities = F.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        context = torch.cat(
            (context, next_token),
            dim=1
        )

    return decode(context[0].tolist())


# ============================================================
# 12. RUN ONE LEARNING-RATE EXPERIMENT
# ============================================================

def run_experiment(experiment_name, learning_rate):

    print("\n" + "=" * 72)
    print(experiment_name)
    print("Learning rate:", learning_rate)
    print("=" * 72)

    # Start each experiment from the same initial weights.
    torch.manual_seed(42)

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

    best_val_loss = float("inf")
    best_step = -1
    best_state = None

    history = []

    for step in range(max_steps):

        model.train()

        x, y = get_batch("train")

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            y.reshape(-1)
        )

        # Clear old gradients.
        optimizer.zero_grad(set_to_none=True)

        # Calculate gradients.
        loss.backward()

        # Record gradient magnitude before updating parameters.
        total_grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update model parameters.
        optimizer.step()

        if step % evaluation_interval == 0 or step == max_steps - 1:

            losses = estimate_loss(model)

            train_loss = losses["train"]
            val_loss = losses["val"]

            history.append({
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss
            })

            grad_norm_value = float(total_grad_norm)

            print(
                f"Step {step:4d} | "
                f"Train: {train_loss:.4f} | "
                f"Validation: {val_loss:.4f} | "
                f"Grad norm: {grad_norm_value:.4f}"
            )

            if (
                math.isfinite(train_loss)
                and math.isfinite(val_loss)
                and val_loss < best_val_loss
            ):

                best_val_loss = val_loss
                best_step = step

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                print("  Best checkpoint updated.")

            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                print("  WARNING: Non-finite loss detected.")
                break

    if best_state is not None:

        model.load_state_dict(best_state)

        checkpoint_name = (
            f"lesson22_lr_{learning_rate}.pth"
        )

        torch.save(model.state_dict(), checkpoint_name)

        final_losses = estimate_loss(model)

        print("\nBest checkpoint step:", best_step)
        print("Best validation loss:", f"{best_val_loss:.4f}")
        print("Reloaded train loss:", f"{final_losses['train']:.4f}")
        print("Reloaded validation loss:", f"{final_losses['val']:.4f}")

        print("\nGenerated text:")
        print("-" * 50)
        print(generate(model, "the cat", max_new_tokens=100))

        print("\nCheckpoint saved:", checkpoint_name)

    else:

        final_losses = {
            "train": float("nan"),
            "val": float("nan")
        }

        print("No valid checkpoint was produced.")

    return {
        "name": experiment_name,
        "learning_rate": learning_rate,
        "best_step": best_step,
        "best_val_loss": best_val_loss,
        "final_train_loss": final_losses["train"],
        "final_val_loss": final_losses["val"],
        "history": history
    }


# ============================================================
# 13. RUN ALL EXPERIMENTS
# ============================================================

results = []

for experiment_name, learning_rate in learning_rates:

    result = run_experiment(
        experiment_name,
        learning_rate
    )

    results.append(result)


# ============================================================
# 14. FINAL COMPARISON
# ============================================================

print("\n" + "=" * 90)
print("LESSON 22: FINAL COMPARISON")
print("=" * 90)

print(
    f"{'Experiment':<30}"
    f"{'LR':>10}"
    f"{'Best step':>12}"
    f"{'Train loss':>14}"
    f"{'Val loss':>12}"
)

print("-" * 90)

for result in results:

    print(
        f"{result['name']:<30}"
        f"{result['learning_rate']:>10.4f}"
        f"{result['best_step']:>12}"
        f"{result['final_train_loss']:>14.4f}"
        f"{result['final_val_loss']:>12.4f}"
    )

valid_results = [
    result for result in results
    if math.isfinite(result["best_val_loss"])
]

if valid_results:

    winner = min(
        valid_results,
        key=lambda result: result["best_val_loss"]
    )

    print("\nBest observed validation loss:")
    print(winner["name"])
    print("Learning rate:", winner["learning_rate"])
    print("Validation loss:", f"{winner['best_val_loss']:.4f}")

print("\nLesson 22 completed!")