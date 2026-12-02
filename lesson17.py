import torch
import torch.nn as nn
import torch.nn.functional as F


torch.manual_seed(42)

# ==========================================
# 1. Training text
# ==========================================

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

# ==========================================
# 2. Character-level tokenizer
# ==========================================

chars = sorted(set(text))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s):
    return [stoi[ch] for ch in s]

def decode(ids):
    return "".join(itos[i] for i in ids)


data = torch.tensor(encode(text), dtype=torch.long)

# Split into training and validation data.
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print("Vocabulary size:", vocab_size)
print("Total characters:", len(data))
print("Training characters:", len(train_data))
print("Validation characters:", len(val_data))


# ==========================================
# 3. Model configuration
# ==========================================

embedding_dim = 32
num_heads = 4
context_length = 16
num_layers = 2

batch_size = 16
max_steps = 1000
learning_rate = 0.001


# ==========================================
# 4. Batch generation
# ==========================================

def get_batch(split):

    source = train_data if split == "train" else val_data

    # Need enough characters for input and next-token targets.
    if len(source) <= context_length:
        raise ValueError("Dataset is too small for the context length.")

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

    return x, y


# ==========================================
# 5. Multi-head causal self-attention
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
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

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

        output = output.transpose(1, 2).contiguous()
        output = output.view(
            batch_size, sequence_length, embedding_dim
        )

        return self.output_projection(output)


# ==========================================
# 6. Feed-forward network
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
# 7. Transformer block
# ==========================================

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


# ==========================================
# 8. Complete MiniGPT model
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

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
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
            embedding_dim, vocab_size, bias=False
        )

    def forward(self, token_ids):

        batch_size, sequence_length = token_ids.shape

        if sequence_length > self.context_length:
            raise ValueError("Sequence exceeds context length.")

        token_vectors = self.token_embedding(token_ids)

        position_ids = torch.arange(
            sequence_length, device=token_ids.device
        )

        position_vectors = self.position_embedding(position_ids)

        x = token_vectors + position_vectors

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_model_head(x)

        return logits


# ==========================================
# 9. Initialize model and optimizer
# ==========================================

model = MiniGPT(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=context_length,
    num_layers=num_layers
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

print(
    "\nTrainable parameters:",
    sum(p.numel() for p in model.parameters() if p.requires_grad)
)


# ==========================================
# 10. Estimate training and validation loss
# ==========================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = []

        for _ in range(10):

            x, y = get_batch(split)

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                y.reshape(-1)
            )

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


# ==========================================
# 11. Train the model
# ==========================================

for step in range(max_steps):

    x, y = get_batch("train")

    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        y.reshape(-1)
    )

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if step % 100 == 0 or step == max_steps - 1:

        losses = estimate_loss()

        print(
            f"Step {step:4d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Validation loss: {losses['val']:.4f}"
        )


# ==========================================
# 12. Generate text
# ==========================================

@torch.no_grad()
def generate(start_text, max_new_tokens=200):

    model.eval()

    context = torch.tensor(
        [encode(start_text)],
        dtype=torch.long
    )

    for _ in range(max_new_tokens):

        # Keep only the most recent context_length tokens.
        context_crop = context[:, -context_length:]

        logits = model(context_crop)

        # Predict using the final position.
        next_token_logits = logits[:, -1, :]

        probabilities = F.softmax(
            next_token_logits, dim=-1
        )

        next_token = torch.multinomial(
            probabilities, num_samples=1
        )

        context = torch.cat(
            [context, next_token],
            dim=1
        )

    model.train()

    return decode(context[0].tolist())


print("\nGenerated text:\n")

print(generate("the cat", max_new_tokens=200))


# ==========================================
# 13. Save trained model
# ==========================================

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
    },
    "lesson17_model.pth"
)

print("\nModel saved as lesson17_model.pth")