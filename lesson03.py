# ============================================================
# MiniLLM - Lesson 5
# Context-Aware Character-Level Language Model
#
# Architecture:
# Token IDs -> Embeddings -> MLP -> Next-character predictions
#
# This is an educational MLP language model, not a Transformer.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------
# PART 1: CONFIGURATION
# ------------------------------------------------------------

torch.manual_seed(1337)

batch_size = 32
block_size = 8
embedding_dim = 16
hidden_dim = 128

max_iters = 2000
learning_rate = 0.001
eval_interval = 400

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("MiniLLM - Context-Aware Language Model")
print("=" * 60)
print(f"Device: {device}")


# ------------------------------------------------------------
# PART 2: TRAINING TEXT
# ------------------------------------------------------------

text = """
hello world
hello there
how are you
how is your day
the cat sat on the mat
the dog sat near the cat
the sun is bright
the sky is blue
we are learning language models
we are building a mini llm
a language model predicts the next character
a bigram model looks at the previous character
learning happens by adjusting model parameters
hello world
the cat is happy
the dog is happy
how are you today
we learn by building things
"""


# ------------------------------------------------------------
# PART 3: VOCABULARY AND TOKENIZATION
# ------------------------------------------------------------

chars = sorted(set(text))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(string):
    return [stoi[ch] for ch in string]


def decode(token_ids):
    return "".join(itos[int(i)] for i in token_ids)


data = torch.tensor(encode(text), dtype=torch.long)

split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print(f"Vocabulary size: {vocab_size}")
print(f"Training characters: {len(train_data)}")
print(f"Validation characters: {len(val_data)}")


# ------------------------------------------------------------
# PART 4: CREATE TRAINING BATCHES
# ------------------------------------------------------------

def get_batch(split):

    source = train_data if split == "train" else val_data

    if len(source) <= block_size:
        raise ValueError("Dataset is too short for block_size.")

    ix = torch.randint(
        len(source) - block_size,
        (batch_size,)
    )

    # Each input contains block_size consecutive characters.
    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    # Targets are shifted one position to the right.
    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


# ------------------------------------------------------------
# PART 5: DEFINE THE CONTEXT-AWARE MLP MODEL
# ------------------------------------------------------------

class ContextLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        block_size
    ):
        super().__init__()

        self.block_size = block_size

        # Convert each character ID into a learned vector.
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Combine the embeddings from the entire context.
        self.hidden_layer = nn.Linear(
            block_size * embedding_dim,
            hidden_dim
        )

        self.output_layer = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # idx shape:
        # (batch_size, sequence_length)

        batch_size_actual, sequence_length = idx.shape

        if sequence_length != self.block_size:
            raise ValueError(
                f"Expected sequence length {self.block_size}, "
                f"received {sequence_length}."
            )

        # Look up an embedding for every character.
        embeddings = self.token_embedding_table(idx)

        # Shape:
        # (batch_size, block_size, embedding_dim)

        # Flatten the embeddings for the whole context.
        embeddings = embeddings.reshape(
            batch_size_actual,
            self.block_size * embeddings.shape[-1]
        )

        # Process the complete context.
        hidden = F.relu(self.hidden_layer(embeddings))

        # Predict the next character.
        logits = self.output_layer(hidden)

        loss = None

        if targets is not None:

            # Use the target at the final position.
            final_targets = targets[:, -1]

            loss = F.cross_entropy(
                logits,
                final_targets
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Keep the most recent context characters.
            idx_cond = idx[:, -self.block_size:]

            # Left-pad the initial context if it is too short.
            if idx_cond.shape[1] < self.block_size:

                padding_length = (
                    self.block_size - idx_cond.shape[1]
                )

                pad_token = stoi[" "]

                padding = torch.full(
                    (idx_cond.shape[0], padding_length),
                    pad_token,
                    dtype=torch.long,
                    device=idx.device
                )

                idx_cond = torch.cat(
                    (padding, idx_cond),
                    dim=1
                )

            # Predict the next character using the current context.
            logits, _ = self(idx_cond)

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append the new character.
            idx = torch.cat((idx, next_token), dim=1)

        return idx


# ------------------------------------------------------------
# PART 6: CREATE THE MODEL
# ------------------------------------------------------------

model = ContextLanguageModel(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    hidden_dim=hidden_dim,
    block_size=block_size
).to(device)

parameter_count = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print(f"\nTrainable parameters: {parameter_count}")


# ------------------------------------------------------------
# PART 7: EVALUATE THE MODEL
# ------------------------------------------------------------

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = []

        for _ in range(30):

            xb, yb = get_batch(split)

            _, loss = model(xb, yb)

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


# ------------------------------------------------------------
# PART 8: TRAIN THE MODEL
# ------------------------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

print("\nStarting training...\n")

for iteration in range(max_iters):

    if iteration % eval_interval == 0 or iteration == max_iters - 1:

        losses = estimate_loss()

        print(
            f"Step {iteration:4d} | "
            f"Training loss: {losses['train']:.4f} | "
            f"Validation loss: {losses['val']:.4f}"
        )

    xb, yb = get_batch("train")

    _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

print("\nTraining completed!")


# ------------------------------------------------------------
# PART 9: GENERATE TEXT
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("GENERATED TEXT")
print("=" * 60)

start = torch.tensor(
    [[stoi["h"]]],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    start,
    max_new_tokens=300
)

print(decode(generated[0].tolist()))


# ------------------------------------------------------------
# PART 10: SAVE THE MODEL
# ------------------------------------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim,
        "block_size": block_size,
        "stoi": stoi,
        "itos": itos,
    },
    "lesson03_model.pth"
)

print("\nModel saved as lesson03_model.pth")
print("MiniLLM Lesson 5 completed!")
