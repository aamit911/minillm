# ============================================================
# MiniLLM - Lesson 02
# Build a Character-Level Bigram Language Model from Scratch
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------
# PART 1: CONFIGURATION
# ------------------------------------------------------------

torch.manual_seed(1337)

batch_size = 16
block_size = 32
max_iters = 1000
learning_rate = 0.01
eval_interval = 200

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("MiniLLM - Lesson 02: Bigram Language Model")
print("=" * 60)

print(f"Device: {device}")


# ------------------------------------------------------------
# PART 2: TRAINING TEXT
# ------------------------------------------------------------

# We use a small sample text to demonstrate how a language
# model learns patterns between consecutive characters.
#
# This is a learning example, not a production language model.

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
# PART 3: BUILD THE VOCABULARY
# ------------------------------------------------------------

# Find all unique characters in the training text.

chars = sorted(list(set(text)))

vocab_size = len(chars)

print(f"\nTraining text length: {len(text)} characters")
print(f"Vocabulary size: {vocab_size} unique characters")

# Create mappings between characters and integers.

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


# ------------------------------------------------------------
# PART 4: ENCODER AND DECODER
# ------------------------------------------------------------

def encode(string):
    """
    Convert a string into a list of integer token IDs.
    """
    return [stoi[ch] for ch in string]


def decode(token_ids):
    """
    Convert a list of integer token IDs back into text.
    """
    return "".join(itos[i] for i in token_ids)


# Convert the complete training text into numbers.

data = torch.tensor(encode(text), dtype=torch.long)

print("\nExample encoding:")
print("Text:", repr(text[:20]))
print("Numbers:", encode(text[:20]))

print("\nExample decoding:")
print(decode(encode("hello world")))


# ------------------------------------------------------------
# PART 5: SPLIT THE DATA
# ------------------------------------------------------------

# Use 90% of the text for training and 10% for validation.

split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print(f"\nTraining tokens: {len(train_data)}")
print(f"Validation tokens: {len(val_data)}")


# ------------------------------------------------------------
# PART 6: CREATE TRAINING BATCHES
# ------------------------------------------------------------

def get_batch(split):
    """
    Return a batch of input sequences and their next-character
    targets.

    Example:

    Input:  h e l l
    Target: e l l o

    The model learns to predict the next character at each
    position.
    """

    source = train_data if split == "train" else val_data

    # Ensure that the selected data is long enough.
    if len(source) <= block_size:
        raise ValueError(
            "Training or validation data is too short "
            "for the selected block_size."
        )

    # Randomly select starting positions.
    ix = torch.randint(
        len(source) - block_size,
        (batch_size,)
    )

    # Input sequence.
    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    # Target sequence: the next character at each position.
    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


# ------------------------------------------------------------
# PART 7: BUILD THE BIGRAM LANGUAGE MODEL
# ------------------------------------------------------------

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # Each input character has a row of scores for predicting
        # the next character.
        #
        # Input:  token ID
        # Output: scores for every possible next character

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # idx shape:
        # (batch_size, sequence_length)

        # Look up the scores for the next character.
        #
        # logits shape:
        # (batch_size, sequence_length, vocab_size)

        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:

            batch_size_actual, sequence_length, vocab_size_actual = (
                logits.shape
            )

            # Cross-entropy expects a two-dimensional array
            # of scores and a one-dimensional target array.

            logits_flat = logits.reshape(
                batch_size_actual * sequence_length,
                vocab_size_actual
            )

            targets_flat = targets.reshape(
                batch_size_actual * sequence_length
            )

            loss = F.cross_entropy(
                logits_flat,
                targets_flat
            )

        return logits, loss

    def generate(self, idx, max_new_tokens):

        # Generate one character at a time.

        for _ in range(max_new_tokens):

            # Get predictions for the current input.
            logits, loss = self(idx)

            # Use predictions at the last position.
            logits = logits[:, -1, :]

            # Convert scores into probabilities.
            probabilities = F.softmax(
                logits,
                dim=-1
            )

            # Sample the next character.
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append the new character to the sequence.
            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx


# ------------------------------------------------------------
# PART 8: CREATE THE MODEL
# ------------------------------------------------------------

model = BigramLanguageModel(vocab_size)

model = model.to(device)

print("\nModel created successfully.")

# Display the number of trainable parameters.

total_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print(f"Trainable parameters: {total_parameters}")


# ------------------------------------------------------------
# PART 9: EVALUATE THE MODEL
# ------------------------------------------------------------

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(20)

        for k in range(20):

            X, Y = get_batch(split)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ------------------------------------------------------------
# PART 10: TRAIN THE MODEL
# ------------------------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

print("\nStarting training...\n")

for iteration in range(max_iters):

    # Evaluate periodically.
    if iteration % eval_interval == 0 or iteration == max_iters - 1:

        losses = estimate_loss()

        print(
            f"Step {iteration:4d} | "
            f"Training loss: {losses['train']:.4f} | "
            f"Validation loss: {losses['val']:.4f}"
        )

    # Get a batch of examples.
    xb, yb = get_batch("train")

    # Forward pass: calculate predictions and loss.
    logits, loss = model(xb, yb)

    # Reset gradients from the previous step.
    optimizer.zero_grad(set_to_none=True)

    # Backward pass: calculate gradients.
    loss.backward()

    # Update the model's parameters.
    optimizer.step()


print("\nTraining completed!")


# ------------------------------------------------------------
# PART 11: GENERATE NEW TEXT
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("GENERATED TEXT")
print("=" * 60)

# Start with a newline character as the initial context.
start_token = stoi["\n"]

context = torch.tensor(
    [[start_token]],
    dtype=torch.long,
    device=device
)

# Generate 300 new characters.

generated_tokens = model.generate(
    context,
    max_new_tokens=300
)

# Convert generated token IDs back into readable text.

generated_text = decode(
    generated_tokens[0].tolist()
)

print(generated_text)


# ------------------------------------------------------------
# PART 12: TEST THE MODEL
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("MODEL TEST")
print("=" * 60)

test_text = "hello"

encoded_test = encode(test_text)

print("Original text:", test_text)
print("Encoded text:", encoded_test)
print("Decoded text:", decode(encoded_test))

print("\nMiniLLM Lesson 02 completed successfully!")