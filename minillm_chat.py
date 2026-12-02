import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# MINILLM CHAT
# Loads the trained Lesson 22 MiniGPT checkpoint.
# Does NOT retrain the model.
# ============================================================

torch.set_num_threads(2)

device = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_PATH = "lesson22_lr_0.01.pth"

CONTEXT_LENGTH = 16
EMBEDDING_DIM = 32
NUM_HEADS = 4
NUM_LAYERS = 2

DEFAULT_NEW_TOKENS = 100
DEFAULT_TEMPERATURE = 1.0


# ============================================================
# 1. ORIGINAL TRAINING DATA AND VOCABULARY
# IMPORTANT: Keep this identical to Lesson 22.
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
# 2. CHARACTER TOKENIZER
# ============================================================

chars = sorted(set(text))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}


def encode(s):
    """Convert text into character token IDs."""
    unknown = sorted(set(s) - set(stoi))

    if unknown:
        raise ValueError(
            "Unsupported character(s): "
            + repr("".join(unknown))
            + "\nUse lowercase letters and characters supported "
              "by the training vocabulary."
        )

    return [stoi[ch] for ch in s]


def decode(ids):
    """Convert character token IDs back into text."""
    return "".join(itos[int(i)] for i in ids)


# ============================================================
# 3. MODEL ARCHITECTURE
# Must match Lesson 22 exactly.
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
            torch.tril(torch.ones(context_length, context_length))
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
# 4. LOAD THE TRAINED CHECKPOINT
# ============================================================

def load_model():

    model = MiniGPT(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        context_length=CONTEXT_LENGTH,
        num_layers=NUM_LAYERS
    ).to(device)

    try:
        # Only load checkpoints you trust and created yourself.
        try:
            state_dict = torch.load(
                CHECKPOINT_PATH,
                map_location=device,
                weights_only=True
            )
        except TypeError:
            # Compatibility with older PyTorch versions.
            state_dict = torch.load(
                CHECKPOINT_PATH,
                map_location=device
            )

        model.load_state_dict(state_dict)
        model.eval()

    except FileNotFoundError:
        raise SystemExit(
            f"\nCheckpoint not found: {CHECKPOINT_PATH}\n"
            "Run this program from your MiniLLM project folder."
        )

    except Exception as error:
        raise SystemExit(
            "\nCould not load the checkpoint.\n"
            "Check that the architecture and vocabulary match Lesson 22.\n"
            f"Details: {error}"
        )

    return model


# ============================================================
# 5. GENERATE TEXT
# ============================================================

@torch.no_grad()
def generate(
    model,
    prompt,
    max_new_tokens=100,
    temperature=1.0
):

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    prompt_ids = encode(prompt)

    if not prompt_ids:
        raise ValueError("Please enter a non-empty prompt.")

    context = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    model.eval()

    for _ in range(max_new_tokens):

        # The model can only attend to the latest 16 characters.
        context_window = context[:, -model.context_length:]

        logits = model(context_window)

        # Use predictions for the next character.
        logits = logits[:, -1, :]

        # Temperature controls sampling randomness.
        logits = logits / temperature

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
# 6. INTERACTIVE CHAT LOOP
# ============================================================

def main():

    print("=" * 60)
    print("                 MINILLM CHAT")
    print("=" * 60)

    print("\nLoading trained model...")

    model = load_model()

    print("Model loaded successfully!")
    print("Device:", device)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Vocabulary size:", vocab_size)
    print("Context length:", CONTEXT_LENGTH)

    print("\nThis model generates text continuations.")
    print("It is not yet trained to answer general questions.")
    print("\nCommands:")
    print("  /temp 0.7    Change temperature")
    print("  /tokens 50   Change generated token count")
    print("  /help        Show commands")
    print("  exit         Quit")
    print("\nTry prompts such as: the cat, the dog, the cat played")

    temperature = DEFAULT_TEMPERATURE
    max_new_tokens = DEFAULT_NEW_TOKENS

    while True:

        try:
            prompt = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not prompt:
            continue

        if prompt.lower() == "exit":
            print("Goodbye!")
            break

        if prompt.lower() == "/help":
            print("\nCommands:")
            print("  /temp 0.7    Set temperature")
            print("  /tokens 50   Set number of new characters")
            print("  /help        Show help")
            print("  exit         Quit")
            continue

        if prompt.lower().startswith("/temp "):

            try:
                new_temperature = float(prompt.split(maxsplit=1)[1])

                if not math.isfinite(new_temperature) or new_temperature <= 0:
                    print("Temperature must be a finite number greater than zero.")
                    continue

                temperature = new_temperature

                print(f"Temperature set to {temperature}")

            except ValueError:
                print("Usage: /temp 0.7")

            continue

        if prompt.lower().startswith("/tokens "):

            try:
                new_count = int(prompt.split(maxsplit=1)[1])

                if not 1 <= new_count <= 500:
                    print("Choose a token count from 1 to 500.")
                    continue

                max_new_tokens = new_count

                print(f"Generation length set to {max_new_tokens}")

            except ValueError:
                print("Usage: /tokens 50")

            continue

        try:
            output = generate(
                model,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature
            )

            # Remove the original prompt to display only the continuation.
            continuation = output[len(prompt):]

            print("\nMiniLLM:", continuation)

        except ValueError as error:
            print("\nInput error:", error)


if __name__ == "__main__":
    main()