import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. Multi-head causal self-attention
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
        scores = scores / (self.head_size ** 0.5)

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


# ==========================================
# 2. Feed-forward network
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
# 3. Transformer block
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

        x = x + self.attention(self.ln1(x))

        x = x + self.feed_forward(self.ln2(x))

        return x


# ==========================================
# 4. Complete MiniGPT model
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

        batch_size, sequence_length = token_ids.shape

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


# ==========================================
# 5. Load the saved checkpoint
# ==========================================

checkpoint = torch.load(
    "lesson14_model.pth",
    map_location="cpu",
    weights_only=False
)

model = MiniGPT(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    num_heads=checkpoint["num_heads"],
    context_length=checkpoint["context_length"],
    num_layers=checkpoint["num_layers"]
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

context_length = checkpoint["context_length"]
vocab_size = checkpoint["vocab_size"]

print("=" * 50)
print("MiniGPT loaded successfully!")
print("=" * 50)

print("Vocabulary size:", vocab_size)
print("Embedding dimension:", checkpoint["embedding_dim"])
print("Attention heads:", checkpoint["num_heads"])
print("Context length:", context_length)
print("Transformer layers:", checkpoint["num_layers"])

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)


# ==========================================
# 6. Encode and decode text
# ==========================================

def encode(text):

    unknown_characters = sorted(set(text) - set(stoi))

    if unknown_characters:
        raise ValueError(
            f"Characters not in the vocabulary: {unknown_characters}"
        )

    return [stoi[character] for character in text]


def decode(token_ids):

    return "".join(itos[int(token_id)] for token_id in token_ids)


# ==========================================
# 7. Generate text
# ==========================================

@torch.no_grad()
def generate(prompt, max_new_tokens=100):

    model.eval()

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    token_ids = encode(prompt)

    if len(token_ids) > context_length:
        raise ValueError(
            f"Prompt must contain at most {context_length} characters."
        )

    context = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    for _ in range(max_new_tokens):

        # Retain the most recent characters within the context window.
        context_crop = context[:, -context_length:]

        # Predict logits for every position.
        logits = model(context_crop)

        # Select logits for the final position.
        next_token_logits = logits[:, -1, :]

        # Convert logits to probabilities.
        probabilities = F.softmax(
            next_token_logits,
            dim=-1
        )

        # Sample the next character.
        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        # Append the new character to the sequence.
        context = torch.cat(
            [context, next_token],
            dim=1
        )

    return decode(context[0].tolist())


# ==========================================
# 8. Generate text from different prompts
# ==========================================

prompts = [
    "the cat",
    "the dog",
    "the cat sat"
]

for prompt in prompts:

    print("\n" + "=" * 50)
    print("Prompt:", repr(prompt))
    print("-" * 50)

    generated_text = generate(
        prompt,
        max_new_tokens=80
    )

    print(generated_text)


# ==========================================
# 9. Interactive text generation
# ==========================================

print("\n" + "=" * 50)
print("Interactive MiniGPT")
print("Type a prompt or type 'exit' to stop.")
print("=" * 50)

while True:

    prompt = input("\nEnter your prompt: ")

    if prompt.strip().lower() == "exit":
        print("Goodbye!")
        break

    if not prompt:
        print("Please enter a prompt.")
        continue

    try:
        generated_text = generate(
            prompt,
            max_new_tokens=100
        )

        print("\nGenerated text:")
        print(generated_text)

    except ValueError as error:
        print("Error:", error)