import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter


# ============================================================
# LESSON 31: EVALUATING EMBEDDING QUALITY
# ============================================================

torch.manual_seed(42)


# ============================================================
# 1. EVALUATION DATASET
# ============================================================

# Each query has:
# - One relevant sentence
# - One irrelevant sentence

evaluation_data = [
    {
        "query": "I love artificial intelligence",
        "positive": "I enjoy artificial intelligence",
        "negative": "I love playing cricket"
    },
    {
        "query": "I forgot my password",
        "positive": "I cannot access my account because I forgot my password",
        "negative": "The weather is sunny today"
    },
    {
        "query": "The delivery arrived late",
        "positive": "My order was delivered after the expected date",
        "negative": "How can I change my account password?"
    },
    {
        "query": "I want comfortable running shoes",
        "positive": "Lightweight athletic footwear for jogging",
        "negative": "A stainless steel kitchen cooking pot"
    }
]


# ============================================================
# 2. BUILD VOCABULARY
# ============================================================

all_sentences = []

for item in evaluation_data:
    all_sentences.append(item["query"])
    all_sentences.append(item["positive"])
    all_sentences.append(item["negative"])


vocabulary = {"<UNK>": 0}

for sentence in all_sentences:
    for word in sentence.lower().split():
        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)


print("=" * 65)
print("VOCABULARY")
print("=" * 65)

print(vocabulary)
print("Vocabulary size:", len(vocabulary))


# ============================================================
# 3. CREATE RANDOM EMBEDDING MODEL
# ============================================================

embedding_dimension = 8

embedding_layer = nn.Embedding(
    num_embeddings=len(vocabulary),
    embedding_dim=embedding_dimension
)


# ============================================================
# 4. CONVERT SENTENCES INTO EMBEDDINGS
# ============================================================

def create_sentence_embedding(sentence):

    tokens = sentence.lower().split()

    token_ids = [
        vocabulary.get(word, vocabulary["<UNK>"])
        for word in tokens
    ]

    token_ids = torch.tensor(token_ids)

    token_vectors = embedding_layer(token_ids)

    sentence_vector = torch.mean(token_vectors, dim=0)

    return sentence_vector


# ============================================================
# 5. CALCULATE COSINE SIMILARITY
# ============================================================

def calculate_similarity(sentence1, sentence2):

    vector1 = create_sentence_embedding(sentence1)
    vector2 = create_sentence_embedding(sentence2)

    similarity = F.cosine_similarity(
        vector1.unsqueeze(0),
        vector2.unsqueeze(0)
    )

    return similarity.item()


# ============================================================
# 6. EVALUATE POSITIVE AND NEGATIVE PAIRS
# ============================================================

positive_scores = []
negative_scores = []

correct_rankings = 0

print("\n" + "=" * 65)
print("EMBEDDING EVALUATION RESULTS")
print("=" * 65)


for index, item in enumerate(evaluation_data, start=1):

    query = item["query"]
    positive = item["positive"]
    negative = item["negative"]

    positive_score = calculate_similarity(query, positive)
    negative_score = calculate_similarity(query, negative)

    positive_scores.append(positive_score)
    negative_scores.append(negative_score)

    if positive_score > negative_score:
        correct_rankings += 1

    print(f"\nEvaluation Example {index}")

    print("Query:", query)

    print("Relevant candidate:", positive)
    print("Positive similarity:", round(positive_score, 4))

    print("Irrelevant candidate:", negative)
    print("Negative similarity:", round(negative_score, 4))

    if positive_score > negative_score:
        print("Ranking result: CORRECT")
    else:
        print("Ranking result: INCORRECT")


# ============================================================
# 7. CALCULATE EVALUATION METRICS
# ============================================================

average_positive_similarity = (
    sum(positive_scores) / len(positive_scores)
)

average_negative_similarity = (
    sum(negative_scores) / len(negative_scores)
)

pairwise_accuracy = (
    correct_rankings / len(evaluation_data)
) * 100


# ============================================================
# 8. DISPLAY FINAL SCORECARD
# ============================================================

print("\n" + "=" * 65)
print("FINAL EMBEDDING QUALITY SCORECARD")
print("=" * 65)

print(
    "Average positive similarity:",
    round(average_positive_similarity, 4)
)

print(
    "Average negative similarity:",
    round(average_negative_similarity, 4)
)

print(
    "Pairwise accuracy:",
    round(pairwise_accuracy, 2),
    "%"
)

print("\nInterpretation:")

if average_positive_similarity > average_negative_similarity:
    print("Relevant pairs have higher average similarity.")
else:
    print("Relevant pairs do NOT have higher average similarity.")

print(
    "\nCorrect rankings:",
    correct_rankings,
    "out of",
    len(evaluation_data)
)

print("\nIMPORTANT:")
print("These are randomly initialized embeddings.")
print("The results do not establish semantic understanding.")
print("A larger, representative evaluation dataset is needed.")