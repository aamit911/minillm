# Lesson 30: How Changing the Query Changes Document Ranking
#
# Goal:
# Understand how different user queries produce different
# document rankings using cosine similarity.
#
# Important:
# All vectors in this lesson are manually designed.
# This is a learning demonstration, not a real semantic
# embedding system.

import torch
import torch.nn.functional as F


# --------------------------------------------------
# 1. Define our document collection
# --------------------------------------------------

documents = [
    {
        "id": 1,
        "text": "CAT exam preparation strategies",
    },
    {
        "id": 2,
        "text": "How to care for a pet cat",
    },
    {
        "id": 3,
        "text": "MBA college admission requirements",
    },
    {
        "id": 4,
        "text": "Quantitative aptitude practice for CAT",
    },
    {
        "id": 5,
        "text": "Training a pet dog",
    },
]


# --------------------------------------------------
# 2. Define the document vectors
# --------------------------------------------------
#
# Dimensions:
# 0 = CAT exam relevance
# 1 = MBA admission relevance
# 2 = Pet-care relevance
# 3 = General aptitude relevance
#
# These vectors are manually designed.

document_vectors = {
    1: torch.tensor([0.9, 0.7, 0.0, 0.6]),
    2: torch.tensor([0.0, 0.0, 1.0, 0.0]),
    3: torch.tensor([0.2, 1.0, 0.0, 0.1]),
    4: torch.tensor([0.8, 0.2, 0.0, 1.0]),
    5: torch.tensor([0.0, 0.0, 0.8, 0.0]),
}


# --------------------------------------------------
# 3. Define three queries and their vectors
# --------------------------------------------------

queries = [
    {
        "text": "How should I prepare for the CAT MBA entrance exam?",
        "vector": torch.tensor([0.9, 0.8, 0.0, 0.7]),
    },
    {
        "text": "How do I take care of my pet cat?",
        "vector": torch.tensor([0.0, 0.0, 1.0, 0.0]),
    },
    {
        "text": "What are the requirements for MBA college admission?",
        "vector": torch.tensor([0.2, 1.0, 0.0, 0.1]),
    },
]


# --------------------------------------------------
# 4. Create a function to rank documents
# --------------------------------------------------

def rank_documents(query_vector):

    results = []

    for document in documents:

        document_id = document["id"]
        document_text = document["text"]

        doc_vector = document_vectors[document_id]

        similarity = F.cosine_similarity(
            query_vector.unsqueeze(0),
            doc_vector.unsqueeze(0),
        ).item()

        results.append(
            {
                "id": document_id,
                "text": document_text,
                "similarity": similarity,
            }
        )

    # Highest similarity first
    results.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return results


# --------------------------------------------------
# 5. Test all three queries
# --------------------------------------------------

for query_number, query in enumerate(queries, start=1):

    print("\n" + "=" * 70)
    print(f"QUERY {query_number}")
    print("=" * 70)

    print(f"User query: {query['text']}")

    ranked_results = rank_documents(query["vector"])

    print("\nRanked documents:\n")

    for rank, result in enumerate(ranked_results, start=1):

        print(
            f"{rank}. {result['text']} "
            f"| Similarity: {result['similarity']:.4f}"
        )

    print("\nTop result:")
    print(f"Document: {ranked_results[0]['text']}")
    print(
        f"Similarity: "
        f"{ranked_results[0]['similarity']:.4f}"
    )


# --------------------------------------------------
# 6. Final lesson
# --------------------------------------------------

print("\n" + "=" * 70)
print("KEY LEARNING")
print("=" * 70)

print(
    "Changing the query vector can change the document ranking."
)

print(
    "The same document collection can serve different user needs."
)

print(
    "Our vectors are manually designed. A real semantic search "
    "system uses an embedding model to generate vectors from text."
)