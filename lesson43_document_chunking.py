import json
from pathlib import Path
from transformers import AutoTokenizer


# ============================================================
# LESSON 43 - DOCUMENT CHUNKING
#
# Strategy 1: Paragraph-based chunking
# Strategy 2: Fixed-size chunking
# Strategy 3: Fixed-size chunking with overlap
#
# ============================================================


print("=" * 80)
print("LESSON 43 - ADVANCED DOCUMENT CHUNKING")
print("=" * 80)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR / "document_dataset.json"
OUTPUT_FILE = BASE_DIR / "lesson43_chunks.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 100
OVERLAP_SIZE = 20


# ============================================================
# 2. LOAD TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

if not tokenizer.is_fast:
    raise RuntimeError(
        "A fast tokenizer is required for preserving source text."
    )

print("Tokenizer loaded successfully.")


# ============================================================
# 3. LOAD ORIGINAL DATASET
# ============================================================

print("\nLoading original dataset...")

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

print("Original documents loaded:", len(documents))


# ============================================================
# 4. CREATE A LONG SAMPLE POLICY DOCUMENT
# ============================================================

# This is a synthetic educational example.
# It is NOT added to the original customer-support dataset.

sample_document = {

    "id": "SAMPLE001",

    "title": "Comprehensive Return and Refund Policy",

    "category": "Returns",

    "content": """

RETURN POLICY

Standard Returns:

Customers can return eligible products within 30 days
of purchase. Products must be unused and returned in
their original packaging. Customers must provide the
original purchase invoice when submitting a return request.

Return Eligibility:

Products must be in their original condition. Products
showing signs of physical damage caused by customers
may not qualify for a standard return. All returned
products are subject to quality inspection before approval.

Electronics Exceptions:

Electronics products have a separate return period of
15 days from the date of purchase. Customers must provide
the original invoice and all accessories supplied with
the product. Products showing physical damage or signs
of unauthorized modification may not qualify for return.

Damaged Product Exceptions:

Customers who receive a damaged product should report
the issue to customer support within 48 hours of delivery.
Customers must provide photographs showing the damage
and the original packaging. The support team will review
the evidence before approving a replacement or refund.

Return Request Process:

Customers can initiate a return request through the
order management section of their account. The customer
must select the relevant order and provide a reason for
the return. Once submitted, the request will be reviewed
by the customer support team.

Refund Processing:

Approved refunds are processed to the original payment
method. Refund processing begins after the returned
product passes quality inspection. The actual time taken
for the refund to appear depends on the bank or payment
provider.

Refund Exceptions:

Shipping charges are not refundable unless the return
is caused by an error attributable to the company.
Promotional discounts may be deducted when calculating
the final refund amount according to the applicable
promotion terms.

Customer Support:

Customers can contact customer support if they need
assistance with a return or refund request. Customers
should provide their order ID and relevant supporting
documents when contacting the support team.

"""

}


# ============================================================
# 5. VALIDATE DOCUMENTS
# ============================================================

required_fields = [
    "id",
    "title",
    "category",
    "content"
]

for document in documents + [sample_document]:

    for field in required_fields:

        if field not in document:

            raise ValueError(
                f"Missing field {field} in "
                f"{document.get('id', 'UNKNOWN')}"
            )

print("Document validation successful.")


# ============================================================
# 6. TOKEN COUNT FUNCTION
# ============================================================

def count_tokens(text):

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )


# ============================================================
# 7. CREATE CHUNK OBJECT
# ============================================================

def create_chunk(document, index, content, strategy):

    return {

        "chunk_id": (
            f"{document['id']}_{strategy}_{index:03d}"
        ),

        "document_id": document["id"],

        "title": document["title"],

        "category": document["category"],

        "chunk_index": index,

        "chunking_strategy": strategy,

        "token_count": count_tokens(content),

        "content": content.strip()

    }


# ============================================================
# 8. STRATEGY 1 - PARAGRAPH-BASED CHUNKING
# ============================================================

def is_heading(text):

    text = text.strip()

    if not text:
        return False

    # Detect headings ending with a colon.
    if text.endswith(":"):
        return True

    # Detect short uppercase headings.
    if text.isupper() and len(text) < 100:
        return True

    return False


def paragraph_chunking(document):

    content = document["content"].strip()

    raw_paragraphs = [
        paragraph.strip()
        for paragraph in content.split("\n\n")
        if paragraph.strip()
    ]

    structured_paragraphs = []

    index = 0

    while index < len(raw_paragraphs):

        current = raw_paragraphs[index]

        # Keep heading attached to the following paragraph.
        if is_heading(current) and index + 1 < len(raw_paragraphs):

            combined = current + "\n" + raw_paragraphs[index + 1]

            structured_paragraphs.append(combined)

            index += 2

        else:

            structured_paragraphs.append(current)

            index += 1

    chunks = []

    for index, paragraph in enumerate(
        structured_paragraphs,
        start=1
    ):

        chunks.append(
            create_chunk(
                document,
                index,
                paragraph,
                "paragraph"
            )
        )

    return chunks


# ============================================================
# 9. GET TOKEN OFFSETS
# ============================================================

def get_token_offsets(text):

    result = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True
    )

    return result["offset_mapping"]


# ============================================================
# 10. STRATEGY 2 - FIXED-SIZE CHUNKING
# ============================================================

def fixed_size_chunking(document):

    content = document["content"]

    offsets = get_token_offsets(content)

    chunks = []

    chunk_index = 1

    for start in range(0, len(offsets), CHUNK_SIZE):

        end = min(
            start + CHUNK_SIZE,
            len(offsets)
        )

        start_char = offsets[start][0]

        end_char = offsets[end - 1][1]

        chunk_text = content[start_char:end_char]

        if chunk_text.strip():

            chunks.append(
                create_chunk(
                    document,
                    chunk_index,
                    chunk_text,
                    "fixed"
                )
            )

            chunk_index += 1

    return chunks


# ============================================================
# 11. STRATEGY 3 - FIXED-SIZE CHUNKING WITH OVERLAP
# ============================================================

def fixed_size_overlap_chunking(document):

    content = document["content"]

    offsets = get_token_offsets(content)

    chunks = []

    step_size = CHUNK_SIZE - OVERLAP_SIZE

    if step_size <= 0:

        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunk_index = 1

    start = 0

    while start < len(offsets):

        end = min(
            start + CHUNK_SIZE,
            len(offsets)
        )

        start_char = offsets[start][0]

        end_char = offsets[end - 1][1]

        chunk_text = content[start_char:end_char]

        if chunk_text.strip():

            chunks.append(
                create_chunk(
                    document,
                    chunk_index,
                    chunk_text,
                    "overlap"
                )
            )

            chunk_index += 1

        if end == len(offsets):
            break

        start += step_size

    return chunks


# ============================================================
# 12. PROCESS ORIGINAL DOCUMENTS
# ============================================================

print("\nProcessing original customer-support documents...")

original_chunks = []

for document in documents:

    original_chunks.extend(
        paragraph_chunking(document)
    )

print("Original dataset paragraph chunks:", len(original_chunks))


# ============================================================
# 13. PROCESS LONG SAMPLE DOCUMENT
# ============================================================

print("\nProcessing long sample policy document...")

paragraph_chunks = paragraph_chunking(sample_document)

fixed_chunks = fixed_size_chunking(sample_document)

overlap_chunks = fixed_size_overlap_chunking(sample_document)


# ============================================================
# 14. DISPLAY CHUNKING COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("CHUNKING STRATEGY COMPARISON")
print("=" * 80)

print("Sample document:", sample_document["title"])

print(
    "\nTotal source tokens:",
    count_tokens(sample_document["content"])
)

print("\nParagraph-based chunks:", len(paragraph_chunks))

print("Fixed-size chunks:", len(fixed_chunks))

print("Fixed-size chunks with overlap:", len(overlap_chunks))


# ============================================================
# 15. DISPLAY INDIVIDUAL CHUNKS
# ============================================================

def display_chunks(strategy_name, chunks):

    print("\n" + "=" * 80)

    print(strategy_name)

    print("=" * 80)

    for chunk in chunks:

        print("\nChunk ID:", chunk["chunk_id"])

        print("Token count:", chunk["token_count"])

        print("Content:\n")

        print(chunk["content"])

        print("-" * 60)


display_chunks(
    "PARAGRAPH-BASED CHUNKING",
    paragraph_chunks
)

display_chunks(
    "FIXED-SIZE CHUNKING",
    fixed_chunks
)

display_chunks(
    "FIXED-SIZE CHUNKING WITH OVERLAP",
    overlap_chunks
)


# ============================================================
# 16. VERIFY OVERLAP
# ============================================================

print("\n" + "=" * 80)

print("OVERLAP VERIFICATION")

print("=" * 80)

if len(overlap_chunks) >= 2:

    first_chunk = overlap_chunks[0]["content"]

    second_chunk = overlap_chunks[1]["content"]

    first_offsets = get_token_offsets(first_chunk)

    second_offsets = get_token_offsets(second_chunk)

    first_token_count = len(first_offsets)

    second_token_count = len(second_offsets)

    print("First chunk token count:", first_token_count)

    print("Second chunk token count:", second_token_count)

    print(
        "Configured overlap:",
        OVERLAP_SIZE,
        "tokens"
    )

    print(
        "\nExpected shared source tokens:",
        OVERLAP_SIZE
    )

else:

    print("Not enough chunks to verify overlap.")


# ============================================================
# 17. SAVE RESULTS
# ============================================================

results = {

    "configuration": {

        "embedding_model": MODEL_NAME,

        "chunk_size": CHUNK_SIZE,

        "overlap_size": OVERLAP_SIZE

    },

    "original_document_count": len(documents),

    "original_dataset_chunks": original_chunks,

    "sample_document": sample_document,

    "paragraph_chunks": paragraph_chunks,

    "fixed_chunks": fixed_chunks,

    "overlap_chunks": overlap_chunks

}


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)

print("FINAL SUMMARY")

print("=" * 80)

print("Original documents:", len(documents))

print("Original dataset chunks:", len(original_chunks))

print("Sample document tokens:", count_tokens(sample_document["content"]))

print("Paragraph chunks:", len(paragraph_chunks))

print("Fixed-size chunks:", len(fixed_chunks))

print("Overlap chunks:", len(overlap_chunks))

print("\nOutput file:", OUTPUT_FILE.name)

print("\nLesson 43 advanced chunking completed!")
