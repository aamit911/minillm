# Stage 4 — Retrieval-Augmented Generation (RAG)
## Learning Curriculum — Lessons 39–50

**Status:** Proposed syllabus for approval  
**Purpose:** Learn RAG as both a technical system and an AI Product Manager capability.  
**Learning approach:** Teach → example → implement → test → assess → connect to PM interviews.

---

## 1. Learning objectives

By the end of this stage, the learner should be able to:

1. Explain what RAG is, why it is used, and what problems it does and does not solve.
2. Explain the components and data flow of a RAG architecture.
3. Build a working RAG application in Python.
4. Explain how retrieved documents become context for an LLM.
5. Diagnose retrieval failures separately from generation failures.
6. Evaluate retrieval quality, answer quality, and end-to-end performance.
7. Make product decisions involving accuracy, latency, cost, security, and user experience.
8. Explain RAG design choices confidently in Product Manager interviews.

## 2. Curriculum

### Module A — RAG fundamentals and architecture

| Lesson | Topic | Scope |
|---|---|---|
| 39 | Understanding RAG | What RAG is; why it exists; limitations of standalone LLMs; knowledge limitations; how retrieval can provide relevant external information. |
| 40 | RAG Architecture | User query → retrieval → context construction → LLM → generated answer; responsibilities of each component and the end-to-end data flow. |
| 41 | Retrieval vs. Generation | Difference between finding information and generating an answer; retrieval relevance, context relevance, and answer quality; how failures differ. |

**Module outcome:** Explain and draw a RAG architecture without assistance.

### Module B — Building a working RAG application

| Lesson | Topic | Scope |
|---|---|---|
| 42 | Preparing Documents for RAG | Document ingestion, text extraction, document structure, metadata, data preparation, and source-of-truth handling. |
| 43 | Document Chunking | Why chunking is needed; fixed-size, sentence-based, and paragraph-based chunking; chunk overlap; chunk-size trade-offs. |
| 44 | Building the Retrieval Pipeline | Embedding chunks; storing vectors; retrieving relevant chunks; Top-K; similarity thresholds; metadata filtering. |
| 45 | Context Construction and Prompting | Combining retrieved chunks; context limits; prompt templates; grounding instructions; handling missing or conflicting information. |
| 46 | Connecting an LLM to RAG | Integrating an LLM; passing retrieved context; generating answers; source references; unsupported questions and abstention. |

**Module outcome:** Build a working customer-support RAG application using the existing 15-document dataset.

### Module C — RAG evaluation and optimization

| Lesson | Topic | Scope |
|---|---|---|
| 47 | Evaluating RAG Systems | Retrieval quality vs. generation quality; context relevance; groundedness; faithfulness; factuality; answer relevance; end-to-end evaluation. |
| 48 | RAG Optimization | Chunk-size and Top-K tuning; embedding model selection; reranking; hybrid search; latency and cost optimization. |
| 49 | RAG Failure Analysis | Missing documents; incorrect retrieval; irrelevant context; hallucinations; conflicting documents; unsupported questions; failure diagnosis. |

**Module outcome:** Identify where and why a RAG system is failing, rather than treating every incorrect answer as the same problem.

### Module D — RAG product management

| Lesson | Topic | Scope |
|---|---|---|
| 50 | RAG Product Design and Trade-offs | User experience; confidence and uncertainty; citations; abstention; human escalation; privacy; access control; latency; cost; business metrics and launch decisions. |

**Module outcome:** Design, launch, measure, and improve a RAG-powered product, and explain the trade-offs in an interview.

---

## 3. Application to build

### Customer Support RAG Assistant

We will extend the existing Semantic Search project rather than rebuild it.

| Component | Existing foundation |
|---|---|
| Document dataset | `document_dataset.json` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimension | 384 |
| Document embeddings | `document_embeddings.npz` |
| Embedding metadata | `embedding_metadata.json` |
| Semantic search | Implemented in Stage 3 |
| Search evaluation | Introduced in Stage 3 |

We will add the RAG components:

```text
USER QUESTION
     |
     v
QUERY EMBEDDING
     |
     v
SEMANTIC RETRIEVAL
     |
     v
RELEVANT DOCUMENT CHUNKS
     |
     v
CONTEXT CONSTRUCTION
     |
     v
PROMPT TEMPLATE + USER QUESTION
     |
     v
LLM GENERATION
     |
     v
ANSWER + SOURCE REFERENCES
     |
     v
USER RESPONSE
```

The initial design will reuse the local embedding model and connect an LLM for answer generation. Ollama/Qwen3 4B may be used if its local availability and API are verified before implementation.

**Important distinction:** Semantic Search retrieves documents. RAG uses retrieved information as context for an LLM to generate an answer. They are related, but they are not the same system.

## 4. Mandatory concepts

These concepts are part of the curriculum and must not be silently skipped:

| Concept | Why it matters |
|---|---|
| Document ingestion | Gets source information into a form the system can process. |
| Chunking | Poor chunking can produce incomplete or irrelevant context. |
| Chunk overlap | Can preserve information that crosses chunk boundaries. |
| Metadata filtering | Restricts retrieval by attributes such as category, source, or access permissions. |
| Top-K | Controls how many candidate chunks are retrieved or passed to later stages. |
| Similarity threshold | Can help reject weak matches, but must be calibrated against evaluation data. |
| Context window | Limits how much input the LLM can process in a request. |
| Prompt grounding | Directs the LLM to answer using the supplied evidence. It does not guarantee factuality. |
| Hallucination | The LLM may produce unsupported information even when context is supplied. |
| Citations | Let users trace claims to source documents or chunks. |
| Abstention | Allows the system to say that available evidence is insufficient. |
| Reranking | Reorders retrieved candidates using a relevance-focused scoring model. |
| Hybrid search | Combines lexical/keyword retrieval with semantic retrieval. |
| Access control | Ensures users retrieve only information they are authorized to see. |

Each concept must be explained with an example before implementation or assessment.

## 5. Evaluation plan

We will evaluate retrieval, generation, and the end-to-end product separately.

### A. Retrieval evaluation

Reuse and extend Stage 3 metrics:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- NDCG where graded relevance labels are available
- Retrieval latency
- Context relevance

### B. Generation evaluation

Evaluate:

- Answer correctness
- Answer relevance
- Groundedness / faithfulness to retrieved context
- Factuality
- Hallucination or unsupported-claim rate
- Citation correctness
- Appropriate abstention

### C. End-to-end evaluation

Measure whether the application resolves the user's question correctly and safely.

Example question: **“My package has not arrived. What should I do?”**

The system should:

1. Retrieve the relevant delivery information.
2. Pass the retrieved evidence to the LLM.
3. Generate an answer supported by that evidence.
4. Reference the supporting source.
5. Avoid inventing a delivery guarantee or policy that is absent from the source.

A successful retrieval does not, by itself, prove that the generated answer is correct.

The evaluation dataset must include normal, ambiguous, unsupported, and conflicting-evidence questions. A small demonstration set is useful for learning but is not sufficient evidence of production quality.

## 6. Product Manager interview preparation

Across the lessons, practise answering:

1. What problem does RAG solve?
2. When would you choose RAG over fine-tuning, prompting alone, or conventional search?
3. How would you reduce hallucinations in a RAG application?
4. What would you investigate if retrieval quality were good but answer quality were poor?
5. How would you optimize RAG latency?
6. How would you reduce the cost of a RAG system?
7. How would you handle documents containing conflicting information?
8. How would you prevent users from retrieving documents they are not authorized to access?
9. What metrics would you track after launching a RAG-powered customer-support assistant?
10. How would you decide whether to build RAG or use a conventional search experience?

Each lesson must include a relevant product decision or interview question, not just technical definitions.

## 7. Learning and execution rules

1. **Fixed sequence:** Lessons 39–50 remain in this order unless we explicitly agree to a change.
2. **Concept before code:** Explain the concept and give an example before implementation.
3. **One lesson at a time:** Do not jump ahead or combine lessons without agreement.
4. **Exact filenames:** State the filename for every coding exercise before providing code.
5. **Complete scripts:** Provide complete, ready-to-run scripts rather than unexplained fragments.
6. **Local execution:** The learner runs the code and shares the actual terminal output; review that output before proceeding.
7. **Conceptual assessment:** Include questions or a practical challenge in every lesson.
8. **PM connection:** Include relevant product decisions and interview practice in every lesson.
9. **No unnecessary frameworks:** Teach the underlying mechanics before introducing frameworks.
10. **Accurate progress tracking:** Mark a lesson execution-verified only after reviewing its actual output. Conceptual completion and execution verification are separate statuses.
11. **No silent scope changes:** Discuss and agree on any addition, removal, or reordering before changing this curriculum.

## 8. Explicitly out of scope for this stage

Do not turn this stage into a course on:

- Building an LLM from scratch.
- Training a new embedding model.
- Building a production-scale distributed vector database.
- Agent orchestration or MCP.
- Fine-tuning an LLM.

These can be covered in separate stages if needed.

## 9. Definition of completion

Stage 4 is complete when:

- A working RAG application has been built and tested.
- The learner can explain the complete architecture.
- The learner can trace a query through retrieval, context construction, and generation.
- Retrieval and generation are evaluated independently.
- Common failure cases can be demonstrated and diagnosed.
- The learner can explain key product and engineering trade-offs in an interview.

---

## Progress tracker

| Lesson | Topic | Concept status | Execution status |
|---|---|---|---|
| 39 | Understanding RAG | Not started | Not applicable |
| 40 | RAG Architecture | Not started | Not applicable |
| 41 | Retrieval vs. Generation | Not started | Not applicable |
| 42 | Preparing Documents for RAG | Not started | Not started |
| 43 | Document Chunking | Not started | Not started |
| 44 | Building the Retrieval Pipeline | Not started | Not started |
| 45 | Context Construction and Prompting | Not started | Not started |
| 46 | Connecting an LLM to RAG | Not started | Not started |
| 47 | Evaluating RAG Systems | Not started | Not started |
| 48 | RAG Optimization | Not started | Not started |
| 49 | RAG Failure Analysis | Not started | Not started |
| 50 | RAG Product Design and Trade-offs | Not started | Not applicable |

**Curriculum status:** Proposed. Begin Lesson 39 only after the learner explicitly approves this syllabus.
