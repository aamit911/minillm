# minillm
Progressive MiniLLM, embeddings, semantic search, and RAG learning workspace
# MiniLLM Learning Workspace

This repository contains an end-to-end educational progression for building and understanding small language models, embeddings, semantic search, retrieval-augmented generation, and RAG product decisions.

## What We Created

- Character-level MiniGPT lessons using PyTorch.
- Transformer foundations: embeddings, attention, feed-forward networks, training, regularization, learning rates, and checkpoints.
- Semantic embedding lessons using manual vectors and trainable embedding layers.
- Cosine similarity and Euclidean distance comparisons.
- Document and sentence embedding exercises.
- Semantic search implementation and evaluation.
- Document dataset and chunking experiments.
- A simple MiniLLM chat application that loads a trained checkpoint.
- A Stage 4 RAG curriculum covering lessons 39–50.

## Repository Structure

```text
lesson02.py ... lesson23.py          Foundations through transformer training
lesson24_embedding_vectors...        Embedding fundamentals
lesson25_token_embeddings...         Token versus semantic embeddings
lesson26_building_a_trainable...     Trainable embedding layer
lesson27_training_word_embeddings.py Embedding training
lesson28_cosine_similarity...        Distance metrics
lesson29_*.py                        Cosine similarity and ranking
lesson30_*.py                        Sentence embeddings
lesson31_*.py                        Embedding evaluation and limitations
lesson32_*.py                        Saving and loading embeddings
lesson33_understanding_semantic_search.py
lesson34_creating_a_document_dataset.py
lesson35_converting_documents_to_embeddings.py
lesson36_retrieving_similar_documents.py
lesson37_building_a_semantic_search_engine.py
lesson38_evaluating_semantic_search.py
lesson43_document_chunking.py        Chunking strategies
minillm_chat.py                      Character-level chat interface
Stage_4_RAG_Curriculum.md            Lessons 39–50 RAG curriculum
document_dataset.json                Customer-support-style document dataset
document_embeddings.npz              Precomputed document embeddings
embedding_metadata.json              Embedding metadata
lesson*_model.pth                    Saved training checkpoints
```

## Learning Progression

### Foundations

Lessons 02–23 develop language-model fundamentals with character-level data and small PyTorch transformer implementations.

### Embeddings and Search

Lessons 24–38 introduce semantic representations, distance metrics, embedding training, sentence embeddings, retrieval, and search evaluation.

### Chunking and RAG

Lesson 43 demonstrates paragraph, fixed-size, and overlap chunking. `Stage_4_RAG_Curriculum.md` defines the proposed curriculum for lessons 39–50.

## Run a Lesson

Create an environment and install the packages required by the selected lesson:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch numpy transformers sentence-transformers pandas
```

Run an individual script:

```powershell
python lesson38_evaluating_semantic_search.py
```

## Run MiniLLM Chat

The chat script loads the Lesson 22 checkpoint:

```powershell
python minillm_chat.py
```

The checkpoint must remain alongside the script. The script is intended to demonstrate loading and sampling from a locally trained character-level MiniGPT.

## Available Data and Models

- `document_dataset.json`: text documents for retrieval exercises.
- `document_embeddings.npz`: precomputed document vectors.
- `embedding_metadata.json`: metadata for embedding records.
- `lesson*_model.pth` and `lesson*_best_model.pth`: saved PyTorch checkpoints.
- `lesson43_chunks.json`: generated chunk examples.

## Notes

- Run scripts from this repository directory so relative checkpoint and dataset paths resolve correctly.
- GPU acceleration is optional; scripts fall back to CPU where implemented.
- Some later lessons require Hugging Face model downloads and network access.
- Duplicate `lesson21 - Copy (*.py)` files are retained only if they existed in the source workspace.
