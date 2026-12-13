# Intelligent Document Q&A System

An intelligent document question-answering system that lets you ask questions about a PDF and receive answers grounded in the document content.

## Features

- Loads and semantically chunks PDF content.
- Uses Hugging Face embeddings with Chroma for vector search.
- Uses BM25 keyword retrieval alongside vector retrieval.
- Combines both retrieval methods with an ensemble retriever.
- Reranks retrieved chunks with a cross-encoder.
- Supports follow-up questions using lightweight chat history.
- Boosts results for questions about numbered projects.
- Uses Groq for answer generation.
- Checks generated answers against the retrieved document context.
- Returns `I don't know.` when an answer is not supported by the PDF.

## Technology

- Python
- LangChain retrievers and Hugging Face sentence-transformer embeddings
- Chroma for vector search and BM25 for keyword search
- Cross-encoder reranking
- Groq for answer generation
- `pypdf` for extracting PDF text

## How it works

```text
sample.pdf
    |
    v
load_and_chunk.py
    |
    +--> Chroma vector search
    +--> BM25 keyword search
		|
		v
	Ensemble retrieval
		|
		v
	Cross-encoder reranking
		|
		v
	Groq answer generation
		|
		v
	Groundedness guardrail
```

## Project files

- `qa_app.py` - Main interactive document Q&A application.
- `load_and_chunk.py` - Loads the PDF and creates semantic chunks.
- `build_vectorstore.py` - Builds the local Chroma vector store.
- `sample.pdf` - PDF document used as the source knowledge base.
- `.env.example` - Template for required API credentials.
- `.gitignore` - Keeps credentials and local generated files out of Git.

## Requirements

- Python 3.10 or newer
- A Groq API key
- A Hugging Face token, if required by the selected embedding model

Install the Python packages used by the project:

```powershell
pip install python-dotenv langchain-huggingface langchain-chroma langchain-groq langchain-community langchain-experimental langchain-classic sentence-transformers pypdf rank-bm25
```

## Configuration

Create a local `.env` file from the template:

```powershell
Copy-Item .env.example .env
```

Add your credentials to `.env`:

```text
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_hugging_face_token
```

Never commit `.env` or paste real API keys into source files. The file is excluded by `.gitignore`.

## Run the project

1. Build the local vector store:

   ```powershell
   python build_vectorstore.py
   ```

2. Start the interactive Q&A application:

   ```powershell
   python qa_app.py
   ```

3. Ask questions about `sample.pdf` and type `exit` to stop.

The first run may download embedding and reranking models. The generated `chroma_db/` directory is local runtime data and is intentionally excluded from the repository.

## Answering strategy

For a normal question, the application retrieves relevant chunks using both semantic and keyword search. It then reranks those chunks, sends the selected context to the language model, and checks whether the generated answer is supported by that context.

Summary questions use all available document chunks so the response can describe the complete PDF. Conversation history is used only to resolve follow-up references such as `it`, `that`, or `they`.

## Security

API credentials are required to run the application but are not part of the repository. If a key is ever exposed, revoke it and generate a replacement immediately.