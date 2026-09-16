from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever
from sentence_transformers import CrossEncoder
from load_and_chunk import load_and_chunk
chunks = load_and_chunk("sample.pdf")  
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 3

hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.5, 0.5]
)
# Cross-encoder model for re-ranking — small, fast, well-tested for this exact use case
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
def rerank(query, documents, top_n=3):
    """
    Takes the hybrid retriever's candidate chunks and re-scores them
    using the cross-encoder, which looks at (query, chunk) together
    instead of comparing separate embeddings.
    """
    # Build (query, chunk_text) pairs — one per candidate
    pairs = [[query, doc.page_content] for doc in documents]

    # Cross-encoder scores each pair — higher score = more relevant
    scores = reranker.predict(pairs)

    # Attach scores to their documents, then sort by score descending
    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return scored_docs[:top_n]


print(f"Stored {len(chunks)} chunks in Chroma vector store!")
print("Saved to folder: ./chroma_db")

if __name__ == "__main__":
    query = "what is the SQL warehouse limit"

    print(f"\n=== HYBRID (pre-rerank) results for: '{query}' ===")
    hybrid_results = hybrid_retriever.invoke(query)
    for i, doc in enumerate(hybrid_results):
        contains_answer = "SQL warehouse" in doc.page_content
        print(f"\n--- Hybrid Result {i+1} | contains 'SQL warehouse': {contains_answer} ---")
        print(doc.page_content[:200])

    print(f"\n=== RE-RANKED results for: '{query}' ===")
    reranked_results = rerank(query, hybrid_results)
    for i, (doc, score) in enumerate(reranked_results):
        contains_answer = "SQL warehouse" in doc.page_content
        print(f"\n--- Re-ranked Result {i+1} | score: {score:.4f} | contains 'SQL warehouse': {contains_answer} ---")
        print(doc.page_content[:200])