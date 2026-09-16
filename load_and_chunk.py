from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings


def load_and_chunk(pdf_path="sample.pdf"):
    # Step 1: Load the PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # Step 2: Join all pages into one text block
    # (so semantic chunker can see across page breaks, not just within a page)
    full_text = "\n\n".join([doc.page_content for doc in docs])

    # Step 3: Set up embedding model (used to measure meaning-similarity between sentences)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Step 4: Semantic chunker — splits where meaning shifts, not at a fixed character count
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95
    )
    chunks = splitter.create_documents([full_text])
    return chunks
if __name__ == "__main__":
    chunks = load_and_chunk()
    print(f"Total chunks created: {len(chunks)}")
    print(f"First chunk preview:\n{chunks[0].page_content}")