import re
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from sentence_transformers import CrossEncoder
from load_and_chunk import load_and_chunk

# ---- Config ----
RETRIEVE_K = 8          
RERANK_TOP_N = 5       
PROJECT_BOOST = 10.0
ENSEMBLE_WEIGHTS = [0.5, 0.5]
PDF_PATH = "sample.pdf"
CHROMA_DIR = "./chroma_db"

# 1. ENV
load_dotenv()

# 2. EMBEDDINGS + CHROMA
print("Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embedding_model
)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVE_K})

# 3. CHUNKS + BM25
print("Loading PDF chunks...")
chunks = load_and_chunk(PDF_PATH)
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = RETRIEVE_K

# 4. HYBRID
hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=ENSEMBLE_WEIGHTS
)

# 5. RERANKER
print("Loading cross-encoder reranker...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def extract_project_number(query):
    match = re.search(r"\bproject\s+(\d+)\b", query, flags=re.IGNORECASE)
    return match.group(1) if match else None


def hybrid_rerank_retrieve(query: str):
    candidates = hybrid_retriever.invoke(query)
    if not candidates:
        return []

    # Dedupe
    seen, unique_candidates = set(), []
    for doc in candidates:
        content = doc.page_content.strip()
        if content not in seen:
            seen.add(content)
            unique_candidates.append(doc)

    # Cross-encoder scoring
    pairs = [[query, doc.page_content] for doc in unique_candidates]
    scores = reranker.predict(pairs)

    # Project-number boost
    project_number = extract_project_number(query)
    scored = []
    for doc, score in zip(unique_candidates, scores):
        final = float(score)
        if project_number and re.search(
            rf"\bproject\s+{project_number}\b",
            doc.page_content,
            flags=re.IGNORECASE
        ):
            final += PROJECT_BOOST
        scored.append((doc, final))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored[:RERANK_TOP_N]]


# 6. LLM (Groq — model name just happens to be from OpenAI's open-weights)
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


# 7. MEMORY HEURISTIC
def build_retrieval_query(question, chat_history):
    prev_q, prev_a = None, None
    for msg in reversed(chat_history):
        if prev_q is None and isinstance(msg, HumanMessage):
            prev_q = msg.content
        if prev_a is None and isinstance(msg, AIMessage):
            prev_a = msg.content
        if prev_q and prev_a:
            break

    if not prev_q:
        return question

    q = question.lower().strip()
    followup = re.search(
        r"\b(it|its|this|that|they|them|their|he|she|his|her|"
        r"what about|tell me more|explain more|more about|why|how)\b",
        q
    )
    if not followup:
        return question

    query = f"Previous user question: {prev_q}\n"
    if prev_a:
        query += f"Previous answer: {prev_a}\n"
    query += f"Current follow-up question: {question}"
    return query


# 8. SUMMARY DETECTOR
def is_document_summary_question(question):
    q = question.lower().strip()
    return any(p in q for p in [
        "what is in", "what's in", "summarize", "summarise",
        "summary of", "tell me about", "what does"
    ])


# 9. ANSWER PROMPT
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are an intelligent document question-answering assistant.
Answer using ONLY the supplied DOCUMENT CONTEXT.

RULES:
1. Use only information in DOCUMENT CONTEXT. Do not use outside knowledge.
2. Read the entire context before deciding an answer is missing.
3. If the answer or a reasonable summary is present, answer directly.
4. Only say exactly "I don't know." when the information is genuinely absent.
5. Conversation history is only for resolving references like "it"/"that"/"they".
   It must never override the document.
6. For questions about a numbered item (e.g. "Project 1"), answer that exact item.
"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", """
DOCUMENT CONTEXT:
{context}

USER QUESTION:
{input}

Answer the USER QUESTION using the DOCUMENT CONTEXT above.
""")
])

answer_chain = qa_prompt | llm


# 10. GUARDRAIL
guardrail_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a groundedness checker. Determine whether the GENERATED ANSWER
is supported by the DOCUMENT CONTEXT.
Return ONLY one word: SUPPORTED or UNSUPPORTED.
Use UNSUPPORTED if the answer contains important factual claims that
cannot be found or reasonably inferred from the context.
Do not answer the user's question yourself.
"""),
    ("human", """
DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

GENERATED ANSWER:
{answer}

Groundedness result:
""")
])

guardrail_chain = guardrail_prompt | llm


def check_groundedness(question, answer, context):
    if answer.strip().lower().startswith("i don't know"):
        return True
    try:
        result = guardrail_chain.invoke({
            "question": question,
            "answer": answer,
            "context": context
        })
        verdict = result.content.strip().upper()
        return not verdict.startswith("UNSUPPORTED")
    except Exception as error:
        print("[WARNING] Guardrail check failed:", error)
        return True


# 11. CHAT HISTORY
chat_history = []

# 12. MAIN LOOP
print("\nDoc Q&A System is ready! Type 'exit' to stop.")
while True:
    try:
        question = input("\nAsk something (or 'exit'): ").strip()
    except (KeyboardInterrupt, EOFError):
        # Handles Ctrl+C and Ctrl+Z cleanly
        print("\nGoodbye!")
        break

    if question.lower() == "exit":
        print("\nGoodbye!")
        break
    if not question:
        continue

    try:
        # Retrieval
        if is_document_summary_question(question):
            retrieved_documents = chunks
        else:
            retrieval_query = build_retrieval_query(question, chat_history)
            retrieved_documents = hybrid_rerank_retrieve(retrieval_query)

        # Context
        context = (
            "\n\n--- DOCUMENT CHUNK ---\n\n".join(
                doc.page_content for doc in retrieved_documents
            )
            if retrieved_documents
            else "No relevant document context was found."
        )

        # Answer
        result = answer_chain.invoke({
            "input": question,
            "context": context,
            "chat_history": chat_history
        })
        answer = result.content.strip() or "I don't know."

        # Guardrail
        if not check_groundedness(question, answer, context):
            print("\n[Guardrail triggered - answer not supported by PDF]")
            answer = "I don't know."

        print("\nAnswer:", answer)

        # Save memory
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))

    except Exception as error:
        print("\nSomething went wrong while generating the answer.")
        print("Error:", error)
        continue