"""
Demo: similarity_search_with_score in Chroma

Run:
    pip install langchain-openai langchain-chroma python-dotenv
    # put OPENAI_API_KEY=sk-... in a .env file
    python similarity_search_with_scores_demo.py            # runs the sample queries
    python similarity_search_with_scores_demo.py -i         # also lets you type your own
"""

import sys
import tempfile

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai.embeddings import OpenAIEmbeddings

load_dotenv()

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

# ---------------------------------------------------------------------------
# Sample documents (same as your file)
# ---------------------------------------------------------------------------
SAMPLE_DOCS = [
    Document(page_content="LangChain is a framework for developing applications powered by language models.",
             metadata={"source": "langchain_docs", "topic": "overview"}),
    Document(page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs.",
             metadata={"source": "langgraph_docs", "topic": "overview"}),
    Document(page_content="Vector stores are databases optimized for storing and searching embeddings.",
             metadata={"source": "vector_guide", "topic": "database"}),
    Document(page_content="RAG combines retrieval with generation for more accurate LLM responses.",
             metadata={"source": "rag_guide", "topic": "architecture"}),
    Document(page_content="Embeddings convert text into numerical vectors for semantic similarity.",
             metadata={"source": "embeddings_guide", "topic": "fundamentals"}),
    Document(page_content="Chroma is an open-source embedding database for AI applications.",
             metadata={"source": "chroma_docs", "topic": "database"}),
    Document(page_content="FAISS is a library for efficient similarity search developed by Facebook.",
             metadata={"source": "faiss_docs", "topic": "database"}),
    Document(page_content="Pinecone is a managed vector database service for production workloads.",
             metadata={"source": "pinecone_docs", "topic": "database"}),
]

# ---------------------------------------------------------------------------
# Sample queries to test with -- edit / add your own here
# ---------------------------------------------------------------------------
SAMPLE_QUERIES = [
    "Explain vector stores.",                     # original query -> expect vector_guide first
    "What is LangChain?",                         # expect langchain_docs first
    "How do I build agents with state?",          # expect langgraph_docs first
    "Which vector DB is fully managed?",          # expect pinecone_docs first
    "How does retrieval augmented generation work?",  # expect rag_guide first
    "Best pizza in Naples",                       # unrelated -> all scores should be low
]


def print_results(query: str, results_with_scores):
    print(f"\nQuery: '{query}'")
    print("-" * 90)
    for i, (doc, score) in enumerate(results_with_scores, start=1):
        final_score = 1 / (1 + score)   # your original conversion: distance -> similarity
        cosine_sim = 1 - score / 2      # exact cosine for unit-length embeddings + squared L2
        print(
            f"Result {i}: {doc.page_content}\n"
            f"    raw distance={score:.4f} | 1/(1+d)={final_score:.4f} "
            f"| cosine={cosine_sim:.4f} | source={doc.metadata['source']}"
        )


def similarity_search_with_scores(queries=SAMPLE_QUERIES, k=3, interactive=False):
    # In-memory Chroma: nothing written to disk, so no Windows file-lock issue
    vectorstore = Chroma.from_documents(documents=SAMPLE_DOCS, embedding=embeddings_model)
    print(f"Indexed {vectorstore._collection.count()} documents.")

    for query in queries:
        results_with_scores = vectorstore.similarity_search_with_score(query, k=k)
        print_results(query, results_with_scores)

    if interactive:
        print("\nInteractive mode -- type a query (blank line to quit).")
        while True:
            query = input("\nYour query: ").strip()
            if not query:
                break
            print_results(query, vectorstore.similarity_search_with_score(query, k=k))

if __name__ == "__main__":
    similarity_search_with_scores(interactive="-i" in sys.argv)