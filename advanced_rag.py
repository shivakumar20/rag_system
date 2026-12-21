"""
Advanced RAG Patterns
Multi-query, self-query, compression, hybrid search
"""

# =====================================================================
# ADVANCED RAG: BETTER WAYS TO FIND THE RIGHT TEXT
# =====================================================================
# A RAG app is only as good as the text it retrieves. If retrieval misses the
# right document, the LLM cannot answer well. Basic similarity search (see
# rag_pipeline.py) often has problems:
#   - a question can be worded differently from the document
#   - documents can contain a lot of text unrelated to the question
#   - meaning-based search can miss exact words, such as names or codes
#   - small chunks are easy to find but have too little context
#
# Each demo shows one technique that fixes one of these problems:
#   1. demo_multi_query_retriever()      rewrite the question several ways
#   2. demo_contextual_compression()     keep only the relevant sentences
#   3. demo_ensemble_hybrid_search()     combine keyword and meaning search
#   4. demo_parent_document_retriever()  search small chunks, return big ones
#   5. demo_advanced_rag_chain()         1 + 2 together in a full RAG chain
#
# To run one, remove the # in front of it at the bottom of the file, then:
#   uv run advanced_rag.py
# Run them ONE AT A TIME. See the warning in create_base_vectorstore().
# =====================================================================
#
# --- Imports ---
# langchain_classic holds older LangChain tools that are still supported.
#   MultiQueryRetriever            -> technique 1
#   ContextualCompressionRetriever -> technique 2, the wrapper
#   LLMChainExtractor              -> technique 2, the LLM that does the cutting
#   EnsembleRetriever              -> technique 3
#   ParentDocumentRetriever        -> technique 4
#   InMemoryStore                  -> technique 4, a simple store for big chunks
#   BaseRetriever, BM25Okapi, Any  -> used by our own BM25Retriever below
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi
from typing import Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import logging

# Read OPENAI_API_KEY from .env.
load_dotenv()


# === BM25 keyword retriever ===
# langchain-community is no longer maintained and shows a DeprecationWarning,
# so this small version uses the rank-bm25 library directly instead.
# It works the same way: split text into words, score every document with
# BM25 (more points for rare words that appear in both), return the top k.
class BM25Retriever(BaseRetriever):
    # BaseRetriever makes this work like any other retriever: it gets .invoke(),
    # and it can be used inside EnsembleRetriever.
    # These three lines are its settings. BaseRetriever uses pydantic, so each
    # setting is written as "name: type = default value".
    #   docs       -> all the documents to search
    #   k          -> how many documents to return
    #   vectorizer -> the BM25 scorer from rank-bm25
    docs: list[Document]
    k: int = 4
    vectorizer: Any = None

    # Builds the retriever. @classmethod means it is called on the class itself:
    # BM25Retriever.from_documents(docs). Steps:
    #   1. split every document into words: "Python is great" -> ["Python", ...]
    #   2. BM25Okapi counts how often each word appears, in each document and
    #      across all documents, so it can score them later
    @classmethod
    def from_documents(cls, documents, k: int = 4):
        documents = list(documents)
        words = [doc.page_content.split() for doc in documents]
        return cls(docs=documents, k=k, vectorizer=BM25Okapi(words))

    # Runs on every .invoke(query): split the question into words, score every
    # document, return the k highest.
    # BM25 matches EXACT words. Capitals and punctuation count, so "python" does
    # not match "Python" and "AI?" does not match "AI".
    def _get_relevant_documents(self, query, *, run_manager=None):
        return self.vectorizer.get_top_n(query.split(), self.docs, n=self.k)

# Turn on logging, so messages from LangChain are printed. This is how you see
# the questions that the multi-query retriever writes.
#   level=logging.INFO -> show INFO messages and above, from every library.
#                         It also shows the "httpx2 - HTTP Request" lines,
#                         one per OpenAI call. Use logging.WARNING to hide them.
#   format             -> print each message as "where it came from - message"
# The second line has no effect: the real name in this LangChain version is
# "langchain_classic.retrievers.multi_query". The messages still appear
# because the first line turns on INFO for everything.
logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)


# Two long company documents where the useful facts are "buried" among
# unrelated text. Not used by any demo yet. They would be good test data for
# contextual compression (demo 2).
INFO_BURIED = [
    Document(
        page_content="""ACME AI SOLUTIONS - COMPANY HISTORY AND TECHNOLOGY STACK

Founded in 2018 by three Stanford graduates, ACME AI Solutions began as a
small consulting firm helping enterprises adopt machine learning. Our first
office was a converted garage in Palo Alto, and we had just two laptops and
a dream. The early days were challenging - we survived on instant ramen and
the occasional pizza from the client meetings.

In 2019, we secured our first major contract with a Fortune 500 retailer,
helping them build a recommendation engine. This led to rapid growth and we
moved to a proper office space in San Francisco. By 2020, we had grown to
50 employees and opened offices in Austin and Seattle.

Our current technology stack has evolved significantly over the years. For
backend services, we use Python and FastAPI. Our data pipeline runs on
Apache Spark and Airflow. For frontend, we've standardized on React and
TypeScript.

LangChain is a framework for building LLM applications. It provides tools
for prompts, chains, agents, and memory. LangChain supports multiple LLM
providers including OpenAI, Anthropic, and local models like Llama.

The company culture at ACME emphasizes work-life balance. We offer unlimited
PTO, which most employees use for an average of 25 days per year. Our
engineering teams follow agile methodology with two-week sprints.

Our revenue has grown consistently, from $2M in 2019 to $45M in 2023. We
project $70M for 2024, driven by our new enterprise AI platform. The company
went through Series B funding in 2022, raising $80M at a $500M valuation.

Employee benefits include comprehensive health insurance through Aetna, a
401(k) with 4% matching, and a generous equity package.""",
        metadata={"source": "acme_company_overview.pdf"},
    ),
    Document(
        page_content="""ACME AI PLATFORM - TECHNICAL DOCUMENTATION v2.4

Chapter 1: System Architecture Overview

The ACME AI Platform is built on a microservices architecture deployed on
AWS EKS (Elastic Kubernetes Service). Each microservice is containerized
using Docker and orchestrated by Kubernetes. We use Istio as our service
mesh for traffic management and observability.

Our database layer consists of PostgreSQL for transactional data, Redis
for caching, and Pinecone for vector storage. All databases are deployed
in high-availability configurations with automatic failover.

Chapter 2: Authentication and Authorization

User authentication is handled through Auth0, supporting both SSO via SAML
2.0 and OAuth 2.0 flows. We implement role-based access control (RBAC) with
four default roles: Admin, Developer, Analyst, and Viewer.

Chapter 3: AI Framework Integration

LangGraph is a library for building stateful, multi-actor applications with
LLMs. Key features include state management, cycles and loops, human-in-the-
loop workflows, and persistence. LangGraph extends LangChain for complex
agent architectures.

Chapter 4: Monitoring and Logging

We use DataDog for application performance monitoring (APM) and log
aggregation. All services emit structured JSON logs that are collected and
indexed for searching. Alert thresholds are configured for latency (p99 >
500ms), error rates (> 1%), and resource utilization (CPU > 80%).

Chapter 5: Disaster Recovery

Our disaster recovery plan includes daily database backups stored in S3
with cross-region replication. RTO is 4 hours, and RPO is 1 hour.""",
        metadata={"source": "technical_docs_v2.4.pdf"},
    ),
]
# The knowledge base used by most demos: 8 short documents on different tech
# topics. The metadata (topic, difficulty...) is not used for searching here,
# but demo 1 prints the topic of each result.
TECH_DOCS = [
    Document(
        page_content="Python is a high-level programming language known for its simplicity and readability. It supports multiple programming paradigms including procedural, object-oriented, and functional programming. Python is widely used in web development, data science, artificial intelligence, and automation.",
        metadata={
            "topic": "programming",
            "language": "python",
            "difficulty": "beginner",
        },
    ),
    Document(
        page_content="JavaScript is the language of the web. It runs in browsers and on servers with Node.js. Modern frameworks like React, Vue, and Angular make building interactive web applications efficient. JavaScript supports asynchronous programming with Promises and async/await.",
        metadata={
            "topic": "programming",
            "language": "javascript",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="Machine learning is a subset of AI that enables systems to learn from data. Supervised learning uses labeled data, while unsupervised learning finds patterns in unlabeled data. Popular ML frameworks include TensorFlow, PyTorch, and scikit-learn.",
        metadata={
            "topic": "ai",
            "subtopic": "machine_learning",
            "difficulty": "advanced",
        },
    ),
    Document(
        page_content="LangChain is a framework for building LLM applications. It provides tools for prompts, chains, agents, and memory. LangChain supports multiple LLM providers including OpenAI, Anthropic, and local models.",
        metadata={
            "topic": "ai",
            "subtopic": "llm_frameworks",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs. Key features include state management, cycles and loops, human-in-the-loop workflows, and persistence. LangGraph extends LangChain for complex agent architectures.",
        metadata={
            "topic": "ai",
            "subtopic": "llm_frameworks",
            "difficulty": "advanced",
        },
    ),
    Document(
        page_content="Docker is a platform for containerizing applications. Containers package code and dependencies together for consistent deployment. Docker Compose orchestrates multi-container applications. Kubernetes scales Docker containers in production.",
        metadata={
            "topic": "devops",
            "subtopic": "containers",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="PostgreSQL is an advanced open-source relational database. It supports JSON data types, full-text search, and extensions like pgvector for vector similarity search. PostgreSQL is ACID compliant and highly extensible.",
        metadata={
            "topic": "database",
            "type": "relational",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="Vector databases like Pinecone, Chroma, and Qdrant are optimized for storing and searching embeddings. They enable semantic similarity search for RAG applications. Most support metadata filtering and hybrid search combining keywords with vectors.",
        metadata={"topic": "database", "type": "vector", "difficulty": "intermediate"},
    ),
]


# ---------------------------------------------------------------------
# Shared setup: embed TECH_DOCS and store them in Chroma
# ---------------------------------------------------------------------
# There is no persist_directory, so the data is kept in memory only.
#
# WARNING: every in-memory Chroma store in one run shares the same collection.
# Calling this function twice in one run stores the 8 documents twice (16), so
# searches can return duplicates. That is why the demos should run one at a
# time. Demo 4 is not affected, because it uses its own collection name.
def create_base_vectorstore():
    """Create a basic vector store for demos."""
    return Chroma.from_documents(
        documents=TECH_DOCS,
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    )


# ---------------------------------------------------------------------
# DEMO 1: MULTI-QUERY RETRIEVER
# ---------------------------------------------------------------------
# PROBLEM: one wording of a question can miss documents that use other words.
# FIX: an LLM rewrites the question 3 different ways, each version is
# searched, and all the results are combined without duplicates.
#
#   "What tools can I use to build AI applications?"
#         |  LLM writes 3 versions (shown in the INFO log line)
#         v
#   version 1 -> search -> 2 docs  \
#   version 2 -> search -> 2 docs   >  combine, remove duplicates
#   version 3 -> search -> 2 docs  /
#         v
#   up to 6 documents. In my test run: 4 unique ones
#
# Cost: one extra LLM call per question, and 3 searches instead of 1.
# Note: the original question itself is not searched, only the 3 versions.
def demo_multi_query_retriever():
    """Multi-Query Retriever generates multiple query perspectives."""

    print("=" * 60)
    print("MULTI-QUERY RETRIEVER")
    print("Generates multiple perspectives on your question")
    print("=" * 60)

    vectorstore = create_base_vectorstore()
    # NOTE (2026-11): gpt-4o-mini/gpt-4o shut down 2027-01-14 -> gpt-6-luna. reasoning_effort="none" lets it accept temperature + tools.
    # temperature=0.3 adds a little variety, so the 3 versions are not identical.
    llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0.3)

    # from_llm() builds it from two parts:
    #   retriever -> the normal search to run for each version (k=2 docs each)
    #   llm       -> the model that writes the versions
    retriever = MultiQueryRetriever.from_llm(
        retriever=vectorstore.as_retriever(search_kwargs={"k": 2}), llm=llm
    )

    query = "What tools can I use to build AI applications?"

    print(f"\nOriginal Query: {query}")
    print("\nThe retriever will generate multiple query variations...")
    # The log line may appear before the headings above. Logs and print() use
    # different outputs, so their order on screen can be mixed.
    print("(Check INFO logs above for generated queries)\n")

    # One call runs everything: the LLM call, the 3 searches and the merging.
    docs = retriever.invoke(query)

    print(f"Retrieved {len(docs)} unique documents:")
    for i, doc in enumerate(docs):
        # .get('topic', 'N/A') returns 'N/A' instead of crashing if there is no topic.
        # [:100] prints only the first 100 characters.
        print(
            f"\n{i+1}. [{doc.metadata.get('topic', 'N/A')}] {doc.page_content[:100]}..."
        )


# ---------------------------------------------------------------------
# DEMO 2: CONTEXTUAL COMPRESSION
# ---------------------------------------------------------------------
# PROBLEM: a retrieved document can be long, with only one useful sentence.
# The rest wastes tokens (money) and can distract the LLM.
# FIX: after searching, an LLM reads each document and copies out only the
# parts that answer the question. A document with nothing relevant is dropped.
#
#   search -> 4 documents -> LLM cuts each one -> only relevant parts remain
#
# Cost: one LLM call PER DOCUMENT, so 4 extra calls here.
#
# In my test run nothing got shorter. These documents are short and fully
# about LLM frameworks, so the LLM kept them whole. Try it with the long
# INFO_BURIED documents to see real cutting.
def demo_contextual_compression():
    """Contextual Compression extracts only relevant parts."""

    print("=" * 60)
    print("CONTEXTUAL COMPRESSION RETRIEVER")
    print("Extracts only query-relevant content from documents")
    print("=" * 60)

    vectorstore = create_base_vectorstore()
    llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    # The compressor is the LLM that does the cutting. Its built-in prompt tells
    # it to copy the relevant parts word for word, not to rewrite them.
    compressor = LLMChainExtractor.from_llm(llm)

    # Wrap a normal retriever. First it searches (k=4), then the compressor cuts
    # each result. It is still used like any other retriever, with .invoke().
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
    )

    query = "What frameworks exist for building LLM applications?"

    print(f"\nQuery: {query}")

    # For comparison: a normal search, with no cutting. It uses k=2 while the
    # compression retriever uses k=4, so the two lists can contain different
    # documents, not only shorter versions of the same ones.
    base_docs = vectorstore.as_retriever(search_kwargs={"k": 2}).invoke(query)
    print(f"\n--- WITHOUT Compression (full chunks) ---")
    for doc in base_docs:
        print(f"Length: {len(doc.page_content)} chars")
        print(f"Content: {doc.page_content[:150]}...\n")

    # With compression. Each result is the cut-down text. Documents with no
    # relevant part are left out completely.
    compressed_docs = compression_retriever.invoke(query)
    print(f"\n--- WITH Compression (relevant only) ---")
    for doc in compressed_docs:
        print(f"Length: {len(doc.page_content)} chars")
        print(f"Content: {doc.page_content}\n")


# ---------------------------------------------------------------------
# DEMO 3: HYBRID SEARCH (keyword + meaning)
# ---------------------------------------------------------------------
# PROBLEM: each kind of search has blind spots.
#   BM25 (keyword)    -> great for exact words: names, codes, "ACID"
#                        but misses synonyms: "car" does not find "vehicle"
#   Semantic (vector) -> great for meaning and different wording
#                        but can miss rare exact terms
# FIX: run both and merge the two ranked lists.
#
# How the merge works (Reciprocal Rank Fusion):
#   each document gets points based on its POSITION in each list:
#       weight / (60 + position)
#   1st place earns the most, and a document found by BOTH searches adds up
#   points from both. The highest total comes first.
#   Only positions count, not the raw scores, because BM25 scores and vector
#   distances are on different scales and cannot be compared directly.
def demo_ensemble_hybrid_search():
    """Hybrid search combining keyword (BM25) and semantic search."""

    print("=" * 60)
    print("ENSEMBLE/HYBRID RETRIEVER")
    print("Combines keyword (BM25) + semantic search")
    print("=" * 60)

    # Semantic search needs the vector store. BM25 needs no embeddings.
    vectorstore = create_base_vectorstore()

    # Keyword retriever: built straight from the documents. It runs on your
    # computer, so there is no OpenAI call and no cost.
    bm25_retriever = BM25Retriever.from_documents(TECH_DOCS)
    bm25_retriever.k = 3

    # Meaning-based retriever: embeds the question and finds the closest vectors.
    semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Merge both. The weights control how much each list counts:
    # 0.4 for BM25 and 0.6 for semantic, so meaning counts a bit more.
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, semantic_retriever],
        weights=[0.4, 0.6],  # 40% keyword, 60% semantic
    )

    # Each query is chosen to favour one kind of search. The commented-out list
    # is an older set of examples, kept for reference.
    # queries = [
    #     "PostgreSQL pgvector",  # Keyword-heavy (BM25 helps)
    #     "What database stores embeddings?",  # Semantic (vectors help)
    # ]
    queries = [
        "ACID transactions",  # Keyword-heavy (BM25 helps)
        "How do I store AI model outputs for later retrieval?",  # Semantic (vectors help)
        "fast similarity lookup for embeddings",  # Mixed
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 40)

        # Run all three on the same query and compare the best result of each.
        # [0] is the top result.
        # In my test run, "ACID transactions" showed why hybrid helps: BM25 found
        # PostgreSQL (its text contains "ACID"), semantic search picked LangChain,
        # and the ensemble picked PostgreSQL.
        bm25_results = bm25_retriever.invoke(query)
        semantic_results = semantic_retriever.invoke(query)
        ensemble_results = ensemble_retriever.invoke(query)

        print(f"BM25 top result: {bm25_results[0].page_content[:60]}...")
        print(f"Semantic top result: {semantic_results[0].page_content[:60]}...")
        print(f"Ensemble top result: {ensemble_results[0].page_content[:60]}...")


# ---------------------------------------------------------------------
# DEMO 4: PARENT DOCUMENT RETRIEVER
# ---------------------------------------------------------------------
# PROBLEM: choosing a chunk size is a trade-off.
#   small chunks -> search is precise, but the LLM gets too little context
#   big chunks   -> plenty of context, but the search is less precise
# FIX: use both. Search the small "child" chunks, but return the bigger
# "parent" chunk each child came from.
#
#   long document
#      -> split into parents (up to 800 chars), kept in the docstore
#           -> each parent split into children (up to 200 chars),
#              embedded and kept in the vector store
#   question -> finds the best child -> returns that child's parent
#
# In my test run: the best child was 173 characters, its parent 675.
def demo_parent_document_retriever():
    """Parent Document Retriever: small chunks for search, large for context."""

    print("=" * 60)
    print("PARENT DOCUMENT RETRIEVER")
    print("Small chunks for precise search, large chunks for context")
    print("=" * 60)
    # A long guide to split. Its metadata is copied to every chunk made from it.
    long_doc = Document(
        page_content="""
# Complete Guide to Building AI Agents

## Chapter 1: Introduction to AI Agents

AI agents are autonomous systems that can perceive their environment, make decisions, and take actions to achieve goals. Unlike simple chatbots, agents can use tools, maintain state, and execute multi-step plans.

The key components of an AI agent include:
- A language model for reasoning
- Tools for interacting with external systems
- Memory for maintaining context
- A planning mechanism for complex tasks

## Chapter 2: Agent Frameworks

Several frameworks exist for building AI agents:

LangChain provides the foundational abstractions for chains and simple agents. It excels at straightforward tool-calling patterns and integrates with many LLM providers.

LangGraph extends LangChain for complex, stateful agents. It introduces graph-based state management, enabling cycles, human-in-the-loop workflows, and persistent execution.

CrewAI focuses on multi-agent collaboration, allowing teams of specialized agents to work together on complex tasks.

## Chapter 3: Production Considerations

Deploying agents to production requires careful attention to:
- Error handling and fallbacks
- Token usage optimization
- Observability and tracing
- Security and access control
- State persistence and recovery

LangSmith provides observability for LangChain/LangGraph applications, offering tracing, evaluation, and monitoring capabilities.
        """,
        metadata={"source": "ai_agents_guide.md"},
    )

    # Two splitters: parents up to 800 characters, children up to 200.
    # Neighbouring chunks may repeat up to 100 (or 20) characters, so a sentence
    # cut at a boundary is less likely to be lost.
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)

    # Two separate stores:
    #   vectorstore -> the CHILD chunks with their vectors, used for searching.
    #                  An empty Chroma collection with its own name, so it does
    #                  not mix with the other demos' documents.
    #   store       -> the PARENT chunks, as plain text, looked up by ID.
    #                  InMemoryStore is a simple dictionary, lost when the program
    #                  ends. Real apps use a database here.
    vectorstore = Chroma(
        collection_name="parent_child_demo",
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    )
    store = InMemoryStore()

    # The retriever links them. Each child remembers the ID of its parent.
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )

    # This does all the splitting and storing: document -> parents -> children.
    # It embeds every child (an OpenAI call).
    retriever.add_documents([long_doc])

    # Search
    query = "What is LangGraph used for?"

    print(f"\nQuery: {query}")

    # For comparison: search the vector store directly. This returns the small
    # child chunk, which is what normal similarity search would give the LLM.
    child_docs = vectorstore.similarity_search(query, k=1)
    print(f"\n--- Child Chunk (what search found) ---")
    print(f"Length: {len(child_docs[0].page_content)} chars")
    print(f"Content: {child_docs[0].page_content}")

    # Through the retriever: it finds the closest children, then returns their
    # parents instead. Several children from one parent count as one result.
    parent_docs = retriever.invoke(query)
    print(f"\n--- Parent Chunk (what's returned) ---")
    print(f"Length: {len(parent_docs[0].page_content)} chars")
    print(f"Content preview: {parent_docs[0].page_content[:300]}...")


# ---------------------------------------------------------------------
# DEMO 5: A FULL RAG CHAIN WITH ADVANCED RETRIEVAL
# ---------------------------------------------------------------------
# Combines demo 1 and demo 2, then writes an answer:
#
#   question
#     -> multi-query: the LLM writes 3 versions, each searched (k=3)
#     -> compression: the LLM cuts each result to its relevant parts
#     -> prompt: the cut-down text goes in as {context}
#     -> LLM writes the answer
#     -> plain text
#
# Better results, but slower and more expensive. Each question costs
# 1 call to write versions + 1 call per retrieved document + 1 for the
# answer, so often 5 to 10 LLM calls instead of 1.
def demo_advanced_rag_chain():
    """Complete RAG chain with advanced retrieval."""

    print("=" * 60)
    print("COMPLETE ADVANCED RAG CHAIN")
    print("Multi-query + Compression + RAG")
    print("=" * 60)

    vectorstore = create_base_vectorstore()
    # One LLM, used three ways: writing versions, cutting documents and
    # answering. temperature=0 makes all three as consistent as possible.
    llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    # Step 1, multi-query (demo 1). "Recall" means finding all the relevant
    # documents, even ones the first wording would miss.
    multi_retriever = MultiQueryRetriever.from_llm(
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}), llm=llm
    )

    # Step 2, compression (demo 2). Here it wraps the multi-query retriever, so
    # it cuts down whatever the multi-query search found.
    compressor = LLMChainExtractor.from_llm(llm)
    advanced_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=multi_retriever
    )

    # Step 3, the prompt. {context} gets the cut-down text and {question} the
    # original question.
    # Unlike rag_pipeline.py, it does not tell the LLM to answer ONLY from the
    # context or to say "I don't know", so it may add facts of its own.
    prompt = ChatPromptTemplate.from_template(
        """
Answer the question based on the following context. Be specific and cite which technologies you're referring to.

Context:
{context}

Question: {question}

Answer:"""
    )

    # Join the documents into one string, with a blank line between them.
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Step 4, the chain. The | symbol passes each step's output to the next:
    #   "context"  : question -> advanced retriever -> format_docs -> text
    #   "question" : RunnablePassthrough() passes the question on unchanged
    #   then prompt -> llm -> StrOutputParser() (keeps only the answer text)
    rag_chain = (
        {"context": advanced_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Step 5, try it. Each .invoke() runs the whole chain above.
    questions = [
        "What options do I have for building AI agents?",
        "How can I store and search embeddings?",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        answer = rag_chain.invoke(q)
        print(f"A: {answer}")


# =====================================================================
# RUN
# =====================================================================
# Runs only when this file is run directly. Remove the # in front of ONE demo
# at a time (see the warning in create_base_vectorstore). Every demo calls
# the OpenAI API, so it needs an API key and costs a little.
if __name__ == "__main__":
    # demo_multi_query_retriever()
    # demo_contextual_compression()
    demo_ensemble_hybrid_search()
    # demo_parent_document_retriever()
    # demo_advanced_rag_chain()
