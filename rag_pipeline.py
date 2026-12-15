# =====================================================================
# BASIC RAG PIPELINE
# =====================================================================
# RAG = Retrieval-Augmented Generation. Instead of letting the LLM answer
# from memory, we find relevant text first and ask it to answer from that.
#
# PART 1 - INDEXING (prepare the data):
#     text -> split into chunks -> turn chunks into vectors -> store in Chroma
#
# PART 2 - ANSWERING (for every question):
#     question -> find the closest chunks -> put them in a prompt
#              -> LLM writes the answer -> plain text
# =====================================================================
#
# --- Imports ---
# Not used yet: RunnableParallel, ChatOpenAI, BaseModel, Field and List.
# OpenAIEmbeddings is also imported twice, which is harmless.

from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chat_models import init_chat_model

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
import tempfile

# Read OPENAI_API_KEY from the .env file, so the key is never in the code.
load_dotenv()

# The embedding model turns text into a vector (a list of 1536 numbers).
# Texts with similar meaning get similar vectors.
# The chunks and the questions must use the SAME model to be comparable.
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

# Sample knowledge base: the only facts we want the LLM to answer from.
# In a real project this text would come from PDFs, web pages or a database.
KNOWLEDGE_BASE = """# LangChain Framework

LangChain is a framework for developing applications powered by language models. It was created by Harrison Chase in October 2022.

## Core Components

1. **Models**: LangChain supports various LLM providers including OpenAI, Anthropic, and local models.

2. **Prompts**: Templates for structuring inputs to language models.

3. **Chains**: Sequences of calls to models and other components.

4. **Agents**: Systems that use LLMs to determine which actions to take.

5. **Memory**: Components for persisting state between chain/agent calls.

## LangGraph

LangGraph is a library for building stateful, multi-actor applications. Key features:
- State management
- Cycles and loops
- Human-in-the-loop
- Persistence

## Pricing

LangChain itself is open source and free. LangSmith (the observability platform) has a free tier and paid plans starting at $39/month.

## Getting Started

Install with: pip install langchain langchain-openai
Create your first chain in under 10 lines of code.
"""

# NOTE (2026-11): gpt-4o-mini/gpt-4o shut down 2027-01-14 -> gpt-6-luna. reasoning_effort="none" lets it accept temperature + tools.
# The LLM that writes the final answer. It is separate from the embedding
# model: that one FINDS text, this one WRITES text.
# temperature=0.2 keeps answers focused (higher = more varied).
llm = init_chat_model(model="gpt-6-luna", reasoning_effort="none", temperature=0.2)


# =====================================================================
# PART 1 - INDEXING
# =====================================================================
def create_kb():
    """Create a vector store from knowledge base."""

    # STEP 1: Set up the splitter.
    # Small chunks let us send the LLM only the relevant parts.
    #   chunk_size=500   -> each chunk has at most 500 characters
    #   chunk_overlap=50 -> neighbouring chunks may share up to 50 characters,
    #                       so an idea cut at a boundary is less likely to be lost
    # "Recursive" = it tries to split at paragraphs first, then lines, then words.
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    # STEP 2: Wrap the text in a Document, LangChain's standard container:
    #   page_content = the text
    #   metadata     = extra information about it, such as where it came from
    doc = Document(
        page_content=KNOWLEDGE_BASE, metadata={"source": "langchain_knowledge_base.md"}
    )

    # STEP 3: Split it. The input is a list, so we pass [doc].
    # Each chunk is also a Document and keeps the same metadata.
    chunks = splitter.split_documents([doc])

    # STEP 4: Embed every chunk (this calls the OpenAI API) and store the text,
    # vector and metadata in Chroma.
    # mkdtemp() makes a new temporary folder, so the database is rebuilt on
    # every run. Use a fixed folder if you want to keep and reuse it.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory=tempfile.mkdtemp(),
    )
    return vector_store

# =====================================================================
# PART 2 - ANSWERING QUESTIONS
# =====================================================================
def demo_basic_rag():

    # Build the database (Part 1).
    vector_store = create_kb()
    # STEP 5: Create a retriever: question in, matching chunks out.
    #   "similarity" -> return the chunks whose vectors are closest to the question
    #   k=2          -> return the best 2 chunks
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 2}
    )

    # STEP 6: The prompt template. The {placeholders} are filled in per question:
    #   {context}  <- the retrieved chunks
    #   {question} <- the user's question
    # The LLM already knows many facts, such as capital cities. The strict rules
    # tell it to ignore that knowledge and use only the context. This makes
    # outside answers much less likely, but no prompt can guarantee it.
    prompt = ChatPromptTemplate.from_template(
        """
You answer questions using ONLY the context below.

Rules:
- Do not use your own knowledge, even if you are sure of the answer.
- If the context does not contain the answer, reply exactly: I don't know.
- Keep the answer concise.

Context:
{context}

Question: {question}

Answer:"""
    )

    # STEP 7: The retriever returns a list of Documents, but the prompt needs text.
    # This joins the chunks into one string with a blank line between them.
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    # STEP 8: Connect everything into a chain.
    # The | symbol passes the output of one step to the next step.
    #
    #   "What is LangChain?"
    #      |
    #      v   the dictionary sends the question down two paths:
    #   "context":  question -> retriever -> format_docs -> chunks as text
    #   "question": RunnablePassthrough() -> the question, unchanged
    #      |
    #      v
    #   prompt            fills in {context} and {question}
    #      v
    #   llm               writes the answer (returned as a message object)
    #      v
    #   StrOutputParser() keeps only the text of the answer
    #
    # Nothing runs here yet. The chain only runs when we call .invoke().
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # STEP 9: Try it. All three answers are in the knowledge base.
    # Also try a question that is not, such as "What is the capital of France?".
    # It should say it doesn't know.
    questions = [
        "What is LangChain?",
        "Who created LangChain?",
        "What is LangGraph used for?",
        "What is the capital of France?",
    ]

    print("Basic RAG Demo:\n")
    for q in questions:
        # Run the whole chain from Step 8 for this question.
        answer = rag_chain.invoke(q)
        print(f"Q: {q}")
        print(f"A: {answer}\n")


# Run the demo only when this file is run directly (uv run rag_pipeline.py),
# not when another file imports it.
if __name__ == "__main__":
    demo_basic_rag()