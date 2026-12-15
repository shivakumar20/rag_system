# =====================================================================
# VECTOR STORES WITH CHROMA
# =====================================================================
# A vector store is a database that searches by MEANING, not exact words.
#
# How it works:
#   1. An embedding model turns each text into a vector (a list of numbers).
#      Texts with similar meaning get similar vectors.
#   2. The vector store saves the text, its vector and its metadata.
#   3. A question is turned into a vector too, and the store returns the
#      texts whose vectors are closest to it.
#
# In a RAG app this is the "retrieval" part: it finds the text that the LLM
# then uses to write an answer. This file only searches. No LLM is used.
#
# What each function shows:
#   chroma_basics()                  create a store and search it
#   similarity_search_with_scores()  see how close each match is
#   metadata_filtering()             search only some of the documents
#   as_retriever()                   the form that RAG chains use, plus MMR
#   persist_chroma()                 save to disk and load again
#   exercise_vector_store_setup()    all steps together: split, store, retrieve
#
# To run one, uncomment it at the bottom of the file, then:
#   uv run vector_stores.py
#
# WINDOWS NOTE: the first four functions use a temporary folder. Python tries
# to delete it at the end, but Chroma still has a file open in it, and Windows
# does not allow deleting open files ("PermissionError: [WinError 32]").
# ignore_cleanup_errors=True tells Python to carry on instead of crashing.
# A small folder may be left in your Temp folder. It is safe to delete.
# =====================================================================
#
# OpenAIEmbeddings               -> turns text into vectors
# Chroma                         -> the vector database
# Document                       -> holds a text and its metadata
# RecursiveCharacterTextSplitter -> cuts long text into chunks
# tempfile                       -> makes temporary folders
# shutil                         -> not used in this file
# load_dotenv                    -> reads the .env file
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile
import shutil
from dotenv import load_dotenv

# Load OPENAI_API_KEY from .env, so the key is never written in the code.
load_dotenv()

# The model that creates the vectors. Each vector has 1536 numbers.
# Documents and questions must use the SAME model, because vectors from
# different models cannot be compared.
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

# Sample data: 8 short documents. Each Document has two parts:
#   page_content -> the text. This is what gets embedded and searched.
#   metadata     -> labels about the text. It is not embedded, but it can be
#                   used to filter (see metadata_filtering) or show the source.
SAMPLE_DOCS = [
    Document(
        page_content="LangChain is a framework for developing applications powered by language models.",
        metadata={"source": "langchain_docs", "topic": "overview"},
    ),
    Document(
        page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        metadata={"source": "langgraph_docs", "topic": "overview"},
    ),
    Document(
        page_content="Vector stores are databases optimized for storing and searching embeddings.",
        metadata={"source": "vector_guide", "topic": "database"},
    ),
    Document(
        page_content="RAG combines retrieval with generation for more accurate LLM responses.",
        metadata={"source": "rag_guide", "topic": "architecture"},
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors for semantic similarity.",
        metadata={"source": "embeddings_guide", "topic": "fundamentals"},
    ),
    Document(
        page_content="Chroma is an open-source embedding database for AI applications.",
        metadata={"source": "chroma_docs", "topic": "database"},
    ),
    Document(
        page_content="FAISS is a library for efficient similarity search developed by Facebook.",
        metadata={"source": "faiss_docs", "topic": "database"},
    ),
    Document(
        page_content="Pinecone is a managed vector database service for production workloads.",
        metadata={"source": "pinecone_docs", "topic": "database"},
    ),
]


# ---------------------------------------------------------------------
# 1. THE BASICS: create a vector store and search it
# ---------------------------------------------------------------------
def chroma_basics():
    # Make a temporary folder for the database files. "with" tries to delete it
    # at the end. For ignore_cleanup_errors, see the WINDOWS NOTE at the top.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        # Create the store. from_documents() does three things:
        #   1. sends every text to OpenAI to get its vector (an API call)
        #   2. creates a Chroma collection (like a table in a normal database)
        #   3. saves the texts, vectors and metadata in it
        # persist_directory = the folder to save in. Without it, Chroma keeps
        # everything in memory only.
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS, embedding=embeddings_model, persist_directory=tmpdir
        )
        # count() returns how many documents are stored (8 here).
        # The _ in _collection means it is internal to LangChain. It is fine in a
        # demo, but could change in a later version.
        print(
            f"Vector store created {vectorstore._collection.count()} documents and persisted."
        )

        # Search: the question is embedded, then compared with the stored vectors.
        # k=2 means "return the 2 closest documents". The closest one comes first.
        # Chroma always returns k results if it can, even if none are relevant.
        query = "What is LangChain?"
        results = vectorstore.similarity_search(query, k=2)

        print(f"Top 2 results for query '{query}':")
        # enumerate() gives a counter (i) with each result. It starts at 0, so i+1
        # makes the printed list start at 1.
        for i, doc in enumerate(results):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
            )


# ---------------------------------------------------------------------
# 2. SCORES: see how close each match is
# ---------------------------------------------------------------------
def similarity_search_with_scores():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        # Same setup as in chroma_basics().
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS, embedding=embeddings_model, persist_directory=tmpdir
        )

        # Like similarity_search(), but returns pairs: (document, score).
        # The score is a DISTANCE, so a SMALLER number means a BETTER match.
        # 0 would mean the two vectors are identical.
        query = "Explain vector stores."
        results_with_scores = vectorstore.similarity_search_with_score(query, k=3)

        print(f"Top 3 results with scores for query '{query}':")
        for i, (doc, score) in enumerate(results_with_scores):
            # Many people expect "higher = better", so this flips the distance:
            #   distance 0 -> 1 / (1 + 0) = 1.0  (identical)
            #   distance 1 -> 1 / (1 + 1) = 0.5
            #   larger distance -> closer to 0
            # It is only for easier reading. It is not a percentage or a
            # probability, and the order of the results stays the same.
            final_score = 1 / (1 + score)
            print(
                f"Result {i+1}: {doc.page_content} (Score: {final_score:.4f}, Source: {doc.metadata['source']})"
            )


# ---------------------------------------------------------------------
# 3. FILTERING: search only some of the documents
# ---------------------------------------------------------------------
# Useful in real apps, for example "only this user's files" or "only 2026".
def metadata_filtering():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        # Same setup as in chroma_basics().
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS, embedding=embeddings_model, persist_directory=tmpdir
        )

        query = "What databases are available?"

        # WITHOUT a filter: all 8 documents are searched, so the 5 results can
        # include some that are not about databases.
        results = vectorstore.similarity_search(query, k=5)
        print(f"Results without metadata filtering for query '{query}':")
        for i, doc in enumerate(results):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
            )

        # WITH a filter: only documents whose metadata has topic = "database" are
        # considered. We ask for 5 but get 4, because only 4 documents have that
        # topic. The value must match exactly ("Database" would find nothing).
        filter_criteria = {"topic": "database"}
        filtered_results = vectorstore.similarity_search(
            query, k=5, filter=filter_criteria
        )
        print(f"\nResults with metadata filtering for query '{query}':")
        for i, doc in enumerate(filtered_results):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
            )


# ---------------------------------------------------------------------
# 4. RETRIEVERS: the form that RAG chains use
# ---------------------------------------------------------------------
# A retriever is a simple wrapper around the store: question in, documents
# out. It has .invoke(), like prompts and LLMs do, so it can be joined to them
# with the | symbol. rag_pipeline.py does exactly that.
def as_retriever():

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        # Same setup again. It creates a new embedding model here instead of using
        # embeddings_model from the top, but the result is the same.
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS,
            embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
            persist_directory=tmpdir,
        )

        # A basic retriever. The search settings are chosen once, here:
        #   search_type="similarity" -> return the closest matches
        #   search_kwargs={"k": 3}   -> return 3 documents
        retriever = vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": 3}
        )
        # Now a search needs only the question.
        docs = retriever.invoke("How do I build AI applications?")

        print("Retriever results:")
        for i, doc in enumerate(docs):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
            )

        # MMR = Maximal Marginal Relevance. Plain similarity search can return
        # several documents that say nearly the same thing. MMR balances two goals:
        # close to the question, and different from the results already picked.
        #   fetch_k=5 -> first find the 5 closest documents
        #   k=3       -> then pick 3 of those 5 that are relevant but varied
        mmr_retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 5},  # fetch 5 docs and return 3 diverse
        )
        mmr_docs = mmr_retriever.invoke("vector databases and embeddings")
        print("\nMMR Retriever results:")
        for i, doc in enumerate(mmr_docs):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
            )


# ---------------------------------------------------------------------
# 5. PERSISTENCE: save to disk and load again
# ---------------------------------------------------------------------
# Embedding costs time and money, so real apps do it once, save the result
# and load it on later runs.
def persist_chroma():
    # A normal folder, not a temporary one, so it stays after the program ends.
    # "./" means the folder you run the command from.
    # Add chroma_db/ to .gitignore so the database is not pushed to GitHub.
    persist_dir = "./chroma_db/"

    # CAREFUL: this ADDS the documents on every run. The first run stores 8, the
    # second 16, and so on, so searches start returning duplicates.
    # To start again, delete the chroma_db folder. To prevent it, give each
    # document a fixed id with ids=[...], so it is replaced instead of added.
    vectorstore = Chroma.from_documents(
        documents=SAMPLE_DOCS,
        embedding=embeddings_model,
        persist_directory=persist_dir,
    )

    original_count = vectorstore._collection.count()
    print(f"Persisted vector store with {original_count} documents.")
    print(f"Vector store persisted at: {persist_dir}")

    # Pretend the program was closed: del removes our variable, so the next
    # step has to open the saved database instead of reusing this object.
    del vectorstore

    # Open the saved database. Note the difference:
    #   Chroma.from_documents(...) -> embeds and adds documents
    #   Chroma(...)                -> only opens what is already there
    # The embedding model is still needed, to embed the questions. It must be
    # the same model that was used to create the database.
    reloaded = Chroma(
        embedding_function=embeddings_model,
        persist_directory=persist_dir,
    )

    reloaded_count = reloaded._collection.count()
    print(f"Reloaded vector store with {reloaded_count} documents.")

    # Check that search works on the reloaded data.
    # results[0] is the best match, and [:50] is its first 50 characters.
    results = reloaded.similarity_search("LangChain", k=2)
    print(f"Search result: {results[0].page_content[:50]}...")


# ---------------------------------------------------------------------
# 6. EXERCISE: everything together
# ---------------------------------------------------------------------
# texts -> Documents -> chunks -> vectors in Chroma -> retriever
def exercise_vector_store_setup():
    """
    EXERCISE: Create a complete vector store setup that:
    1. Takes a list of text strings
    2. Splits them into chunks
    3. Stores in Chroma
    4. Returns a configured retriever

    Test with sample documents.
    """

    # A function inside a function: it can only be used in this exercise.
    # The values after = are defaults, used when the caller does not give one.
    #   texts         -> list of strings to store
    #   chunk_size    -> the most characters allowed in one chunk
    #   chunk_overlap -> up to how many characters neighbouring chunks may share
    #   k             -> how many chunks the retriever returns
    def create_retriever(
        texts: list[str], chunk_size: int = 500, chunk_overlap: int = 50, k: int = 3
    ):

        # STEP 1: Wrap each string in a Document. This is a list comprehension, a
        # short way to write a for loop that builds a list.
        docs = [Document(page_content=t) for t in texts]

        # STEP 2: Cut long texts into chunks. It tries to cut between paragraphs
        # first, then lines, then words. Short texts are left whole.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        split_docs = splitter.split_documents(docs)

        # STEP 3: Embed the chunks and store them. There is no persist_directory,
        # so this lives in memory and is gone when the program ends. It also means
        # there is no temporary folder to clean up.
        vectorstore = Chroma.from_documents(
            documents=split_docs, embedding=embeddings_model
        )

        # STEP 4: Return a retriever that is ready to answer questions.
        return vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": k}
        )

    # Try it with 3 texts. Python joins strings written next to each other, so
    # each text below is one long string and the list has 3 items, not 9.
    sample_texts = [
        "Python is a versatile programming language used in web development, "
        "data science, machine learning, and automation. It has a simple syntax "
        "that makes it easy to learn and read.",
        "JavaScript is the language of the web. It runs in browsers and on "
        "servers with Node.js. Modern frameworks like React and Vue make "
        "building web applications efficient.",
        "Rust is a systems programming language focused on safety and "
        "performance. It prevents common bugs like null pointer dereferences "
        "and data races at compile time.",
    ]

    # These values replace the defaults. Every text is under 200 characters, so
    # none of them is split here. Try chunk_size=80 to see splitting happen.
    retriever = create_retriever(sample_texts, chunk_size=200, chunk_overlap=20, k=2)

    print("Testing retriever:\n")
    # The search compares meaning, so exact words are not needed: "safest" finds
    # the Rust text, which says "safety" but never "safest".
    queries = [
        "What's good for web development?",
        "Which language is safest?",
    ]
    for query in queries:
        print(f"Query: {query}")
        results = retriever.invoke(query)
        # k=2, so each question gets 2 results. Print the first 60 characters.
        for doc in results:
            print(f"  - {doc.page_content[:60]}...")
        print()


# =====================================================================
# RUN
# =====================================================================
# This part runs only when you run this file directly, not when another file
# imports it. Remove the # in front of a function to run it. All of them
# call the OpenAI API, so they need an API key and cost a tiny amount.
if __name__ == "__main__":
    # chroma_basics()
    # similarity_search_with_scores()
    # metadata_filtering()
    # as_retriever()
    # persist_chroma()
    exercise_vector_store_setup()
