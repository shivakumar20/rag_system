# --- Windows fix: must stay above "import chromadb" ---
# This PC has a 2015 Microsoft C++ runtime, which makes Chroma crash.
# numpy ships a newer copy, so load that one first.
# Delete this block after installing the latest Visual C++ Redistributable.
import ctypes
import shutil
import sys
from pathlib import Path

# runtime = Path(sys.prefix) / "msvcp140.dll"
# if not runtime.exists():
#     numpy_libs = Path(sys.prefix) / "Lib" / "site-packages" / "numpy.libs"
#     shutil.copy(next(numpy_libs.glob("msvcp140-*.dll")), runtime)
# ctypes.WinDLL(str(runtime))
# --- end of fix ---

import chromadb
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# 1. The embedding model turns text into a list of numbers (a vector)
embedder = OpenAIEmbeddings(model="text-embedding-3-small")

# 2. Create a database in memory, and a collection (like a table)
client = chromadb.EphemeralClient()
collection = client.create_collection(
    name="my_notes",
    configuration={"hnsw": {"space": "cosine"}},  # how to compare vectors
)

# 3. Add documents: id + text + vector + metadata
docs = [
    "Python is a popular programming language.",
    "Dogs are loyal and friendly pets.",
    "Pizza is a famous Italian food.",
    "Cats like to sleep most of the day.",
]
topics = ["tech", "animals", "food", "animals"]

vectors = embedder.embed_documents(docs)
print("Numbers in each vector:", len(vectors[0]))
print("First 5 numbers:", vectors[0][:5])

collection.add(
    ids=["1", "2", "3", "4"],
    documents=docs,
    embeddings=vectors,
    metadatas=[{"topic": t} for t in topics],
)
print("Documents stored:", collection.count())


# 4. Search: embed the question, then find the closest vectors
def search(question, k=2, where=None):
    result = collection.query(
        query_embeddings=[embedder.embed_query(question)],
        n_results=k,
        where=where,
    )
    print(f"\nQuestion: {question}")
    for text, distance in zip(result["documents"][0], result["distances"][0]):
        print(f"  distance={distance:.3f}  {text}")


search("Which animal is a good companion?")
search("What can I eat?")

# 5. Search only within one topic
search("Tell me something", where={"topic": "animals"})

# 6. Update and delete
new_text = "Pasta is a famous Italian food."
collection.update(
    ids=["3"],
    documents=[new_text],
    embeddings=[embedder.embed_query(new_text)],
)
collection.delete(ids=["1"])
print("\nDocuments after delete:", collection.count())