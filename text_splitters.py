"""
Text Splitters and Chunking Strategies
Optimizing document chunks for RAG
"""
# WHY SPLIT TEXT?
# In RAG we don't send a whole document to the LLM. We cut it into small
# chunks, store them, and send only the chunks that match the question.
#   Too big   -> extra, unrelated text gets sent along with the answer
#   Too small -> a chunk loses its meaning without the text around it
#
# Only RecursiveCharacterTextSplitter is used so far. The others are:
#   CharacterTextSplitter      -> splits on one separator only
#   TokenTextSplitter          -> measures size in tokens, not characters
#   MarkdownHeaderTextSplitter -> splits at headings (#, ##, ###)
#   Language                   -> helps split code, such as Python

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    Language,
)
from langchain_core.documents import Document
from dotenv import load_dotenv

# Loads API keys from .env. Not needed yet: splitting text makes no API calls.
load_dotenv()


# Sample documents for testing
# Markdown text to practise on. .strip() removes blank space at both ends.
SAMPLE_TEXT = """# Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.

## Types of Machine Learning

### Supervised Learning
Supervised learning uses labeled data to train models. The algorithm learns to map inputs to outputs based on example input-output pairs.

Common algorithms include:
- Linear Regression
- Decision Trees
- Neural Networks

### Unsupervised Learning
Unsupervised learning finds hidden patterns in unlabeled data. The algorithm discovers structure without predefined labels.

Common algorithms include:
- K-Means Clustering
- Principal Component Analysis
- Autoencoders

## Applications

Machine learning is used in many fields:
1. Image recognition
2. Natural language processing
3. Recommendation systems
4. Fraud detection
5. Autonomous vehicles
""".strip()

# Python code to practise splitting code on. Nothing uses it yet.
SAMPLE_CODE = '''
def quicksort(arr):
    """
    Quicksort implementation in Python.
    Time complexity: O(n log n) average, O(n²) worst case.
    """
    if len(arr) <= 1:
        return arr

    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]

    return quicksort(left) + middle + quicksort(right)


def binary_search(arr, target):
    """
    Binary search implementation.
    Requires sorted array.
    Time complexity: O(log n)
    """
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1
'''

    # STEP 1: Set the rules for splitting.
    # chunk_size=500   -> a chunk can have at most 500 characters
    # chunk_overlap=50 -> neighbouring chunks may repeat up to 50 characters,
    #                     so an idea cut at a boundary is less likely to be lost
    # separators       -> where to cut, tried in this order:
    #     "\n\n" between paragraphs (best, keeps ideas together)
    #     "\n"   between lines
    #     " "    between words
    #     ""     between any characters (last resort)
    # "Recursive" = if a piece is still too big, try the next separator on it.
    # Small neighbouring pieces are then joined back together, up to 500.
def recursive_splitter():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )
    
    # STEP 2: Split the text. The result is a list of strings.
    # (rag_pipeline.py uses split_documents(), which also keeps metadata.)
    chunks = splitter.split_text(SAMPLE_TEXT)

    # STEP 3: Check the result.
    # len(SAMPLE_TEXT)          -> characters in the original text (887)
    # len(chunks)               -> how many chunks were made (2)
    # [len(c) for c in chunks]  -> size of each chunk ([462, 423])
    # chunks[0][:200]           -> first 200 characters of the first chunk
    #
    # There is no overlap here: 462 + 423 + the 2 newlines at the cut = 887.
    # Overlap repeats whole pieces, not exactly 50 characters, and the last
    # paragraph of chunk 1 was too long to repeat within the 50 limit.

    print(f"Original length: {len(SAMPLE_TEXT)} chars")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Chunk sizes: {[len(c) for c in chunks]}")
    print(f"\nFirst chunk preview:\n{chunks[0][:200]}...")

def overlap_importance():
    text = "The quick brown fox jumps over the lazy dog. " * 10  # Repeated text

    # without overlap
    no_overlap = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=0)

    # with overlap
    with_overlap = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=20)

    chunks_no_overlap = no_overlap.split_text(text)
    chunks_with_overlap = with_overlap.split_text(text)

    print("Without overlap:")
    print(f"  Chunk 1 end: ...{chunks_no_overlap[0][-20:]}")
    print(f"  Chunk 2 start: {chunks_no_overlap[1][:20]}...")

    print("\nWith overlap:")
    print(f"  Chunk 1 end: ...{chunks_with_overlap[0][-20:]}")
    print(f"  Chunk 2 start: {chunks_with_overlap[1][:20]}...")

def chunk_size_comparison():
    sizes = [200, 500, 1000]

    print("=== Chunk Size Comparison ===")
    for size in sizes:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=size // 5
        )  # 20% overlap
        chunks = splitter.split_text(SAMPLE_TEXT)
        print(f" Size {size}: {len(chunks)} chunks")

# Runs only when you run this file directly, not when another file imports it.
# Without this call, the function is defined but nothing prints.
if __name__ == "__main__":

    print("=== Recursive Character Text Splitter ===")
    recursive_splitter()
    chunk_size_comparison()
    overlap_importance()
    print("=== Markdown Header Text Splitter ===")