
import os
import tempfile

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
)

# Load environment variables
load_dotenv()


# 1. Load a text file
def load_text_file():
    print("\n========== TEXT LOADER ==========")

    # Create a temporary text file
    with tempfile.NamedTemporaryFile(
        mode="w",
        delete=False,
        suffix=".txt",
        encoding="utf-8"
    ) as temp_file:
        temp_file.write(
            "Hello, this is a sample text file.\n"
            "This file is used to demonstrate the TextLoader."
        )
        temp_file_path = temp_file.name

    try:
        # Load the text file
        loader = TextLoader(temp_file_path, encoding="utf-8")
        documents = loader.load()

        print(f"Loaded {len(documents)} document(s)")
        print(f"Content preview: {documents[0].page_content[:100]}...")
        print(f"Metadata: {documents[0].metadata}")

    finally:
        # Delete temporary file
        os.remove(temp_file_path)


# 2. Create a Document manually
def doc_structure():
    print("\n========== DOCUMENT STRUCTURE ==========")

    doc = Document(
        page_content="This is a sample document.",
        metadata={
            "source": "manual_creation.txt",
            "author": "Paulo",
            "length": 30,
            "tags": ["sample", "test"],
            "created_at": "2024-06-01",
        },
    )

    print(f"page_content (type): {type(doc.page_content)}")
    print(f"page_content: {doc.page_content}")
    print(f"metadata: {doc.metadata}")


# 3. Load a PDF file
def pdf_loader(pdf_path: str):
    print("\n========== PDF LOADER ==========")

    # Check whether PDF exists
    if not os.path.exists(pdf_path):
        print(f"PDF file not found: {pdf_path}")
        return

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} document(s) from PDF")

    # Print each page
    for i, doc in enumerate(documents):
        print(f"\n--- Page {i + 1} ---")
        print(f"Content preview: {doc.page_content[:200]}...")
        print(f"Metadata: {doc.metadata}")


# Main execution
if __name__ == "__main__":
    # load_text_file()
    # doc_structure()
    pdf_loader("docs/langchain_demo.pdf")
