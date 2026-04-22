import re
from pypdf import PdfReader
from rag_system import create_chunks, create_embeddings, store_vectors, search_vectors, \
    retrieve_and_rerank


def pdf_reader(path: str):
    """
        Reads a PDF from a given file path, extracts text, and stores embeddings.

        Args:
            path: The absolute file path to the PDF document.
        """
    path = path.strip('"')
    try:
        reader = PdfReader(path)
    except Exception as e:
        return f"Error reading PDF: {e}"

    print(f"number of pages: {len(reader.pages)}")

    full_text = ""
    # extracting text
    for page in reader.pages:
        extracted_text = page.extract_text()
        if extracted_text:
            full_text += extracted_text

    clean_text = re.sub(r"\s+", " ", full_text)

    chunks = create_chunks(clean_text)
    embeddings = create_embeddings(chunks)
    store_vectors(chunks, embeddings)
    return None


def retrieve_chunks(query: str):
    """
    Search the PDF knowledge base and return relevant
    document excerpts required to answer the user's question.
    MUST be used before answering.


    Args:
        query: search term.
    """
    print(f"retrieving chunks for query: {query}")

    result = retrieve_and_rerank(query)
    return result