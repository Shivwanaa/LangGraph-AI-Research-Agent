from langchain_core.tools import tool
from vectorstore.pinecone_setup import embeddings
import os
from pinecone import Pinecone
from dotenv import load_dotenv
load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "research-agent"
def get_index():
    # ✅ lazy init (prevents crash on import)
    return pc.Index(index_name)
def format_rag_contexts(matches):
    contexts = []
    for x in matches:
        md = x.get("metadata", {})
        contexts.append(
            f"Title: {md.get('title', '')}\n"
            f"Content: {md.get('content', '')}\n"
            f"ArXiv ID: {md.get('arxiv_id', '')}\n"
            f"Related Papers: {md.get('references', [])}\n"
        )
    return "\n---\n".join(contexts)
@tool("rag_search_filter")
def rag_search_filter(query: str, arxiv_id: str):
    """Finds information from our ArXiv database using a natural language query and a specific ArXiv ID."""
    xq = embeddings.embed_query(query)

    index = get_index()

    xc = index.query(
        vector=xq,
        top_k=6,
        include_metadata=True,
        filter={"arxiv_id": {"$eq": arxiv_id}}
    )

    return format_rag_contexts(xc.get("matches", []))


@tool("rag_search")
def rag_search(query: str):
    """Searches the knowledge base for information relevant to the user's query."""
    xq = embeddings.embed_query(query)

    index = get_index()

    xc = index.query(
        vector=xq,
        top_k=2,
        include_metadata=True
    )

    return format_rag_contexts(xc.get("matches", []))