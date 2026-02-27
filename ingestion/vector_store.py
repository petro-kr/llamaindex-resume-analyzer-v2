import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore

def create_vector_store(path: str = "./chroma_db"):
    client = chromadb.PersistentClient(path=path)
    collection = client.get_or_create_collection("resume_embeddings")
    store = ChromaVectorStore(chroma_collection=collection)
    return store, collection

def has_embeddings(collection) -> bool:
    try:
        return (collection.count() or 0) > 0
    except Exception:
        return False

def reset_vector_store(path: str = "./chroma_db"):
    client = chromadb.PersistentClient(path=path)
    try:
        client.delete_collection("resume_embeddings")
    except Exception:
        pass
    collection = client.get_or_create_collection("resume_embeddings")
    store = ChromaVectorStore(chroma_collection=collection)
    return store, collection
