"""Indexing modules for vector stores and document storage."""

from .document_store import FirestoreDocumentStore
from .vector_store import VertexAIVectorStore

__all__ = ["FirestoreDocumentStore", "VertexAIVectorStore"]
