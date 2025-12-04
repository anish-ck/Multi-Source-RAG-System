"""Graph-based retriever using knowledge graph."""

from typing import List, Dict, Any
from indexing.graph_index import GraphIndex
from storage.firestore_manager import FirestoreManager


class GraphRetriever:
    """Retrieve documents using knowledge graph traversal."""
    
    def __init__(self, graph_index: GraphIndex = None):
        """
        Initialize graph retriever.
        
        Args:
            graph_index: Pre-built graph index
        """
        self.graph_index = graph_index or GraphIndex()
        self.firestore = FirestoreManager()
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        max_distance: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents using graph-based search.
        
        Args:
            query: Search query
            top_k: Number of results
            max_distance: Maximum graph traversal distance
            
        Returns:
            List of retrieved documents
        """
        try:
            # Query the knowledge graph
            doc_ids = self.graph_index.query_graph(query, max_results=top_k * 2)
            
            # Retrieve documents from Firestore
            documents = []
            for doc_id in doc_ids[:top_k]:
                doc = self.firestore.get_document(doc_id)
                
                if doc:
                    # Add graph-specific metadata
                    doc["doc_id"] = doc_id
                    doc["retrieval_method"] = "graph_based"
                    doc["retrieval_score"] = 1.0 / (len(documents) + 1)  # Simple ranking
                    documents.append(doc)
            
            return documents
            
        except Exception as e:
            print(f"Error in graph retrieval: {str(e)}")
            return []
    
    def retrieve_by_entity(
        self,
        entity: str,
        top_k: int = 10,
        include_related: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents related to a specific entity.
        
        Args:
            entity: Entity name
            top_k: Number of results
            include_related: Whether to include related entities
            
        Returns:
            List of documents
        """
        doc_ids = set()
        
        # Get documents directly mentioning the entity
        if entity in self.graph_index.entity_to_docs:
            doc_ids.update(self.graph_index.entity_to_docs[entity])
        
        # Get documents from related entities
        if include_related:
            related_entities = self.graph_index.find_related_entities(entity, max_distance=1)
            for rel in related_entities[:5]:  # Limit to top 5 related
                doc_ids.update(rel["docs"])
        
        # Retrieve documents
        documents = []
        for doc_id in list(doc_ids)[:top_k]:
            doc = self.firestore.get_document(doc_id)
            if doc:
                doc["doc_id"] = doc_id
                doc["retrieval_method"] = "entity_based"
                documents.append(doc)
        
        return documents
    
    def retrieve_with_relationships(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents and include relationship information.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            Documents with relationship metadata
        """
        documents = self.retrieve(query, top_k)
        
        # Enrich with relationship information
        for doc in documents:
            doc_id = doc.get("doc_id", "")
            
            # Find entities in this document
            entities = []
            for entity, doc_set in self.graph_index.entity_to_docs.items():
                if doc_id in doc_set:
                    entities.append(entity)
            
            # Get relationships between entities
            relationships = []
            for entity in entities[:5]:  # Limit to avoid too much data
                context = self.graph_index.get_entity_context(entity, include_neighbors=True)
                if context:
                    relationships.append(context)
            
            doc["graph_metadata"] = {
                "entities": entities[:10],
                "relationships": relationships[:5]
            }
        
        return documents
