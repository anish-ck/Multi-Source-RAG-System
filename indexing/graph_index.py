"""Graph-based knowledge indexing for entity relationships."""

from typing import List, Dict, Any, Set, Tuple, Optional
import networkx as nx
import re


class GraphIndex:
    """Build and query knowledge graphs from documents."""
    
    def __init__(self):
        """Initialize graph index."""
        self.graph = nx.DiGraph()
        self.entity_to_docs = {}  # Map entities to document IDs
    
    def build_graph_from_documents(
        self,
        documents: List[Dict[str, Any]]
    ) -> nx.DiGraph:
        """
        Build a knowledge graph from documents.
        
        Args:
            documents: List of documents with content and metadata
            
        Returns:
            NetworkX directed graph
        """
        for doc in documents:
            doc_id = doc.get("doc_id") or doc.get("metadata", {}).get("source", "")
            content = doc.get("content", "")
            
            # Extract entities and relationships
            entities = self._extract_entities(content)
            relationships = self._extract_relationships(content, entities)
            
            # Add entities as nodes
            for entity in entities:
                if not self.graph.has_node(entity):
                    self.graph.add_node(entity, type="entity", docs=set())
                
                # Track which documents mention this entity
                self.graph.nodes[entity]["docs"].add(doc_id)
                
                if entity not in self.entity_to_docs:
                    self.entity_to_docs[entity] = set()
                self.entity_to_docs[entity].add(doc_id)
            
            # Add relationships as edges
            for source, relation, target in relationships:
                self.graph.add_edge(
                    source,
                    target,
                    relation=relation,
                    doc_id=doc_id
                )
        
        return self.graph
    
    def _extract_entities(self, text: str) -> Set[str]:
        """
        Extract entities from text (simple pattern-based).
        
        Args:
            text: Input text
            
        Returns:
            Set of entity names
        """
        entities = set()
        
        # Extract capitalized phrases (potential named entities)
        # Pattern: consecutive capitalized words
        pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        matches = re.findall(pattern, text)
        
        # Filter out common non-entities
        stopwords = {'The', 'A', 'An', 'This', 'That', 'These', 'Those'}
        
        for match in matches:
            if match not in stopwords and len(match) > 2:
                entities.add(match)
        
        # Extract acronyms (2+ capital letters)
        acronyms = re.findall(r'\b[A-Z]{2,}\b', text)
        entities.update(acronyms)
        
        return entities
    
    def _extract_relationships(
        self,
        text: str,
        entities: Set[str]
    ) -> List[Tuple[str, str, str]]:
        """
        Extract relationships between entities.
        
        Args:
            text: Input text
            entities: Set of entities found in text
            
        Returns:
            List of (source, relation, target) tuples
        """
        relationships = []
        
        # Simple co-occurrence based relationships
        # If two entities appear in the same sentence, create a relationship
        sentences = text.split('.')
        
        entity_list = list(entities)
        
        for sentence in sentences:
            # Find entities in this sentence
            sentence_entities = [e for e in entity_list if e in sentence]
            
            # Create co-occurrence relationships
            for i, entity1 in enumerate(sentence_entities):
                for entity2 in sentence_entities[i+1:]:
                    # Try to find connecting verb/preposition
                    relation = self._find_relation(sentence, entity1, entity2)
                    relationships.append((entity1, relation, entity2))
        
        return relationships
    
    def _find_relation(self, text: str, entity1: str, entity2: str) -> str:
        """
        Find the relationship between two entities in text.
        
        Args:
            text: Text containing both entities
            entity1: First entity
            entity2: Second entity
            
        Returns:
            Relation type
        """
        # Find text between entities
        idx1 = text.find(entity1)
        idx2 = text.find(entity2)
        
        if idx1 < 0 or idx2 < 0:
            return "related_to"
        
        start = min(idx1, idx2) + len(entity1 if idx1 < idx2 else entity2)
        end = max(idx1, idx2)
        
        between_text = text[start:end].strip()
        
        # Look for common relationship patterns
        relation_patterns = {
            r'\bis\b': 'is',
            r'\bwas\b': 'was',
            r'\bhas\b': 'has',
            r'\bhave\b': 'have',
            r'\bworks?\s+(?:at|for)\b': 'works_at',
            r'\bmanages?\b': 'manages',
            r'\bowned?\s+by\b': 'owned_by',
            r'\bpart\s+of\b': 'part_of',
            r'\bin\b': 'located_in',
        }
        
        for pattern, relation in relation_patterns.items():
            if re.search(pattern, between_text, re.IGNORECASE):
                return relation
        
        return "related_to"
    
    def find_related_entities(
        self,
        entity: str,
        max_distance: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Find entities related to a given entity.
        
        Args:
            entity: Entity name to search from
            max_distance: Maximum graph distance
            
        Returns:
            List of related entities with metadata
        """
        if entity not in self.graph:
            return []
        
        related = []
        
        try:
            # Find all nodes within max_distance
            distances = nx.single_source_shortest_path_length(
                self.graph.to_undirected(),
                entity,
                cutoff=max_distance
            )
            
            for related_entity, distance in distances.items():
                if related_entity != entity:
                    related.append({
                        "entity": related_entity,
                        "distance": distance,
                        "docs": list(self.graph.nodes[related_entity].get("docs", set()))
                    })
            
            # Sort by distance
            related.sort(key=lambda x: x["distance"])
            
        except nx.NetworkXError:
            pass
        
        return related
    
    def get_entity_context(
        self,
        entity: str,
        include_neighbors: bool = True
    ) -> Dict[str, Any]:
        """
        Get context information about an entity.
        
        Args:
            entity: Entity name
            include_neighbors: Whether to include neighboring entities
            
        Returns:
            Dictionary with entity context
        """
        if entity not in self.graph:
            return {}
        
        context = {
            "entity": entity,
            "type": self.graph.nodes[entity].get("type", "unknown"),
            "docs": list(self.graph.nodes[entity].get("docs", set())),
        }
        
        if include_neighbors:
            # Get outgoing relationships
            outgoing = []
            for _, target, data in self.graph.out_edges(entity, data=True):
                outgoing.append({
                    "target": target,
                    "relation": data.get("relation", "related_to")
                })
            context["outgoing_relations"] = outgoing
            
            # Get incoming relationships
            incoming = []
            for source, _, data in self.graph.in_edges(entity, data=True):
                incoming.append({
                    "source": source,
                    "relation": data.get("relation", "related_to")
                })
            context["incoming_relations"] = incoming
        
        return context
    
    def query_graph(
        self,
        query: str,
        max_results: int = 10
    ) -> List[str]:
        """
        Query the graph for relevant document IDs.
        
        Args:
            query: Search query
            max_results: Maximum number of document IDs to return
            
        Returns:
            List of document IDs
        """
        # Extract entities from query
        query_entities = self._extract_entities(query)
        
        # Find documents related to query entities
        doc_ids = set()
        
        for entity in query_entities:
            if entity in self.entity_to_docs:
                doc_ids.update(self.entity_to_docs[entity])
            
            # Also check related entities
            related = self.find_related_entities(entity, max_distance=1)
            for rel in related:
                doc_ids.update(rel["docs"])
        
        return list(doc_ids)[:max_results]
    
    def get_subgraph(
        self,
        entities: List[str],
        max_distance: int = 1
    ) -> nx.DiGraph:
        """
        Extract a subgraph around specific entities.
        
        Args:
            entities: List of entity names
            max_distance: Maximum distance from seed entities
            
        Returns:
            Subgraph containing relevant entities
        """
        nodes = set(entities)
        
        # Add neighbors within max_distance
        for entity in entities:
            if entity in self.graph:
                related = self.find_related_entities(entity, max_distance)
                nodes.update([r["entity"] for r in related])
        
        return self.graph.subgraph(nodes).copy()
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge graph.
        
        Returns:
            Dictionary with graph statistics
        """
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "num_entities": len(self.entity_to_docs),
            "avg_degree": sum(dict(self.graph.degree()).values()) / max(self.graph.number_of_nodes(), 1),
        }
