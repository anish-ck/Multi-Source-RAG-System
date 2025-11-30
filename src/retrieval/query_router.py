"""Query routing for intelligent retriever selection."""

from typing import List, Dict, Any, Optional, Literal
from enum import Enum
import logging

from langchain_core.documents import Document
from langchain_google_vertexai import ChatVertexAI


logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    """Query classification types."""
    FACTUAL = "factual"  # Specific facts, dates, numbers
    CONCEPTUAL = "conceptual"  # Explanations, definitions, how-to
    ANALYTICAL = "analytical"  # Comparisons, analysis, insights
    MULTIMODAL = "multimodal"  # Queries about images, charts, diagrams
    EXPLORATORY = "exploratory"  # Broad discovery, open-ended


class RetrieverStrategy(str, Enum):
    """Available retriever strategies."""
    VECTOR = "vector"  # Dense vector similarity
    WINDOW = "window"  # Sentence-window context
    GRAPH = "graph"  # Knowledge graph traversal
    HYBRID = "hybrid"  # Combination of multiple


class QueryRouter:
    """
    Intelligent query router using Gemini for classification.
    
    Analyzes user queries to determine:
    - Query type (factual, conceptual, analytical, etc.)
    - Best retriever strategy
    - Search parameters (top-k, filters)
    """
    
    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        project_id: str = "cognel",
        location: str = "us-central1",
        temperature: float = 0.0
    ):
        """
        Initialize query router.
        
        Args:
            model_name: Vertex AI model name
            project_id: GCP project ID
            location: GCP region
            temperature: Model temperature (0 for deterministic)
        """
        self.llm = ChatVertexAI(
            model=model_name,
            project=project_id,
            location=location,
            temperature=temperature,
            max_tokens=200
        )
    
    def route(
        self,
        query: str,
        available_strategies: Optional[List[RetrieverStrategy]] = None
    ) -> Dict[str, Any]:
        """
        Route query to appropriate retriever strategy.
        
        Args:
            query: User query
            available_strategies: List of available retrievers (all if None)
            
        Returns:
            Dict with:
            - query_type: QueryType enum
            - strategy: RetrieverStrategy enum
            - top_k: Recommended number of results
            - filters: Suggested metadata filters
            - reasoning: Explanation of routing decision
        """
        if available_strategies is None:
            available_strategies = list(RetrieverStrategy)
        
        # Create routing prompt
        prompt = self._create_routing_prompt(query, available_strategies)
        
        try:
            # Get routing decision from Gemini
            response = self.llm.invoke(prompt)
            routing = self._parse_routing_response(response.content, available_strategies)
            
            logger.info(f"Query routed: {routing['strategy']} ({routing['query_type']})")
            return routing
            
        except Exception as e:
            logger.error(f"Routing failed: {e}")
            # Fallback to vector search
            return {
                "query_type": QueryType.EXPLORATORY,
                "strategy": RetrieverStrategy.VECTOR,
                "top_k": 4,
                "filters": None,
                "reasoning": f"Fallback due to error: {str(e)}"
            }
    
    def classify_query(self, query: str) -> QueryType:
        """
        Classify query type without full routing.
        
        Args:
            query: User query
            
        Returns:
            QueryType enum
        """
        routing = self.route(query)
        return routing["query_type"]
    
    def _create_routing_prompt(
        self,
        query: str,
        available_strategies: List[RetrieverStrategy]
    ) -> str:
        """
        Create prompt for query routing.
        
        Args:
            query: User query
            available_strategies: Available retriever strategies
            
        Returns:
            Routing prompt string
        """
        strategies_str = ", ".join([s.value for s in available_strategies])
        
        return f"""Analyze this query and recommend the best retrieval strategy.

Query: {query}

Available retrieval strategies:
- vector: Dense vector similarity search (best for semantic similarity)
- window: Sentence-window retrieval (best for precise context)
- graph: Knowledge graph traversal (best for relationships)
- hybrid: Combination of multiple strategies (best for complex queries)

Respond in this exact format:
QUERY_TYPE: [factual|conceptual|analytical|multimodal|exploratory]
STRATEGY: [{strategies_str}]
TOP_K: [number between 2-10]
FILTERS: [none OR metadata filters as JSON]
REASONING: [brief explanation]

Query Types:
- factual: Specific facts, dates, numbers, names
- conceptual: Explanations, definitions, how-to guides
- analytical: Comparisons, analysis, insights, trends
- multimodal: Questions about images, charts, diagrams
- exploratory: Broad discovery, open-ended questions

Your response:"""
    
    def _parse_routing_response(
        self,
        response: str,
        available_strategies: List[RetrieverStrategy]
    ) -> Dict[str, Any]:
        """
        Parse Gemini routing response.
        
        Args:
            response: LLM response string
            available_strategies: Available strategies
            
        Returns:
            Parsed routing dict
        """
        lines = response.strip().split("\n")
        routing = {
            "query_type": QueryType.EXPLORATORY,
            "strategy": RetrieverStrategy.VECTOR,
            "top_k": 4,
            "filters": None,
            "reasoning": "Default routing"
        }
        
        for line in lines:
            if ":" not in line:
                continue
            
            key, value = line.split(":", 1)
            key = key.strip().upper()
            value = value.strip()
            
            try:
                if key == "QUERY_TYPE":
                    routing["query_type"] = QueryType(value.lower())
                
                elif key == "STRATEGY":
                    strategy = value.lower()
                    if any(s.value == strategy for s in available_strategies):
                        routing["strategy"] = RetrieverStrategy(strategy)
                
                elif key == "TOP_K":
                    top_k = int(value)
                    routing["top_k"] = max(2, min(top_k, 10))
                
                elif key == "FILTERS":
                    if value.lower() != "none":
                        # Try to parse JSON filters
                        import json
                        routing["filters"] = json.loads(value)
                
                elif key == "REASONING":
                    routing["reasoning"] = value
            
            except (ValueError, KeyError) as e:
                logger.warning(f"Failed to parse routing field {key}: {e}")
        
        return routing


class AdaptiveQueryRouter(QueryRouter):
    """
    Adaptive query router with learning from past queries.
    
    Extends QueryRouter with:
    - Query history tracking
    - Performance-based strategy selection
    - Dynamic top-k adjustment
    """
    
    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        project_id: str = "cognel",
        location: str = "us-central1",
        temperature: float = 0.0,
        history_size: int = 100
    ):
        """
        Initialize adaptive router.
        
        Args:
            model_name: Vertex AI model
            project_id: GCP project
            location: GCP region
            temperature: Model temperature
            history_size: Max query history to maintain
        """
        super().__init__(model_name, project_id, location, temperature)
        self.history: List[Dict[str, Any]] = []
        self.history_size = history_size
    
    def route_with_feedback(
        self,
        query: str,
        available_strategies: Optional[List[RetrieverStrategy]] = None,
        feedback_score: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Route query and optionally record feedback.
        
        Args:
            query: User query
            available_strategies: Available retrievers
            feedback_score: Optional score (0-1) for previous query
            
        Returns:
            Routing decision dict
        """
        # Record feedback for last query if provided
        if feedback_score is not None and self.history:
            self.history[-1]["feedback_score"] = feedback_score
        
        # Get routing decision
        routing = self.route(query, available_strategies)
        
        # Add to history
        self.history.append({
            "query": query,
            "routing": routing,
            "timestamp": None,  # Could add datetime
            "feedback_score": None
        })
        
        # Trim history
        if len(self.history) > self.history_size:
            self.history = self.history[-self.history_size:]
        
        return routing
    
    def get_strategy_performance(self) -> Dict[RetrieverStrategy, float]:
        """
        Calculate average performance by strategy.
        
        Returns:
            Dict mapping strategy to average feedback score
        """
        strategy_scores = {}
        strategy_counts = {}
        
        for entry in self.history:
            if entry.get("feedback_score") is None:
                continue
            
            strategy = entry["routing"]["strategy"]
            score = entry["feedback_score"]
            
            if strategy not in strategy_scores:
                strategy_scores[strategy] = 0.0
                strategy_counts[strategy] = 0
            
            strategy_scores[strategy] += score
            strategy_counts[strategy] += 1
        
        # Calculate averages
        return {
            strategy: strategy_scores[strategy] / strategy_counts[strategy]
            for strategy in strategy_scores
        }
