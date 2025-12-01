"""Summarization utilities for text, tables, and images using Vertex AI Gemini."""

import base64
from typing import List, Tuple
from pathlib import Path
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_google_vertexai import ChatVertexAI, VertexAI


class TextSummarizer:
    """
    Summarize text and table elements for optimized retrieval.
    
    Uses Vertex AI Gemini models to generate concise summaries
    that are optimized for embedding and vector search.
    """
    
    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        max_output_tokens: int = 2048,
        temperature: float = 0,
        project_id: str = "cognel",
        location: str = "us-central1"
    ):
        """
        Initialize text summarizer.
        
        Args:
            model_name: Vertex AI model to use
            max_output_tokens: Maximum tokens in summary
            temperature: Model temperature (0 for deterministic)
            project_id: GCP project ID
            location: GCP region
        """
        self.model_name = model_name
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.project_id = project_id
        self.location = location
        
        # Create summarization prompt
        self.prompt_text = """You are an assistant tasked with summarizing tables and text for retrieval. \
These summaries will be embedded and used to retrieve the raw text or table elements. \
Give a concise summary of the table or text that is well optimized for retrieval. Table or text: {element}"""
        
        self.prompt = PromptTemplate.from_template(self.prompt_text)
        
        # Create fallback for errors
        self.empty_response = RunnableLambda(
            lambda x: AIMessage(content="Error processing document")
        )
        
        # Create model with fallback
        self.model = VertexAI(
            temperature=self.temperature,
            model_name=self.model_name,
            max_output_tokens=self.max_output_tokens,
            project=self.project_id,
            location=self.location
        ).with_fallbacks([self.empty_response])
        
        # Create summarization chain
        self.summarize_chain = (
            {"element": lambda x: x} | self.prompt | self.model | StrOutputParser()
        )
    
    def summarize(
        self,
        texts: List[str],
        tables: List[str],
        summarize_texts: bool = False,
        max_concurrency: int = 1
    ) -> Tuple[List[str], List[str]]:
        """
        Summarize text and table elements.
        
        Args:
            texts: List of text strings
            tables: List of table strings
            summarize_texts: Whether to summarize texts (if False, returns as-is)
            max_concurrency: Maximum concurrent API calls
            
        Returns:
            Tuple of (text_summaries, table_summaries)
        """
        text_summaries = []
        table_summaries = []
        
        # Process texts
        if texts:
            if summarize_texts:
                text_summaries = self.summarize_chain.batch(
                    texts, 
                    {"max_concurrency": max_concurrency}
                )
            else:
                text_summaries = texts
        
        # Process tables (always summarize)
        if tables:
            table_summaries = self.summarize_chain.batch(
                tables,
                {"max_concurrency": max_concurrency}
            )
            
        return text_summaries, table_summaries


class ImageSummarizer:
    """
    Summarize images using Vertex AI Gemini vision capabilities.
    
    Generates textual descriptions of images, charts, and graphs
    for embedding and retrieval.
    """
    
    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        max_output_tokens: int = 2048,
        temperature: float = 0,
        project_id: str = "cognel",
        location: str = "us-central1"
    ):
        """
        Initialize image summarizer.
        
        Args:
            model_name: Vertex AI vision model to use
            max_output_tokens: Maximum tokens in summary
            temperature: Model temperature
            project_id: GCP project ID
            location: GCP region
        """
        self.model_name = model_name
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.project_id = project_id
        self.location = location
        
        self.model = ChatVertexAI(
            model_name=self.model_name,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            project=self.project_id,
            location=self.location
        )
        
        self.prompt = """You are an assistant tasked with summarizing images for retrieval. \
These summaries will be embedded and used to retrieve the raw image. \
Give a concise summary of the image that is well optimized for retrieval.
If it's a table, extract all elements of the table.
If it's a graph, explain the findings in the graph.
Do not include any numbers that are not mentioned in the image."""
    
    def encode_image(self, image_path: str) -> str:
        """
        Encode image file to base64 string.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Base64 encoded string
        """
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    
    def summarize_image(self, base64_image: str) -> str:
        """
        Generate summary for a single base64-encoded image.
        
        Args:
            base64_image: Base64 encoded image string
            
        Returns:
            Text summary of image
        """
        msg = self.model.invoke([
            HumanMessage(
                content=[
                    {"type": "text", "text": self.prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    },
                ]
            )
        ])
        return msg.content
    
    def summarize(self, image_b64_list: List[str]) -> List[str]:
        """
        Generate summaries for a list of base64-encoded images.
        
        Args:
            image_b64_list: List of base64 encoded image strings
            
        Returns:
            List of text summaries
        """
        return [self.summarize_image(img) for img in image_b64_list]
    
    def summarize_images_from_directory(
        self, 
        directory_path: str,
        file_extension: str = ".png"
    ) -> Tuple[List[str], List[str]]:
        """
        Summarize all images in a directory.
        
        Args:
            directory_path: Path to directory containing images
            file_extension: Image file extension to process
            
        Returns:
            Tuple of (base64_images, summaries)
        """
        img_base64_list = []
        image_summaries = []
        
        directory = Path(directory_path)
        
        for img_file in sorted(directory.glob(f"*{file_extension}")):
            base64_image = self.encode_image(str(img_file))
            img_base64_list.append(base64_image)
            summary = self.summarize_image(base64_image)
            image_summaries.append(summary)
            
        return img_base64_list, image_summaries
