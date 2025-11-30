"""PDF document loader using Unstructured library with table and image extraction."""

import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any
from unstructured.partition.pdf import partition_pdf
from langchain_core.documents import Document


class PDFLoader:
    """
    Advanced PDF loader that extracts text, tables, and images.
    
    Uses the Unstructured library for robust document parsing with:
    - Table structure inference
    - Automatic chunking by title
    - Image extraction to separate directory
    """
    
    def __init__(
        self,
        max_characters: int = 4000,
        new_after_n_chars: int = 3800,
        combine_text_under_n_chars: int = 2000,
        extract_images: bool = False,
        image_output_dir: str = "data/"
    ):
        """
        Initialize PDF loader with chunking parameters.
        
        Args:
            max_characters: Maximum characters per chunk
            new_after_n_chars: Start new chunk after this many characters
            combine_text_under_n_chars: Combine small chunks under this size
            extract_images: Whether to extract images from PDF
            image_output_dir: Directory to save extracted images
        """
        self.max_characters = max_characters
        self.new_after_n_chars = new_after_n_chars
        self.combine_text_under_n_chars = combine_text_under_n_chars
        self.extract_images = extract_images
        self.image_output_dir = image_output_dir
        
    def load(self, file_path: str) -> Tuple[List[str], List[str], List[Any]]:
        """
        Load and parse PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Tuple of (text_elements, table_elements, raw_elements)
        """
        # Ensure image output directory exists
        Path(self.image_output_dir).mkdir(parents=True, exist_ok=True)
        
        # Extract elements from PDF
        raw_pdf_elements = partition_pdf(
            filename=file_path,
            extract_images_in_pdf=self.extract_images,
            infer_table_structure=True,
            chunking_strategy="by_title",
            max_characters=self.max_characters,
            new_after_n_chars=self.new_after_n_chars,
            combine_text_under_n_chars=self.combine_text_under_n_chars,
            image_output_dir_path=self.image_output_dir,
        )
        
        # Categorize elements
        tables = []
        texts = []
        
        for element in raw_pdf_elements:
            element_type = str(type(element))
            if "unstructured.documents.elements.Table" in element_type:
                tables.append(str(element))
            elif "unstructured.documents.elements.CompositeElement" in element_type:
                texts.append(str(element))
                
        return texts, tables, raw_pdf_elements
    
    def load_as_documents(
        self, 
        file_path: str,
        metadata: Dict[str, Any] = None
    ) -> List[Document]:
        """
        Load PDF and return as LangChain Documents with metadata.
        
        Args:
            file_path: Path to PDF file
            metadata: Additional metadata to attach to documents
            
        Returns:
            List of Document objects
        """
        texts, tables, _ = self.load(file_path)
        
        base_metadata = metadata or {}
        base_metadata.update({
            "source": file_path,
            "source_type": "pdf"
        })
        
        documents = []
        
        # Add text documents
        for i, text in enumerate(texts):
            doc_metadata = base_metadata.copy()
            doc_metadata.update({
                "element_type": "text",
                "element_index": i
            })
            documents.append(Document(page_content=text, metadata=doc_metadata))
        
        # Add table documents
        for i, table in enumerate(tables):
            doc_metadata = base_metadata.copy()
            doc_metadata.update({
                "element_type": "table",
                "element_index": i
            })
            documents.append(Document(page_content=table, metadata=doc_metadata))
            
        return documents
