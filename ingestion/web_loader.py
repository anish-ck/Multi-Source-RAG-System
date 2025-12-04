"""Web content loader with scraping and cleaning."""

import requests
from typing import List, Dict, Any
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin
import re


class WebLoader:
    """Load and extract content from web pages."""
    
    def __init__(self):
        """Initialize web loader."""
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def load_from_url(self, url: str, extract_links: bool = False) -> List[Dict[str, Any]]:
        """
        Load content from a single URL.
        
        Args:
            url: Web page URL
            extract_links: Whether to extract and follow links
            
        Returns:
            List of document chunks with metadata
        """
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            return self._parse_html(response.text, url, extract_links)
            
        except Exception as e:
            raise Exception(f"Error loading URL {url}: {str(e)}")
    
    def load_from_urls(self, urls: List[str]) -> List[Dict[str, Any]]:
        """
        Load content from multiple URLs.
        
        Args:
            urls: List of web page URLs
            
        Returns:
            Combined list of document chunks from all URLs
        """
        all_documents = []
        
        for url in urls:
            try:
                documents = self.load_from_url(url)
                all_documents.extend(documents)
            except Exception as e:
                print(f"Warning: Failed to load {url}: {str(e)}")
                continue
        
        return all_documents
    
    def _parse_html(self, html_content: str, url: str, extract_links: bool = False) -> List[Dict[str, Any]]:
        """
        Parse HTML content and extract text.
        
        Args:
            html_content: Raw HTML content
            url: Source URL
            extract_links: Whether to extract links
            
        Returns:
            List of document chunks with metadata
        """
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()
        
        # Extract title
        title = soup.title.string if soup.title else urlparse(url).path
        
        # Extract main content
        # Try to find main content area
        main_content = (
            soup.find('main') or 
            soup.find('article') or 
            soup.find('div', class_=re.compile(r'content|main|article', re.I)) or
            soup.find('body')
        )
        
        if not main_content:
            main_content = soup
        
        # Extract text
        text = main_content.get_text(separator='\n', strip=True)
        
        # Clean up text
        text = self._clean_text(text)
        
        # Extract links if requested
        links = []
        if extract_links:
            links = [
                urljoin(url, a.get('href'))
                for a in main_content.find_all('a', href=True)
                if a.get('href', '').startswith('http')
            ]
        
        # Extract metadata
        metadata = {
            "source": url,
            "source_type": "web",
            "title": title,
            "domain": urlparse(url).netloc,
        }
        
        # Add meta description if available
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc:
            metadata["description"] = meta_desc.get('content', '')
        
        if links:
            metadata["extracted_links"] = links[:10]  # Limit to 10 links
        
        document = {
            "content": text,
            "metadata": metadata
        }
        
        return [document]
    
    def _clean_text(self, text: str) -> str:
        """
        Clean extracted text.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        # Remove common noise
        text = re.sub(r'Cookie Policy.*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Privacy Policy.*', '', text, flags=re.IGNORECASE)
        
        return text.strip()
    
    def load_sitemap(self, sitemap_url: str, max_urls: int = 50) -> List[Dict[str, Any]]:
        """
        Load content from URLs listed in a sitemap.
        
        Args:
            sitemap_url: URL to sitemap.xml
            max_urls: Maximum number of URLs to process
            
        Returns:
            List of document chunks from sitemap URLs
        """
        try:
            response = self.session.get(sitemap_url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'xml')
            urls = [loc.text for loc in soup.find_all('loc')][:max_urls]
            
            return self.load_from_urls(urls)
            
        except Exception as e:
            raise Exception(f"Error loading sitemap {sitemap_url}: {str(e)}")
