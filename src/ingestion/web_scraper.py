"""Web scraping module for extracting content from websites."""

import asyncio
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document


class WebScraper:
    """
    Web scraper for extracting text content from URLs.
    
    Uses BeautifulSoup for HTML parsing with support for
    custom content selectors and metadata extraction.
    """
    
    def __init__(
        self,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 30,
        verify_ssl: bool = True
    ):
        """
        Initialize web scraper.
        
        Args:
            headers: Custom HTTP headers
            timeout: Request timeout in seconds
            verify_ssl: Whether to verify SSL certificates
        """
        self.headers = headers or {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        self.timeout = timeout
        self.verify_ssl = verify_ssl
    
    def scrape_url(
        self,
        url: str,
        content_selector: Optional[str] = None,
        remove_selectors: List[str] = None
    ) -> Document:
        """
        Scrape content from a single URL.
        
        Args:
            url: URL to scrape
            content_selector: CSS selector for main content (e.g., 'article', '.content')
            remove_selectors: CSS selectors for elements to remove (e.g., ['nav', 'footer'])
            
        Returns:
            Document with scraped content
        """
        # Fetch page
        response = requests.get(
            url,
            headers=self.headers,
            timeout=self.timeout,
            verify=self.verify_ssl
        )
        response.raise_for_status()
        
        # Parse HTML
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove unwanted elements
        if remove_selectors:
            for selector in remove_selectors:
                for element in soup.select(selector):
                    element.decompose()
        
        # Extract content
        if content_selector:
            content_element = soup.select_one(content_selector)
            if content_element:
                text = content_element.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)
        else:
            text = soup.get_text(separator='\n', strip=True)
        
        # Extract metadata
        title = soup.find('title')
        title_text = title.get_text(strip=True) if title else urlparse(url).path
        
        meta_description = soup.find('meta', attrs={'name': 'description'})
        description = meta_description.get('content', '') if meta_description else ''
        
        metadata = {
            "source": url,
            "source_type": "web",
            "title": title_text,
            "description": description,
            "domain": urlparse(url).netloc
        }
        
        return Document(page_content=text, metadata=metadata)
    
    def scrape_urls(
        self,
        urls: List[str],
        content_selector: Optional[str] = None,
        remove_selectors: List[str] = None
    ) -> List[Document]:
        """
        Scrape content from multiple URLs.
        
        Args:
            urls: List of URLs to scrape
            content_selector: CSS selector for main content
            remove_selectors: CSS selectors for elements to remove
            
        Returns:
            List of Document objects
        """
        documents = []
        
        for url in urls:
            try:
                doc = self.scrape_url(url, content_selector, remove_selectors)
                documents.append(doc)
            except Exception as e:
                print(f"Error scraping {url}: {e}")
                continue
        
        return documents
    
    def scrape_sitemap(
        self,
        sitemap_url: str,
        max_urls: Optional[int] = None
    ) -> List[Document]:
        """
        Scrape URLs from a sitemap.xml file.
        
        Args:
            sitemap_url: URL to sitemap.xml
            max_urls: Maximum number of URLs to scrape
            
        Returns:
            List of Document objects
        """
        # Fetch sitemap
        response = requests.get(sitemap_url, headers=self.headers, timeout=self.timeout)
        response.raise_for_status()
        
        # Parse sitemap
        soup = BeautifulSoup(response.content, 'xml')
        urls = [loc.text for loc in soup.find_all('loc')]
        
        # Limit URLs if specified
        if max_urls:
            urls = urls[:max_urls]
        
        # Scrape URLs
        return self.scrape_urls(urls)


class AsyncWebScraper(WebScraper):
    """
    Asynchronous web scraper for faster bulk scraping.
    
    Uses asyncio for concurrent requests.
    """
    
    async def scrape_url_async(
        self,
        url: str,
        content_selector: Optional[str] = None,
        remove_selectors: List[str] = None
    ) -> Document:
        """
        Asynchronously scrape a single URL.
        
        Args:
            url: URL to scrape
            content_selector: CSS selector for main content
            remove_selectors: CSS selectors for elements to remove
            
        Returns:
            Document with scraped content
        """
        # Run synchronous scrape in executor
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.scrape_url,
            url,
            content_selector,
            remove_selectors
        )
    
    async def scrape_urls_async(
        self,
        urls: List[str],
        content_selector: Optional[str] = None,
        remove_selectors: List[str] = None,
        max_concurrent: int = 5
    ) -> List[Document]:
        """
        Asynchronously scrape multiple URLs with concurrency limit.
        
        Args:
            urls: List of URLs to scrape
            content_selector: CSS selector for main content
            remove_selectors: CSS selectors for elements to remove
            max_concurrent: Maximum concurrent requests
            
        Returns:
            List of Document objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def scrape_with_semaphore(url):
            async with semaphore:
                try:
                    return await self.scrape_url_async(url, content_selector, remove_selectors)
                except Exception as e:
                    print(f"Error scraping {url}: {e}")
                    return None
        
        tasks = [scrape_with_semaphore(url) for url in urls]
        results = await asyncio.gather(*tasks)
        
        # Filter out None results
        return [doc for doc in results if doc is not None]
