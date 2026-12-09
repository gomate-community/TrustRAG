from trustrag.modules.engine.websearch import FirecrawlEngine


if __name__ == "__main__":
    # Reads FIRECRAWL_API_KEY from the environment, or pass api_key="fc-..."
    # Set scrape_content=True to get each page's content as Markdown in 'body'
    searcher = FirecrawlEngine(timeout=20, scrape_content=False)
    results = searcher.search("韩国总统 尹锡悦", top_k=5)
    # Print the search results
    searcher.print_results(results)
