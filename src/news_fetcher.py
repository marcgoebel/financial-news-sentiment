"""Fetch financial news from RSS feeds or scrape headlines from web pages."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import feedparser
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/16.6 Safari/605.1.15"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class NewsFetcher:
    """Collect news articles from RSS feeds and HTML pages."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = (config or {}).get("news", {})
        self.feeds: List[Dict[str, str]] = cfg.get("feeds", [])
        self.max_articles: int = int(cfg.get("max_articles", 50))
        self.delay_s: float = float(cfg.get("delay_between_requests", 1.5))
        self.session = requests.Session()
        self.session.headers.update(_DEFAULT_HEADERS)

    # -- RSS --------------------------------------------------------------

    def fetch_rss(self, feed_url: str, source_name: str = "rss") -> List[Dict[str, Any]]:
        """Parse a single RSS feed; return a list of normalized article dicts."""
        logger.info("Fetching RSS: %s", source_name)
        try:
            parsed = feedparser.parse(feed_url)
        except Exception as exc:  # noqa: BLE001 — feedparser raises broad errors
            logger.error("Failed to fetch %s: %s", feed_url, exc)
            return []

        articles: List[Dict[str, Any]] = []
        for entry in parsed.entries:
            articles.append({
                "title": (entry.get("title") or "").strip(),
                "summary": (entry.get("summary") or "").strip(),
                "link": entry.get("link"),
                "published": entry.get("published") or entry.get("updated"),
                "source": source_name,
            })
        logger.info("  %s: %d articles", source_name, len(articles))
        return articles

    def fetch_multiple_feeds(
        self, feeds: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, Any]]:
        """Sequentially fetch a list of RSS feeds and deduplicate by URL."""
        feeds = feeds or self.feeds
        all_articles: List[Dict[str, Any]] = []
        for feed in feeds:
            articles = self.fetch_rss(feed["url"], feed.get("name", feed["url"]))
            all_articles.extend(articles)
            time.sleep(self.delay_s)

        seen = set()
        unique: List[Dict[str, Any]] = []
        for article in all_articles:
            key = article.get("link") or article.get("title")
            if key and key not in seen:
                seen.add(key)
                unique.append(article)

        if len(unique) < len(all_articles):
            logger.info("Removed %d duplicates across feeds", len(all_articles) - len(unique))
        return unique[: self.max_articles]

    # -- HTML scraping ----------------------------------------------------

    def fetch_from_url(self, url: str, source_name: str = "web") -> List[Dict[str, Any]]:
        """Scrape headlines + teasers from an HTML news page."""
        logger.info("Scraping page: %s", url)
        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error("Could not fetch %s: %s", url, exc)
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        articles: List[Dict[str, Any]] = []
        for headline in soup.select("h2 a, h3 a, article a[href]"):
            title = headline.get_text(strip=True)
            if len(title) < 15:  # filter nav links & taxonomy chips
                continue
            articles.append({
                "title": title,
                "summary": None,
                "link": headline.get("href"),
                "published": None,
                "source": source_name,
            })
        logger.info("  %s: %d headlines", source_name, len(articles))
        return articles
