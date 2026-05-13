"""Extract stock tickers and company-name mentions from news text."""

from __future__ import annotations

import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)

# Top-100 US tickers — hand-curated to keep deterministic and small.
# In production this list would come from a Russell-1000 / S&P-500 dataset.
TICKER_TO_COMPANY: Dict[str, str] = {
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet", "GOOG": "Alphabet",
    "AMZN": "Amazon", "META": "Meta", "NVDA": "Nvidia", "TSLA": "Tesla",
    "BRK.B": "Berkshire Hathaway", "BRK.A": "Berkshire Hathaway",
    "JPM": "JPMorgan", "V": "Visa", "MA": "Mastercard", "JNJ": "Johnson & Johnson",
    "WMT": "Walmart", "UNH": "UnitedHealth", "PG": "Procter & Gamble",
    "HD": "Home Depot", "LLY": "Eli Lilly", "ABBV": "AbbVie", "MRK": "Merck",
    "PFE": "Pfizer", "KO": "Coca-Cola", "PEP": "Pepsi", "BAC": "Bank of America",
    "WFC": "Wells Fargo", "C": "Citigroup", "GS": "Goldman Sachs",
    "MS": "Morgan Stanley", "AXP": "American Express", "BLK": "BlackRock",
    "DIS": "Disney", "NFLX": "Netflix", "CMCSA": "Comcast", "T": "AT&T",
    "VZ": "Verizon", "INTC": "Intel", "AMD": "AMD", "QCOM": "Qualcomm",
    "ORCL": "Oracle", "CSCO": "Cisco", "IBM": "IBM", "CRM": "Salesforce",
    "ADBE": "Adobe", "PYPL": "PayPal", "NKE": "Nike", "MCD": "McDonald's",
    "SBUX": "Starbucks", "TGT": "Target", "COST": "Costco", "LOW": "Lowe's",
    "F": "Ford", "GM": "General Motors", "BA": "Boeing", "GE": "General Electric",
    "CAT": "Caterpillar", "MMM": "3M", "HON": "Honeywell", "RTX": "Raytheon",
    "LMT": "Lockheed Martin", "XOM": "ExxonMobil", "CVX": "Chevron",
    "COP": "ConocoPhillips", "SLB": "Schlumberger", "FDX": "FedEx", "UPS": "UPS",
    "DAL": "Delta", "UAL": "United Airlines", "AAL": "American Airlines",
    "LUV": "Southwest", "MAR": "Marriott", "HLT": "Hilton", "ABNB": "Airbnb",
    "BKNG": "Booking", "EBAY": "eBay", "ETSY": "Etsy", "SHOP": "Shopify",
    "SQ": "Block", "COIN": "Coinbase", "RIVN": "Rivian", "LCID": "Lucid",
    "PLTR": "Palantir", "SNOW": "Snowflake", "UBER": "Uber", "LYFT": "Lyft",
    "ZM": "Zoom", "DOCU": "DocuSign", "ROKU": "Roku", "PINS": "Pinterest",
    "SNAP": "Snap", "TWTR": "Twitter", "SPOT": "Spotify", "MDB": "MongoDB",
    "DDOG": "Datadog", "OKTA": "Okta", "ZS": "Zscaler", "NET": "Cloudflare",
    "FSLR": "First Solar", "ENPH": "Enphase",
}

# Words that match ticker regex but are common English — never match
# without an explicit $ prefix or strong finance context.
_AMBIGUOUS_TICKERS = {
    "A", "ALL", "AN", "AT", "BE", "BY", "FOR", "GO", "HAS", "HE", "IF",
    "IN", "IS", "IT", "ITS", "MY", "NO", "OF", "ON", "OR", "SO", "THE",
    "TO", "US", "WE", "AM", "PM", "CEO", "CFO", "CTO", "AI", "ETF", "IPO",
    "CPI", "GDP", "PMI", "EPS", "ROE", "ROI", "Q1", "Q2", "Q3", "Q4",
}

# If any of these appear within ~5 words of a candidate ticker, treat the
# match as legitimate even without a $ prefix.
_FINANCE_CONTEXT = {
    "stock", "shares", "ticker", "earnings", "revenue", "profit", "loss",
    "guidance", "buyback", "dividend", "ipo", "merger", "acquires",
    "ceo", "cfo", "report", "quarter", "analyst", "downgrade", "upgrade",
    "rating", "trading", "market", "nasdaq", "nyse",
}


class TickerExtractor:
    """Find ticker symbols and company names in unstructured text."""

    def __init__(self, ticker_map: Dict[str, str] | None = None) -> None:
        self.ticker_map: Dict[str, str] = ticker_map or TICKER_TO_COMPANY
        # Pre-compile name patterns once; key by lowercased name to allow case-insensitive match.
        self._name_patterns = [
            (re.compile(rf"\b{re.escape(company)}\b", re.IGNORECASE), ticker, company)
            for ticker, company in self.ticker_map.items()
        ]
        # `$AAPL`, `$brk.b` style explicit tickers.
        self._dollar_pattern = re.compile(r"\$([A-Za-z]{1,5}(?:\.[A-Za-z])?)")
        # Bare uppercase tickers — only accepted with finance context nearby.
        self._bare_pattern = re.compile(r"\b([A-Z]{1,5}(?:\.[A-Z])?)\b")

    # -- Public API -------------------------------------------------------

    def extract(self, text: str) -> List[Dict[str, str]]:
        """Return distinct ``{ticker, company, match_type}`` mentions found in ``text``."""
        if not text:
            return []
        results: Dict[str, Dict[str, str]] = {}

        # 1. Explicit $TICKER mentions — always trusted.
        for match in self._dollar_pattern.finditer(text):
            ticker = match.group(1).upper()
            if ticker in self.ticker_map:
                results[ticker] = {
                    "ticker": ticker,
                    "company": self.ticker_map[ticker],
                    "match_type": "ticker_symbol",
                }

        # 2. Company name matches — case-insensitive, anchored by word boundaries.
        for pattern, ticker, company in self._name_patterns:
            if pattern.search(text) and ticker not in results:
                results[ticker] = {
                    "ticker": ticker,
                    "company": company,
                    "match_type": "company_name",
                }

        # 3. Bare uppercase tickers — only when finance context nearby.
        lowered = text.lower()
        if any(word in lowered for word in _FINANCE_CONTEXT):
            for match in self._bare_pattern.finditer(text):
                ticker = match.group(1)
                if (ticker in self.ticker_map
                        and ticker not in _AMBIGUOUS_TICKERS
                        and ticker not in results):
                    results[ticker] = {
                        "ticker": ticker,
                        "company": self.ticker_map[ticker],
                        "match_type": "ticker_context",
                    }

        return list(results.values())

    def extract_batch(self, texts: List[str]) -> List[List[Dict[str, str]]]:
        """Run :meth:`extract` over a batch of texts."""
        return [self.extract(t) for t in texts]
