import requests
import pandas as pd
import time
from datetime import datetime, timedelta
import json
from bs4 import BeautifulSoup
import re
from typing import Dict, List, Optional, Tuple
import logging
from urllib.parse import quote, urlencode
import yfinance as yf
from feedparser import parse as feedparse
import warnings

warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ImprovedESGNewsCollector:
    def __init__(self):
        self.companies = {
            "BP.L": "BP plc",
            "SHEL.L": "Shell plc",
            "CNA.L": "Centrica plc",
            "SSE.L": "SSE plc",
            "NG.L": "National Grid plc",
            "ENQ.L": "EnQuest plc",
            "GENL.L": "Genel Energy plc",
            "TLW.L": "Tullow Oil plc",
            "SVT.L": "Severn Trent plc",
            "SQZ.L": "Serica Energy plc",
            "DEC.L": "Diversified Energy Company plc",
            "ITM.L": "ITM Power plc",
            "AFC.L": "AFC Energy plc",
            "PHAR.L": "Pharos Energy plc",
            "BEG.L": "Begbies Traynor Group plc",
            "UU.L": "United Utilities Group plc",
            "TRIG.L": "The Renewables Infrastructure Group Limited",
            "PNN.L": "Pennon Group plc",
            "TGA.L": "Thungela Resources Limited",
        }

        # Enhanced ESG keywords with weights for better scoring
        self.esg_keywords = {
            # High priority ESG terms (weight 3)
            "esg": 3,
            "sustainability": 3,
            "carbon neutral": 3,
            "net zero": 3,
            "renewable energy": 3,
            "green hydrogen": 3,
            "climate strategy": 3,
            "environmental policy": 3,
            "sustainable finance": 3,
            # Medium priority terms (weight 2)
            "environmental": 2,
            "carbon": 2,
            "emissions": 2,
            "renewable": 2,
            "clean energy": 2,
            "solar": 2,
            "wind": 2,
            "governance": 2,
            "sustainable": 2,
            "green": 2,
            "climate": 2,
            "biodiversity": 2,
            "energy transition": 2,
            "decarbonisation": 2,
            "circular economy": 2,
            # Lower priority but relevant (weight 1)
            "social": 1,
            "diversity": 1,
            "inclusion": 1,
            "transparency": 1,
            "ethics": 1,
            "responsibility": 1,
            "stakeholder": 1,
            "community": 1,
            "safety": 1,
            "health": 1,
            "risk management": 1,
        }

        # Company name variations for better matching
        self.company_variations = self._create_company_variations()

        self.news_data = []
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
        )

    def _create_company_variations(self) -> Dict[str, List[str]]:
        """Create variations of company names for better matching"""
        variations = {}
        for symbol, company in self.companies.items():
            company_base = (
                company.replace(" plc", "")
                .replace(" Limited", "")
                .replace(" Group", "")
            )
            variations[symbol] = [
                company,  # Full name: "BP plc"
                company_base,  # Base name: "BP"
                company.upper(),  # Upper case
                company.lower(),  # Lower case
            ]

            # Add common abbreviations
            if "National Grid" in company:
                variations[symbol].extend(["National Grid", "NG"])
            elif "ITM Power" in company:
                variations[symbol].extend(["ITM Power", "ITM"])
            elif "Shell" in company:
                variations[symbol].extend(["Shell", "Royal Dutch Shell"])
            # Add more as needed

        return variations

    def calculate_company_relevance(self, text: str, symbol: str) -> float:
        """Calculate how relevant an article is to a specific company"""
        if not text:
            return 0.0

        text_lower = text.lower()
        company_names = self.company_variations.get(symbol, [])

        relevance_score = 0.0
        word_count = len(text.split())

        for name in company_names:
            name_lower = name.lower()

            # Count mentions
            mentions = text_lower.count(name_lower)

            if mentions > 0:
                # Higher score for mentions in title vs summary
                title_weight = (
                    3.0
                    if any(
                        name_lower in title_part.lower()
                        for title_part in text[:100].split()
                    )
                    else 1.0
                )

                # Score based on mention frequency and position
                relevance_score += mentions * title_weight

        # Normalize by text length
        if word_count > 0:
            relevance_score = (relevance_score / word_count) * 100

        return min(relevance_score, 10.0)

    def calculate_esg_relevance(self, text: str) -> float:
        """Improved ESG relevance scoring"""
        if not text:
            return 0.0

        text_lower = text.lower()
        score = 0
        word_count = len(text.split())

        # Weight keywords by importance
        for keyword, weight in self.esg_keywords.items():
            if keyword.lower() in text_lower:
                count = text_lower.count(keyword.lower())
                score += count * weight

        # Normalize to 0-10 scale
        if word_count > 0:
            normalized_score = (score / word_count) * 20  # Adjust multiplier as needed
            return min(normalized_score, 10.0)

        return 0.0

    def is_esg_and_company_relevant(
        self,
        text: str,
        symbol: str,
        min_esg_score: float = 1.0,
        min_company_score: float = 1.0,
    ) -> Tuple[bool, float, float]:
        """Check if article is both ESG-relevant AND company-relevant"""
        esg_score = self.calculate_esg_relevance(text)
        company_score = self.calculate_company_relevance(text, symbol)

        is_relevant = esg_score >= min_esg_score and company_score >= min_company_score

        return is_relevant, esg_score, company_score

    def clean_html_summary(self, html_text: str) -> str:
        """Clean HTML from summary text"""
        if not html_text:
            return ""

        try:
            soup = BeautifulSoup(str(html_text), "html.parser")

            # Extract main article title (first link)
            first_link = soup.find("a")
            if first_link:
                clean_text = first_link.get_text(strip=True)
                return clean_text
            else:
                return soup.get_text(strip=True)

        except Exception as e:
            # Fallback: remove HTML tags with regex
            clean_text = re.sub("<[^<]+?>", "", str(html_text))
            return clean_text.strip()

    def collect_google_news_rss(
        self, company_name: str, symbol: str, start_date: str, end_date: str
    ) -> List[Dict]:
        """Enhanced Google News collection with better filtering"""
        logger.info(f"Collecting Google News for {company_name}")
        news_items = []

        try:
            # More targeted queries focusing on company + strong ESG terms
            queries = [
                f'"{company_name}" sustainability strategy',
                f'"{company_name}" climate change',
                f'"{company_name}" renewable energy',
                f'"{company_name}" ESG report',
                f'"{company_name}" carbon emissions',
                f'"{company_name}" net zero',
                f'"{company_name}" energy transition',
            ]

            for query in queries:
                try:
                    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-GB&gl=GB&ceid=GB:en"

                    response = self.session.get(url, timeout=15)
                    if response.status_code == 200:
                        feed = feedparse(response.content)

                        for entry in feed.entries:
                            title = entry.get("title", "")
                            summary = entry.get("summary", "")

                            # Clean HTML from summary
                            clean_summary = self.clean_html_summary(summary)
                            full_text = f"{title} {clean_summary}"

                            # Check relevance with improved scoring
                            is_relevant, esg_score, company_score = (
                                self.is_esg_and_company_relevant(
                                    full_text,
                                    symbol,
                                    min_esg_score=1.0,
                                    min_company_score=1.5,
                                )
                            )

                            if is_relevant:
                                pub_date = None
                                if (
                                    hasattr(entry, "published_parsed")
                                    and entry.published_parsed
                                ):
                                    pub_date = datetime(*entry.published_parsed[:6])

                                # Filter by date range
                                if pub_date and self._is_in_date_range(
                                    pub_date, start_date, end_date
                                ):
                                    news_item = {
                                        "symbol": symbol,
                                        "company": company_name,
                                        "title": title,
                                        "summary": clean_summary,
                                        "url": entry.get("link", ""),
                                        "published_date": pub_date,
                                        "source": "Google News",
                                        "esg_relevance": round(esg_score, 2),
                                        "company_relevance": round(company_score, 2),
                                        "combined_score": round(
                                            (esg_score + company_score) / 2, 2
                                        ),
                                    }
                                    news_items.append(news_item)

                    time.sleep(1.5)  # Rate limiting

                except Exception as e:
                    logger.warning(f"Error with query '{query}': {str(e)}")
                    continue

        except Exception as e:
            logger.error(f"Error collecting Google News for {company_name}: {str(e)}")

        return news_items

    def collect_yahoo_finance_news(
        self, symbol: str, company_name: str, start_date: str, end_date: str
    ) -> List[Dict]:
        """Enhanced Yahoo Finance collection"""
        logger.info(f"Collecting Yahoo Finance news for {company_name}")
        news_items = []

        try:
            # Try different symbol formats
            symbols_to_try = [
                symbol,
                symbol.replace(".L", ""),
                f"{symbol.split('.')[0]}.LN",
            ]

            for sym in symbols_to_try:
                try:
                    ticker = yf.Ticker(sym)
                    news = ticker.news

                    if news:
                        for item in news:
                            title = item.get("title", "")
                            summary = item.get("summary", "")
                            full_text = f"{title} {summary}"

                            # Enhanced relevance checking
                            is_relevant, esg_score, company_score = (
                                self.is_esg_and_company_relevant(
                                    full_text,
                                    symbol,
                                    min_esg_score=1.5,
                                    min_company_score=2.0,
                                )
                            )

                            if is_relevant:
                                pub_timestamp = item.get("providerPublishTime", 0)
                                pub_date = (
                                    datetime.fromtimestamp(pub_timestamp)
                                    if pub_timestamp
                                    else None
                                )

                                if pub_date and self._is_in_date_range(
                                    pub_date, start_date, end_date
                                ):
                                    news_item = {
                                        "symbol": symbol,
                                        "company": company_name,
                                        "title": title,
                                        "summary": summary,
                                        "url": item.get("link", ""),
                                        "published_date": pub_date,
                                        "source": "Yahoo Finance",
                                        "esg_relevance": round(esg_score, 2),
                                        "company_relevance": round(company_score, 2),
                                        "combined_score": round(
                                            (esg_score + company_score) / 2, 2
                                        ),
                                    }
                                    news_items.append(news_item)
                        break  # Success, don't try other symbols

                except Exception as e:
                    logger.debug(f"Failed with symbol {sym}: {str(e)}")
                    continue

        except Exception as e:
            logger.error(
                f"Error collecting Yahoo Finance news for {company_name}: {str(e)}"
            )

        return news_items

    def collect_newsapi_data(
        self,
        company_name: str,
        symbol: str,
        api_key: str,
        start_date: str,
        end_date: str,
    ) -> List[Dict]:
        """Enhanced NewsAPI collection"""
        if not api_key or "YOUR_" in api_key:
            return []

        logger.info(f"Collecting NewsAPI data for {company_name}")
        news_items = []

        try:
            # Focused queries
            queries = [
                f'"{company_name}" AND (ESG OR sustainability OR "climate strategy")',
                f'"{company_name}" AND ("renewable energy" OR "clean energy")',
                f'"{company_name}" AND ("carbon emissions" OR "net zero")',
            ]

            for query in queries:
                try:
                    url = "https://newsapi.org/v2/everything"
                    params = {
                        "q": query,
                        "from": start_date,
                        "to": end_date,
                        "language": "en",
                        "sortBy": "publishedAt",
                        "pageSize": 50,
                        "apiKey": api_key,
                        "domains": "reuters.com,bbc.com,theguardian.com,ft.com,bloomberg.com,esgdive.com",
                    }

                    response = self.session.get(url, params=params, timeout=10)
                    if response.status_code == 200:
                        data = response.json()

                        for article in data.get("articles", []):
                            title = article.get("title", "")
                            description = article.get("description", "")
                            content = article.get("content", "")

                            full_text = f"{title} {description} {content}"

                            # Enhanced filtering
                            is_relevant, esg_score, company_score = (
                                self.is_esg_and_company_relevant(
                                    full_text,
                                    symbol,
                                    min_esg_score=2.0,
                                    min_company_score=2.0,
                                )
                            )

                            if is_relevant:
                                pub_date = self.parse_date(
                                    article.get("publishedAt", "")
                                )

                                news_item = {
                                    "symbol": symbol,
                                    "company": company_name,
                                    "title": title,
                                    "summary": description,
                                    "url": article.get("url", ""),
                                    "published_date": pub_date,
                                    "source": article.get("source", {}).get(
                                        "name", "NewsAPI"
                                    ),
                                    "esg_relevance": round(esg_score, 2),
                                    "company_relevance": round(company_score, 2),
                                    "combined_score": round(
                                        (esg_score + company_score) / 2, 2
                                    ),
                                }
                                news_items.append(news_item)

                    time.sleep(1)

                except Exception as e:
                    logger.warning(f"Error with NewsAPI query '{query}': {str(e)}")
                    continue

        except Exception as e:
            logger.error(f"Error collecting NewsAPI data for {company_name}: {str(e)}")

        return news_items

    def _is_in_date_range(self, date: datetime, start_date: str, end_date: str) -> bool:
        """Check if date is within specified range"""
        try:
            start = datetime.strptime(start_date, "%Y-%m-%d")
            end = datetime.strptime(end_date, "%Y-%m-%d")
            return start <= date <= end
        except:
            return True  # Include if can't parse dates

    def parse_date(self, date_str: str) -> Optional[datetime]:
        """Enhanced date parsing"""
        if not date_str:
            return None

        formats = [
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%d %b %Y",
            "%b %d, %Y",
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except (ValueError, TypeError):
                continue

        return None

    def categorize_esg(self, text: str) -> str:
        """Categorize articles into E, S, G"""
        if not text:
            return "Environmental"  # Default for energy companies

        text_lower = text.lower()

        environmental_keywords = [
            "environmental",
            "climate",
            "carbon",
            "emissions",
            "renewable",
            "green",
            "sustainability",
            "solar",
            "wind",
            "hydrogen",
            "biodiversity",
            "pollution",
            "waste",
            "water",
            "energy transition",
            "net zero",
            "clean energy",
            "decarbonisation",
        ]

        social_keywords = [
            "social",
            "community",
            "safety",
            "health",
            "diversity",
            "inclusion",
            "human rights",
            "employee",
            "stakeholder",
            "supply chain",
            "local",
            "workforce",
            "training",
            "education",
        ]

        governance_keywords = [
            "governance",
            "board",
            "transparency",
            "ethics",
            "compliance",
            "risk management",
            "executive",
            "shareholder",
            "oversight",
            "audit",
            "disclosure",
            "accountability",
        ]

        e_score = sum(1 for kw in environmental_keywords if kw in text_lower)
        s_score = sum(1 for kw in social_keywords if kw in text_lower)
        g_score = sum(1 for kw in governance_keywords if kw in text_lower)

        if e_score >= s_score and e_score >= g_score:
            return "Environmental"
        elif s_score >= g_score:
            return "Social"
        elif g_score > 0:
            return "Governance"
        else:
            return "Environmental"  # Default for energy sector

    def collect_all_news(
        self,
        newsapi_key: str = None,
        start_date: str = "2018-01-01",
        end_date: str = "2024-12-31",
        test_mode: bool = False,
        min_combined_score: float = 2.0,
    ):
        """Enhanced collection with better filtering"""
        logger.info("Starting improved ESG news collection")

        all_news = []
        companies_to_process = list(self.companies.items())

        if test_mode:
            companies_to_process = companies_to_process[:3]
            logger.info("Running in test mode - first 3 companies only")

        for symbol, company_name in companies_to_process:
            logger.info(f"Processing {company_name} ({symbol})")

            company_news = []

            # Collect from multiple sources
            sources = [
                (
                    "Google News",
                    lambda: self.collect_google_news_rss(
                        company_name, symbol, start_date, end_date
                    ),
                ),
                (
                    "Yahoo Finance",
                    lambda: self.collect_yahoo_finance_news(
                        symbol, company_name, start_date, end_date
                    ),
                ),
            ]

            # Add NewsAPI if key provided
            if newsapi_key and "YOUR_" not in str(newsapi_key):
                sources.append(
                    (
                        "NewsAPI",
                        lambda: self.collect_newsapi_data(
                            company_name, symbol, newsapi_key, start_date, end_date
                        ),
                    )
                )

            for source_name, collect_func in sources:
                try:
                    logger.info(f"  Collecting from {source_name}")
                    news = collect_func()

                    # Filter by combined score
                    filtered_news = [
                        item
                        for item in news
                        if item.get("combined_score", 0) >= min_combined_score
                    ]

                    company_news.extend(filtered_news)
                    logger.info(
                        f"    Found {len(filtered_news)} high-quality articles (>{min_combined_score} score)"
                    )

                except Exception as e:
                    logger.error(f"  Error collecting from {source_name}: {str(e)}")

                time.sleep(2)  # Rate limiting

            # Add ESG categories to company news
            for item in company_news:
                item["esg_category"] = self.categorize_esg(
                    f"{item['title']} {item['summary']}"
                )

            all_news.extend(company_news)
            logger.info(f"  Total for {company_name}: {len(company_news)} articles")

            time.sleep(3)  # Rate limiting between companies

        # Remove duplicates by title and company
        seen = set()
        unique_news = []
        for item in all_news:
            key = (item.get("title", "").lower().strip(), item.get("company", ""))
            if key not in seen:
                seen.add(key)
                unique_news.append(item)

        self.news_data = unique_news
        logger.info(
            f"Final collection: {len(unique_news)} unique, high-quality ESG articles"
        )

        return unique_news

    def save_to_csv(self, filename: str = "improved_esg_news_2018_2024.csv"):
        """Save with enhanced data structure"""
        if not self.news_data:
            logger.warning("No news data to save")
            return pd.DataFrame()

        df = pd.DataFrame(self.news_data)

        # Clean and format
        df["published_date"] = pd.to_datetime(df["published_date"], errors="coerce")
        df = df.sort_values("published_date", ascending=False, na_position="last")

        # Add derived fields
        df["year"] = df["published_date"].dt.year
        df["month"] = df["published_date"].dt.month

        # Round scores
        for col in ["esg_relevance", "company_relevance", "combined_score"]:
            if col in df.columns:
                df[col] = df[col].round(2)

        # Save
        df.to_csv(filename, index=False, encoding="utf-8")
        logger.info(f"Saved {len(df)} articles to {filename}")

        # Save summary
        self._save_enhanced_summary(df, filename.replace(".csv", "_summary.txt"))

        return df

    def _save_enhanced_summary(self, df: pd.DataFrame, filename: str):
        """Enhanced summary report"""
        with open(filename, "w") as f:
            f.write("Improved ESG News Collection Summary\n")
            f.write("=" * 45 + "\n\n")

            f.write(f"Total articles: {len(df)}\n")
            f.write(
                f"Date range: {df['published_date'].min()} to {df['published_date'].max()}\n"
            )
            f.write(f"Companies covered: {df['company'].nunique()}\n")
            f.write(f"Average ESG relevance: {df['esg_relevance'].mean():.2f}\n")
            f.write(
                f"Average company relevance: {df['company_relevance'].mean():.2f}\n"
            )
            f.write(f"Average combined score: {df['combined_score'].mean():.2f}\n\n")

            f.write("Quality Distribution:\n")
            f.write(
                f"  High quality (combined score ≥5.0): {len(df[df['combined_score'] >= 5.0])}\n"
            )
            f.write(
                f"  Medium quality (3.0-4.9): {len(df[(df['combined_score'] >= 3.0) & (df['combined_score'] < 5.0)])}\n"
            )
            f.write(
                f"  Lower quality (2.0-2.9): {len(df[(df['combined_score'] >= 2.0) & (df['combined_score'] < 3.0)])}\n\n"
            )

            f.write("ESG Categories:\n")
            for cat, count in df["esg_category"].value_counts().items():
                f.write(f"  {cat}: {count}\n")

            f.write(f"\nTop companies by article count:\n")
            for company, count in df["company"].value_counts().head(10).items():
                avg_score = df[df["company"] == company]["combined_score"].mean()
                f.write(
                    f"  {company}: {count} articles (avg quality: {avg_score:.2f})\n"
                )


# Example usage
if __name__ == "__main__":
    print("Starting Improved ESG News Collection")
    print("=" * 50)

    collector = ImprovedESGNewsCollector()

    try:
        # Test mode first
        print("Running test mode...")
        test_data = collector.collect_all_news(
            newsapi_key="737a0b28189446a9b5beb3424c65d93f",  # Add your key if available
            start_date="2023-01-01",
            end_date="2024-12-31",
            test_mode=True,
            min_combined_score=2.5,  # Higher quality threshold
        )

        if test_data:
            print(f"Test successful! Found {len(test_data)} high-quality articles")
            print("\nSample articles:")
            for item in test_data[:3]:
                print(f"  • {item['company']}: {item['title'][:60]}...")
                print(
                    f"    ESG: {item['esg_relevance']}, Company: {item['company_relevance']}, Combined: {item['combined_score']}"
                )

            # Full collection
            print(f"\nRunning full collection...")
            full_data = collector.collect_all_news(
                start_date="2018-01-01",
                end_date="2024-12-31",
                test_mode=False,
                min_combined_score=2.0,
            )

            # Save results
            df = collector.save_to_csv("improved_esg_news_2018_2024.csv")

            print(f"\n✅ Collection complete!")
            print(f"📊 Final dataset: {len(df)} high-quality ESG articles")
            print(f"🎯 Average quality score: {df['combined_score'].mean():.2f}")

        else:
            print("No articles found. Check network connection or try with API keys.")

    except Exception as e:
        logger.error(f"Collection failed: {str(e)}")
        print(f"Error: {str(e)}")
