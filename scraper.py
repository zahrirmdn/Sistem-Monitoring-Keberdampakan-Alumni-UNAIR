"""
scraper.py — Hybrid Data Pulling Module (News + Twitter/X)
============================================================
Fetches media mentions of UNAIR alumni from TWO sources:

  1. **Google News** — via the ``GoogleNews`` library
  2. **Twitter / X**  — via the ``apify-client`` library (Apify cloud actors)

Both scrapers produce a *unified* DataFrame schema:

  title_or_text  — Headline (news) or tweet text (Twitter)
  date           — Publication / tweet date string
  source         — "News" or "X/Twitter"
  link           — Full URL to the article or tweet

Target keywords
---------------
  • "Alumni UNAIR"
  • "Lulusan Universitas Airlangga"

Credential management
---------------------
  The Apify API token is loaded from a ``.env`` file using ``python-dotenv``.
  If the token is missing, the Twitter scraper is skipped gracefully and only
  Google News data is returned.

Error handling
--------------
  • Network timeouts       → caught and logged, returns empty DataFrame
  • Empty results          → returns empty DataFrame with correct schema
  • Missing .env / token   → Twitter scraper skipped, News-only fallback
  • Malformed entries      → silently skipped per-row
"""

from __future__ import annotations

import logging
import os
import subprocess
import glob
from typing import List, Optional

import pandas as pd
from GoogleNews import GoogleNews

# ---------------------------------------------------------------------------
# Logger configuration
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

# ---------------------------------------------------------------------------
# Load environment variables from .env (safe — no crash if file is missing)
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv()  # Reads .env in the project root
    logger.info(".env file loaded successfully.")
except ImportError:
    logger.warning("python-dotenv not installed. Skipping .env loading.")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# The keywords we monitor.  Both scrapers use the same set.
TARGET_KEYWORDS: List[str] = [
    "Alumni UNAIR",
    "Lulusan Universitas Airlangga",
]

# Unified empty DataFrame schema — returned on error / no results.
UNIFIED_COLUMNS = ["title_or_text", "date", "source", "link"]
_EMPTY_DF = pd.DataFrame(columns=UNIFIED_COLUMNS)


# ===========================================================================
# 1. GOOGLE NEWS SCRAPER (unchanged core logic)
# ===========================================================================

class NewsScraper:
    """Fetch recent Google News articles for a list of keyword queries.

    Parameters
    ----------
    lang : str
        Language code passed to GoogleNews (default ``"id"`` for Indonesian).
    period : str
        Time window, e.g. ``"7d"`` for last 7 days, ``"30d"`` for 30 days.
    max_results : int
        Maximum articles *per keyword* to retrieve.

    Example
    -------
    >>> scraper = NewsScraper(period="7d")
    >>> df = scraper.fetch()
    >>> print(df.head())
    """

    def __init__(
        self,
        lang: str = "id",
        period: str = "7d",
        max_results: int = 50,
    ) -> None:
        self.lang = lang
        self.period = period
        self.max_results = max_results

    # -----------------------------------------------------------------------
    # Core fetching logic
    # -----------------------------------------------------------------------
    def fetch(
        self,
        keywords: List[str] | None = None,
    ) -> pd.DataFrame:
        """Run the scraper and return a deduplicated, unified DataFrame.

        Returns
        -------
        pd.DataFrame
            Columns: ``title_or_text``, ``date``, ``source``, ``link``.
        """
        keywords = keywords or TARGET_KEYWORDS
        all_rows: List[dict] = []

        for kw in keywords:
            rows = self._fetch_keyword(kw)
            all_rows.extend(rows)

        if not all_rows:
            logger.warning("Google News: No articles found for any keyword.")
            return _EMPTY_DF.copy()

        df = pd.DataFrame(all_rows)

        # ----- Deduplication ------------------------------------------------
        before = len(df)
        df.drop_duplicates(subset=["title_or_text"], keep="first", inplace=True)
        after = len(df)
        if before != after:
            logger.info("Google News: Removed %d duplicate articles.", before - after)

        df.reset_index(drop=True, inplace=True)
        logger.info("Google News: Returning %d unique articles.", len(df))
        return df

    # -----------------------------------------------------------------------
    # Per-keyword helper
    # -----------------------------------------------------------------------
    def _fetch_keyword(self, keyword: str) -> List[dict]:
        """Fetch articles for a single keyword from Google News."""
        logger.info("Google News: Fetching for keyword '%s' …", keyword)
        rows: List[dict] = []

        try:
            gn = GoogleNews(lang=self.lang, period=self.period)
            gn.get_news(keyword)
            results = gn.results(sort=True)

            if not results:
                logger.info("  → 0 results for '%s'.", keyword)
                return rows

            for item in results[: self.max_results]:
                try:
                    # Map to unified schema: title → title_or_text, source = "News"
                    title = item.get("title", "")
                    desc = item.get("desc", "")
                    # Combine title + description for richer text content
                    text = f"{title}. {desc}" if desc else title
                    rows.append(
                        {
                            "title_or_text": text,
                            "date": item.get("date", ""),
                            "source": "News",
                            "link": item.get("link", ""),
                        }
                    )
                except (KeyError, TypeError) as exc:
                    logger.debug("Skipping malformed entry: %s", exc)

            logger.info("  → %d articles fetched for '%s'.", len(rows), keyword)

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Google News: Failed for '%s': %s", keyword, exc, exc_info=True
            )

        return rows


# ===========================================================================
# 2. TWITTER / X SCRAPER (Apify-based)
# ===========================================================================

class TwitterScraper:
    """Fetch tweets related to UNAIR alumni via Tweet Harvest.
    """

    # Tweet Harvest CLI uses the auth_token cookie
    def __init__(
        self,
        auth_token: Optional[str] = None,
        max_tweets: int = 50,
    ) -> None:
        self.auth_token = auth_token or os.getenv("TWITTER_AUTH_TOKEN", "")
        self.max_tweets = max_tweets

    # -----------------------------------------------------------------------
    # Token validation
    # -----------------------------------------------------------------------
    def _is_token_valid(self) -> bool:
        """Check whether a Twitter auth_token is available."""
        if not self.auth_token or not self.auth_token.strip():
            logger.warning(
                "Twitter scraper: TWITTER_AUTH_TOKEN is empty or not set. "
                "Create a .env file with TWITTER_AUTH_TOKEN=your_token_here. "
                "Skipping Twitter/X scraping."
            )
            return False
        return True

    # -----------------------------------------------------------------------
    # Core fetching logic
    # -----------------------------------------------------------------------
    def fetch(
        self,
        keywords: List[str] | None = None,
    ) -> pd.DataFrame:
        """Search Twitter/X for keyword mentions and return a unified DataFrame.

        Returns
        -------
        pd.DataFrame
            Columns: ``title_or_text``, ``date``, ``source``, ``link``.
            Empty DataFrame if the token is missing or the API call fails.
        """
        # --- Guard: token check ---
        if not self._is_token_valid():
            return _EMPTY_DF.copy()

        keywords = keywords or TARGET_KEYWORDS
        # Tweet Harvest prefers simple OR queries: "Keyword A" OR "Keyword B"
        search_query = " OR ".join(f'"{kw}"' for kw in keywords)
        logger.info("Twitter scraper: Searching for: %s", search_query)

        filename = "hybrid_tweets.csv"
        
        try:
            # ----- Run Tweet Harvest via subprocess -------------------------
            logger.info("Twitter scraper: Starting Tweet Harvest (npx) …")
            
            # Use shell=True so it picks up the user's Node.js installation (Homebrew etc)
            # Ensure the query is wrapped in single quotes so the shell doesn't break
            safe_query = f"'{search_query}'"
            
            cmd_str = f'npx --yes tweet-harvest@2.6.1 -o "{filename}" -s {safe_query} -l {self.max_tweets} --token "{self.auth_token}"'
            
            # Pass the current environment so it includes the PATH
            env = os.environ.copy()
            # Add common brew paths just in case
            env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{env.get('PATH', '')}"
            
            result = subprocess.run(cmd_str, shell=True, capture_output=True, text=True, check=False, env=env)
            
            # We don't check result.returncode here because Tweet Harvest sometimes returns non-zero even on success.
            # Instead, we just check if the CSV file was created.
            if result.returncode != 0 and not os.path.exists(os.path.join("tweets-data", filename)):
                logger.error("Tweet Harvest failed. Error: %s", result.stderr)
                return _EMPTY_DF.copy()

            # ----- Locate the output CSV ------------------------------------
            # Tweet Harvest creates a directory `tweets-data/` in the CWD
            csv_path = os.path.join("tweets-data", filename)
            
            if not os.path.exists(csv_path):
                logger.warning("Twitter scraper: Output CSV not found at %s. Scraper might have returned 0 results.", csv_path)
                return _EMPTY_DF.copy()

            # ----- Parse the CSV --------------------------------------------
            # Tweet Harvest uses comma ',' as delimiter
            try:
                raw_df = pd.read_csv(csv_path, sep=",", engine="python", on_bad_lines="skip")
            except Exception as e:
                logger.error("Twitter scraper: Failed to read CSV: %s", e)
                return _EMPTY_DF.copy()
            
            if raw_df.empty:
                logger.info("Twitter scraper: 0 tweets found.")
                return _EMPTY_DF.copy()

            rows: List[dict] = []
            for _, row in raw_df.iterrows():
                try:
                    text = str(row.get("full_text", ""))
                    if not text or text == "nan":
                        continue

                    date_str = str(row.get("created_at", ""))
                    link = str(row.get("tweet_url", ""))
                    
                    rows.append({
                        "title_or_text": text,
                        "date": date_str,
                        "source": "X/Twitter",
                        "link": link,
                    })
                except Exception as exc:
                    logger.debug("Skipping malformed tweet row: %s", exc)

            if not rows:
                return _EMPTY_DF.copy()

            df = pd.DataFrame(rows)

            # Deduplicate by text content
            before = len(df)
            df.drop_duplicates(subset=["title_or_text"], keep="first", inplace=True)
            after = len(df)
            if before != after:
                logger.info("Twitter scraper: Removed %d duplicate tweets.", before - after)

            df.reset_index(drop=True, inplace=True)
            logger.info("Twitter scraper: Returning %d unique tweets.", len(df))
            
            # Cleanup CSV to save disk space
            try:
                os.remove(csv_path)
            except OSError:
                pass
                
            return df

        except FileNotFoundError:
            logger.error("Twitter scraper: 'npx' command not found. Is Node.js installed?")
            return _EMPTY_DF.copy()
        except Exception as exc:  # noqa: BLE001
            # Catch ALL exceptions so dashboard NEVER crashes
            logger.error(
                "Twitter scraper: Failed to fetch tweets: %s", exc, exc_info=True
            )
            return _EMPTY_DF.copy()


# ===========================================================================
# 3. HYBRID FETCHER — combines News + Twitter
# ===========================================================================

def fetch_hybrid_data(
    period: str = "7d",
    max_news: int = 50,
    max_tweets: int = 50,
) -> pd.DataFrame:
    """Run BOTH scrapers and return a single, unified DataFrame.

    This is the main entry point for the dashboard.  It always returns
    at least the Google News data.  Twitter data is appended if the
    Apify token is configured and the API call succeeds.

    Parameters
    ----------
    period : str
        Time window for Google News (e.g., ``"7d"``, ``"30d"``).
    max_news : int
        Max articles per keyword from Google News.
    max_tweets : int
        Max tweets to fetch from Twitter.

    Returns
    -------
    pd.DataFrame
        Columns: ``title_or_text``, ``date``, ``source``, ``link``.
    """
    frames: List[pd.DataFrame] = []

    # --- Source 1: Google News ------------------------------------------------
    logger.info("=" * 60)
    logger.info("PHASE 1/2: Fetching Google News …")
    logger.info("=" * 60)
    news_scraper = NewsScraper(period=period, max_results=max_news)
    news_df = news_scraper.fetch()
    if not news_df.empty:
        frames.append(news_df)

    # --- Source 2: Twitter / X ------------------------------------------------
    logger.info("=" * 60)
    logger.info("PHASE 2/2: Fetching Twitter / X …")
    logger.info("=" * 60)
    twitter_scraper = TwitterScraper(max_tweets=max_tweets)
    twitter_df = twitter_scraper.fetch()
    if not twitter_df.empty:
        frames.append(twitter_df)

    # --- Combine & return -----------------------------------------------------
    if not frames:
        logger.warning("Hybrid fetcher: No data from any source.")
        return _EMPTY_DF.copy()

    combined = pd.concat(frames, ignore_index=True)

    # Final deduplication across sources (unlikely, but possible)
    combined.drop_duplicates(subset=["title_or_text"], keep="first", inplace=True)
    combined.reset_index(drop=True, inplace=True)

    # Log summary
    source_counts = combined["source"].value_counts().to_dict()
    logger.info(
        "Hybrid fetcher: %d total items — %s",
        len(combined),
        ", ".join(f"{k}: {v}" for k, v in source_counts.items()),
    )

    return combined


# ---------------------------------------------------------------------------
# Quick manual test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = fetch_hybrid_data(period="7d")
    print(df.to_string())
