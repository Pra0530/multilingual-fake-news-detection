"""Live RAG Fact Verification via Google Fact Check Tools API & IFCN RSS feeds."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from typing import Any

import requests

GOOGLE_FACT_CHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
IFCN_RSS_FEEDS = [
    ("Alt News", "https://www.altnews.in/feed/"),
    ("BOOM Live", "https://www.boomlive.in/feed"),
    ("Vishvas News", "https://www.vishvasnews.com/feed/"),
]


def search_google_fact_check(
    query: str,
    api_key: str | None = None,
    language_code: str | None = None,
    max_results: int = 5,
) -> list[dict[str, Any]]:
    """Query Google Fact Check Tools API (ClaimReview) if an API key is available."""
    key = (api_key or os.environ.get("GOOGLE_FACT_CHECK_API_KEY", "")).strip()
    if not key or not query.strip():
        return []

    params: dict[str, Any] = {
        "query": query[:200],
        "key": key,
        "pageSize": max_results,
    }
    if language_code and language_code in ("en", "hi", "te", "gu", "mr", "ta", "ml"):
        params["languageCode"] = language_code

    try:
        resp = requests.get(GOOGLE_FACT_CHECK_URL, params=params, timeout=6)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for claim in data.get("claims", []):
        for review in claim.get("claimReview", []):
            results.append(
                {
                    "source": review.get("publisher", {}).get("name", "Fact-Checker"),
                    "claim_text": claim.get("text", ""),
                    "rating": review.get("textualRating", "Unrated"),
                    "title": review.get("title", ""),
                    "url": review.get("url", ""),
                }
            )
    return results[:max_results]


def search_ifcn_rss(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Zero-key live evidence retrieval from IFCN-certified Indian fact-check RSS feeds."""
    tokens = {w.lower() for w in re.findall(r"[^\W_]{3,}", query)}
    matches: list[dict[str, Any]] = []

    for publisher, feed_url in IFCN_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item")[:20]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc = re.sub(r"<[^>]+>", " ", (item.findtext("description") or "")).strip()
                haystack = f"{title} {desc}".lower()
                overlap = sum(1 for tok in tokens if tok in haystack)
                if overlap >= 1 or not tokens:
                    matches.append(
                        {
                            "source": publisher,
                            "title": title,
                            "url": link,
                            "overlap_score": overlap,
                        }
                    )
        except Exception:
            continue

    matches.sort(key=lambda x: x["overlap_score"], reverse=True)
    return matches[:max_results]


def retrieve_live_evidence(
    text: str,
    language: str | None = None,
    google_api_key: str | None = None,
) -> dict[str, Any]:
    """Retrieve live fact-check evidence from Google Fact Check API + IFCN RSS feeds."""
    snippet = " ".join(text.strip().split()[:18])
    google_hits = search_google_fact_check(snippet, api_key=google_api_key, language_code=language)
    ifcn_hits = search_ifcn_rss(snippet)
    return {
        "query": snippet,
        "google_fact_checks": google_hits,
        "ifcn_recent_matches": ifcn_hits,
    }
