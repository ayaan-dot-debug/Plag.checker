from typing import List, Dict
import re
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def fetch_online_sources_text(query_text: str, max_sources: int = 3, timeout_secs: int = 8) -> List[Dict]:
    # Use DuckDuckGo HTML results (no API key) for demo
    q = "+".join(query_text.split()[:10])
    url = f"https://duckduckgo.com/html/?q={q}"
    docs: List[Dict] = []
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout_secs)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        links = []
        for a in soup.select("a.result__a"):
            href = a.get("href")
            if href and href.startswith("http"):
                links.append((a.get_text(strip=True), href))
            if len(links) >= max_sources:
                break
        for title, link in links:
            try:
                page = requests.get(link, headers=HEADERS, timeout=timeout_secs)
                page.raise_for_status()
                psoup = BeautifulSoup(page.text, "html.parser")
                # Get visible text from paragraphs
                paras = [p.get_text(" ", strip=True) for p in psoup.find_all("p")]
                content = _clean_text(" ".join(paras)[:8000])  # limit size
                if content:
                    docs.append({"title": title, "url": link, "content": content})
            except Exception:
                continue
    except Exception:
        pass
    return docs



