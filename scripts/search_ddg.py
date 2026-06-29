from __future__ import annotations

import sys
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup


def normalize_link(href: str) -> str:
    if href.startswith("//duckduckgo.com/l/?"):
        parsed = urlparse("https:" + href)
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        return target or href
    return href


def main() -> None:
    queries = sys.argv[1:]
    if not queries:
        raise SystemExit("usage: python scripts/search_ddg.py <query> [<query> ...]")

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    for query in queries:
        print(f"QUERY: {query}")
        response = session.get("https://duckduckgo.com/html/", params={"q": query}, timeout=30)
        soup = BeautifulSoup(response.text, "html.parser")
        for anchor in soup.select("a.result__a")[:10]:
            print(anchor.get_text(" ", strip=True))
            print(normalize_link(anchor.get("href", "")))
            snippet = anchor.find_parent(class_="result")
            snippet_text = ""
            if snippet:
                body = snippet.select_one(".result__snippet")
                if body:
                    snippet_text = body.get_text(" ", strip=True)
            if snippet_text:
                print(snippet_text)
            print("---")
        print("=====")


if __name__ == "__main__":
    main()
