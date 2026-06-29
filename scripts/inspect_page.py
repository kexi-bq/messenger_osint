from __future__ import annotations

import sys

import requests


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/inspect_page.py <url>")

    url = sys.argv[1]
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    print(response.status_code)
    print(response.url)
    print(response.text[:5000])


if __name__ == "__main__":
    main()
