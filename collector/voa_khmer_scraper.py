"""Collect original Khmer text articles from VOA Khmer.

The collector discovers articles from category pages or VOA's sitemaps, checks
robots.txt, skips likely wire-service material (a wire story, or a credit line
naming AP/AFP/Reuters at the end), and writes one JSON object per line.
Existing URLs are not downloaded again unless ``--overwrite`` is used.

With ``--spread`` it reads all archive sitemaps (2002-2025) and picks articles
spread over time; ``--min-year``, ``--max-per-year`` and ``--max-per-section``
limit what is saved.

Examples (run from the repository root):

    python collector/voa_khmer_scraper.py --max 50
    python collector/voa_khmer_scraper.py --source sitemap --max 500
    python collector/voa_khmer_scraper.py --spread --max 500 --min-year 2010 \\
        --max-per-year 40 --max-per-section 80 --seed 42 \\
        --out data/raw/voa_khmer/voa_khmer_v1.jsonl
    python collector/voa_khmer_scraper.py --overwrite --max 20
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup


BASE = "https://khmer.voanews.com"
SITEMAP_INDEX = f"{BASE}/sitemap.xml"
DEFAULT_OUT = Path("data/raw/voa_khmer/voa_khmer_v1.jsonl")
# Contact address sent in the User-Agent so site owners can reach us. Set the
# real address in the KHMERANNOTATE_CONTACT_EMAIL environment variable; the
# placeholder is used when it is not set.
CONTACT_EMAIL = os.getenv("KHMERANNOTATE_CONTACT_EMAIL") or "khmerannotate-research@example.com"
USER_AGENT = f"KhmerAnnotate-CADT-Capstone/1.0 (research; {CONTACT_EMAIL})"

CATEGORY_PAGES = [
    "/z/2277",  # Cambodia
    "/z/2278",  # Politics
    "/z/2279",  # Economy
    "/z/2967",  # Human rights
    "/z/2282",  # Health
    "/z/2280",  # Education
    "/z/2281",  # Environment
    "/z/2886",  # Southeast Asia
]

ARTICLE_RE = re.compile(r"^/a/(?:[\w-]+/)?\d+\.html$")
ARCHIVE_SITEMAP_RE = re.compile(r"sitemap_422_\d+\.xml(?:\.gz)?$", re.IGNORECASE)
WIRE_WORDS = (
    "associated press",
    "reuters",
    "agence france-presse",
    "afp",
    " via ap",
    "(ap)",
    "រ៉យទ័រ",  # Reuters in Khmer script
)
# Credit lines at the end of an article, e.g. "some information in this report
# is from AP, AFP and Reuters". Short agency names must not touch other Latin
# letters (so "Japan" or "CAP" do not match); Khmer letters may touch them.
WIRE_CREDIT_RE = re.compile(
    r"(?<![A-Za-z])(?-i:AP|AFP)(?![A-Za-z])"
    r"|associated\s+press|agence\s+france[\s-]*presse|reuters"
    r"|រ៉យទ័រ",
    re.IGNORECASE,
)
WIRE_TAIL_PARAGRAPHS = 2
WIRE_TAIL_CHARS = 600
# An agency cited as a source anywhere in the text: "(news) agency AP",
# "according to AP", "told AP" before the name, or "... reported" /
# "... obtained" right after it. A bare mention of the name is not enough.
_CITE_BEFORE = "ទីភ្នាក់ងារ|សារព័ត៌មាន|សារពត៌មាន|យោងតាម|បើតាម|ប្រាប់"
_CITE_AFTER = "រាយការណ៍|ទទួលបាន|ឱ្យដឹង|ឲ្យដឹង"
WIRE_SOURCE_RE = re.compile(
    f"(?:{_CITE_BEFORE})[^។\n]{{0,40}}?(?:{WIRE_CREDIT_RE.pattern})"
    f"|(?:{WIRE_CREDIT_RE.pattern})[^។\n]{{0,20}}?(?:{_CITE_AFTER})",
    re.IGNORECASE,
)

# Sections whose articles are not in Khmer.
EXCLUDED_SECTIONS = {"VOA Khmer in English"}
MIN_KHMER_SHARE = 0.5
_KHMER_CHAR_RE = re.compile(r"[ក-៿᧠-᧿]")
_IGNORED_FOR_SHARE_RE = re.compile(r"[\s\u200b-\u200d\ufeff]")


def khmer_share(text: str) -> float:
    """Share of Khmer characters, ignoring spaces and zero-width characters."""
    visible = _IGNORED_FOR_SHARE_RE.sub("", text)
    if not visible:
        return 0.0
    return len(_KHMER_CHAR_RE.findall(visible)) / len(visible)


def non_khmer_reason(section: str, text: str) -> str:
    """Why an article is not a Khmer-language article, or "" if it is."""
    if section in EXCLUDED_SECTIONS:
        return f"excluded section ({section})"
    share = khmer_share(text)
    if share < MIN_KHMER_SHARE:
        return f"not Khmer ({share:.0%} Khmer characters)"
    return ""


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def get(
    session: requests.Session,
    url: str,
    *,
    delay: float,
    attempts: int = 2,
) -> requests.Response | None:
    """Download a URL with a bounded retry count."""
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            print(f"  ! attempt {attempt}/{attempts} failed for {url}: {exc}")
            if attempt < attempts:
                time.sleep(delay)
    return None


def load_robots(session: requests.Session) -> RobotFileParser:
    """Fetch VOA's robots.txt and fail closed if it cannot be read."""
    robots_url = f"{BASE}/robots.txt"
    response = session.get(robots_url, timeout=30)
    response.raise_for_status()
    parser = RobotFileParser()
    parser.set_url(robots_url)
    parser.parse(response.text.splitlines())
    return parser


def is_article_url(url: str) -> bool:
    parsed = urlparse(urljoin(BASE, url))
    return parsed.netloc == urlparse(BASE).netloc and bool(ARTICLE_RE.match(parsed.path))


def is_likely_text_url(url: str) -> bool:
    """Slugged VOA URLs are much more often full text than numeric-only URLs."""
    return bool(re.match(r"^/a/[\w-]+/\d+\.html$", urlparse(url).path))


def links_from_category(
    session: requests.Session,
    robots: RobotFileParser,
    path: str,
    *,
    delay: float,
) -> list[str]:
    """Collect article links from one VOA category page."""
    url = urljoin(BASE, path)
    if not robots.can_fetch(USER_AGENT, url):
        print(f"  ! robots.txt disallows {url}")
        return []
    response = get(session, url, delay=delay)
    if response is None:
        return []

    soup = BeautifulSoup(response.content, "html.parser")
    found: list[str] = []
    for anchor in soup.find_all("a", href=True):
        full = urljoin(BASE, anchor["href"])
        if is_article_url(full):
            found.append(full)
    return found


def _sitemap_locations(content: bytes) -> tuple[str, list[str]]:
    """Return (root type, locations) for plain or gzip-compressed sitemap XML."""
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    root = ET.fromstring(content)
    root_type = root.tag.rsplit("}", 1)[-1]
    locations: list[str] = []
    for entry in root:
        # Use the primary <loc> directly under <url>/<sitemap>. Nested media
        # namespaces can contain additional URLs that are not article pages.
        for element in entry:
            if element.tag.rsplit("}", 1)[-1] == "loc" and element.text:
                locations.append(element.text.strip())
                break
    return root_type, locations


def links_from_sitemaps(
    session: requests.Session,
    robots: RobotFileParser,
    limit: int,
    *,
    delay: float,
    max_sitemaps: int = 100,
) -> list[str]:
    """Walk VOA sitemap indexes until enough article candidates are found."""
    queue = [SITEMAP_INDEX]
    visited: set[str] = set()
    found: list[str] = []
    target = max(limit * 10, 100)

    while queue and len(visited) < max_sitemaps and len(found) < target:
        sitemap_url = queue.pop(0)
        if sitemap_url in visited:
            continue
        visited.add(sitemap_url)
        if not robots.can_fetch(USER_AGENT, sitemap_url):
            print(f"  ! robots.txt disallows {sitemap_url}")
            continue
        response = get(session, sitemap_url, delay=delay)
        if response is None:
            continue
        try:
            root_type, locations = _sitemap_locations(response.content)
        except (ET.ParseError, OSError) as exc:
            print(f"  ! invalid sitemap {sitemap_url}: {exc}")
            continue

        if root_type == "sitemapindex":
            def sitemap_priority(item: str) -> tuple[int, str]:
                name = item.lower()
                # VOA's 422 batches contain Khmer service pages. The generic
                # news sitemap is largely radio/program pages without text.
                if "sitemap_422_" in name and "news" not in name:
                    return (0, item)
                if "sitemap_422_news" in name:
                    return (1, item)
                return (2, item)

            locations.sort(key=sitemap_priority)
            queue.extend(location for location in locations if location not in visited)
        else:
            article_locations = [
                location for location in locations if is_article_url(location)
            ]
            article_locations.sort(key=lambda item: not is_likely_text_url(item))
            found.extend(article_locations[: target - len(found)])
        time.sleep(delay)

    return found


def article_id(url: str) -> int | None:
    match = re.search(r"/(\d+)\.html$", urlparse(url).path)
    return int(match.group(1)) if match else None


def spread_order(urls: list[str], seed: int, buckets: int = 50) -> list[str]:
    """Order article URLs so that consecutive picks come from different times.

    VOA article ids grow over time, so the URLs are sorted by id and cut into
    ``buckets`` groups of equal size. Each group is shuffled (slugged URLs,
    which are more often full text, first) and the groups are then visited in
    turn: one URL from each group, then the next URL from each group, and so
    on. The same seed always gives the same order.
    """
    rng = random.Random(seed)
    with_ids = sorted(
        (aid, url) for url in dict.fromkeys(urls) if (aid := article_id(url)) is not None
    )
    if not with_ids:
        return []
    buckets = max(1, min(buckets, len(with_ids)))
    size = -(-len(with_ids) // buckets)  # ceiling division
    groups: list[list[str]] = []
    for start in range(0, len(with_ids), size):
        group = [url for _aid, url in with_ids[start:start + size]]
        rng.shuffle(group)
        group.sort(key=lambda item: not is_likely_text_url(item))  # stable sort
        groups.append(group)
    order: list[str] = []
    for position in range(size):
        for group in groups:
            if position < len(group):
                order.append(group[position])
    return order


# Words in English URL slugs that point to economy/business stories. A slug
# word must start with one of these (so "investigate" does not match).
# Checked on 418 saved Khmer articles: 26 matched, about 24 were really
# economy/business stories (many filed under Cambodia or International).
ECONOMY_SLUG_PREFIXES = (
    "econom", "business", "trade", "tariff", "investor", "investment",
    "garment", "export", "bank", "microfinanc", "inflation", "gdp", "tax",
    "tourism", "wage", "factory", "factories", "compan", "price", "market",
)


def is_economy_url(url: str) -> bool:
    match = re.match(r"^/a/([\w-]+)/\d+\.html$", urlparse(url).path)
    if not match:
        return False
    return any(word.startswith(ECONOMY_SLUG_PREFIXES) for word in match.group(1).lower().split("-"))


def favour_order(order: list[str], favoured, share: float) -> list[str]:
    """Move favoured URLs forward so they make up about ``share`` of the order.

    Both groups keep their own (spread) order; a favoured URL is placed at
    every ``1 / share``-th position until the favoured URLs run out.
    """
    if share <= 0:
        return list(order)
    picked = deque(url for url in order if favoured(url))
    others = deque(url for url in order if not favoured(url))
    step = max(1, round(1 / share))
    result: list[str] = []
    while picked or others:
        if picked and (not others or len(result) % step == 0):
            result.append(picked.popleft())
        else:
            result.append(others.popleft())
    return result


def links_from_archive_sitemaps(
    session: requests.Session,
    robots: RobotFileParser,
    *,
    delay: float,
) -> list[str]:
    """Every article URL in VOA Khmer's numbered archive sitemaps (2002-2025)."""
    response = get(session, SITEMAP_INDEX, delay=delay)
    if response is None:
        return []
    _root_type, sitemaps = _sitemap_locations(response.content)
    found: list[str] = []
    for sitemap_url in sitemaps:
        if not ARCHIVE_SITEMAP_RE.search(sitemap_url):
            continue
        if not robots.can_fetch(USER_AGENT, sitemap_url):
            print(f"  ! robots.txt disallows {sitemap_url}")
            continue
        time.sleep(delay)
        response = get(session, sitemap_url, delay=delay)
        if response is None:
            continue
        try:
            _root_type, locations = _sitemap_locations(response.content)
        except (ET.ParseError, OSError) as exc:
            print(f"  ! invalid sitemap {sitemap_url}: {exc}")
            continue
        articles = [location for location in locations if is_article_url(location)]
        print(f"  {sitemap_url}: {len(articles)} article links")
        found.extend(articles)
    return found


def record_year(record: dict) -> int | None:
    match = re.match(r"(\d{4})", record.get("publication_date") or "")
    return int(match.group(1)) if match else None


class Limits:
    """Apply --min-year, --max-per-year and --max-per-section.

    The real check uses each downloaded article's publication year and
    section. To save downloads, it also remembers the range of article ids
    seen for each year: because ids grow over time, a link whose id falls
    inside the range of a year that is too old or already full is skipped
    without downloading it.
    """

    def __init__(
        self,
        min_year: int | None = None,
        max_per_year: int | None = None,
        max_per_section: int | None = None,
    ) -> None:
        self.min_year = min_year
        self.max_per_year = max_per_year
        self.max_per_section = max_per_section
        self.per_year: Counter = Counter()
        self.per_section: Counter = Counter()
        # year -> [lowest id, highest id, articles seen]
        self.year_ids: dict[int, list[int]] = {}

    # A year's id range is only trusted after this many articles, so one
    # article with a wrong date cannot block a large range of ids.
    MIN_SEEN_FOR_RANGE = 3

    def _note_id(self, year: int, aid: int | None) -> None:
        if aid is None:
            return
        entry = self.year_ids.setdefault(year, [aid, aid, 0])
        entry[0] = min(entry[0], aid)
        entry[1] = max(entry[1], aid)
        entry[2] += 1

    def _ranges(self) -> Iterator[tuple[int, int, int]]:
        for year, (low, high, seen) in self.year_ids.items():
            if seen >= self.MIN_SEEN_FOR_RANGE:
                yield year, low, high

    def _year_closed(self, year: int) -> bool:
        if self.min_year is not None and year < self.min_year:
            return True
        return self.max_per_year is not None and self.per_year[year] >= self.max_per_year

    def skip_before_download(self, url: str) -> str:
        """Reason to skip a link without downloading it, or ""."""
        aid = article_id(url)
        if aid is None:
            return ""
        for year, low, high in self._ranges():
            if low <= aid <= high and self._year_closed(year):
                if self.min_year is not None and year < self.min_year:
                    return f"probably before {self.min_year} (id range of {year})"
                return f"probably from {year}, which is full (id range)"
        if self.min_year is not None:
            old_ids = [high for year, _low, high in self._ranges() if year < self.min_year]
            if old_ids and aid <= max(old_ids):
                return f"probably before {self.min_year} (older id)"
        return ""

    def check(self, record: dict) -> str:
        """Reason to drop a downloaded article, or "" to keep it."""
        year = record_year(record)
        aid = article_id(record.get("url", ""))
        if year is not None:
            self._note_id(year, aid)
        if self.min_year is not None:
            if year is None:
                return "no publication date"
            if year < self.min_year:
                return f"published {year}, before {self.min_year}"
        if year is not None and self.max_per_year is not None and self.per_year[year] >= self.max_per_year:
            return f"year {year} already has {self.max_per_year} articles"
        section = record.get("section") or ""
        if self.max_per_section is not None and self.per_section[section] >= self.max_per_section:
            return f"section already has {self.max_per_section} articles"
        return ""

    def add(self, record: dict) -> None:
        """Count an article that is saved (or was saved in an earlier run)."""
        year = record_year(record)
        if year is not None:
            self.per_year[year] += 1
            self._note_id(year, article_id(record.get("url", "")))
        self.per_section[record.get("section") or ""] += 1


def _meta_content(soup: BeautifulSoup, *names: str) -> str:
    wanted = {name.casefold() for name in names}
    for meta in soup.find_all("meta"):
        key = (meta.get("name") or meta.get("property") or "").casefold()
        if key in wanted and meta.get("content"):
            return meta["content"].strip()
    return ""


def wire_reason(author: str, paragraphs: list[str]) -> str:
    """Return why an article looks like wire-service content, or "" if not.

    Checks the author and the start of the text (wire story), the last
    paragraphs (credit line such as "some information from AP and Reuters")
    and the whole text (an agency cited as a source, such as "according to
    the AP report" or "Reuters reported").
    """
    text = "\n".join(paragraphs)
    head = f"{author}\n{text[:1000]}".casefold()
    if any(word in head for word in WIRE_WORDS):
        return "possible AP/Reuters/AFP wire content"
    tail = "\n".join(paragraphs[-WIRE_TAIL_PARAGRAPHS:])[-WIRE_TAIL_CHARS:]
    if WIRE_CREDIT_RE.search(tail):
        return "possible AP/Reuters/AFP wire content (credit at end)"
    if WIRE_SOURCE_RE.search(text.replace("\u200b", "")):
        return "possible AP/Reuters/AFP wire content (cited as a source)"
    return ""


def _article_section(soup: BeautifulSoup) -> str:
    """Section name from the page's JSON-LD ``articleSection`` (or meta tag)."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        stack = [data]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, dict):
                section = item.get("articleSection")
                if isinstance(section, list):
                    section = next((s for s in section if isinstance(s, str) and s.strip()), "")
                if isinstance(section, str) and section.strip():
                    return section.replace("\u200b", "").strip()
                stack.extend(v for v in item.values() if isinstance(v, (list, dict)))
    return _meta_content(soup, "article:section").replace("\u200b", "").strip()


def extract_article(html: bytes | str, url: str) -> tuple[dict | None, str]:
    """Extract one VOA article, returning (record, skip reason)."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.find("div", id="article-content")
    if body is None:
        return None, "no article body"

    content = body.find("div", class_="wsw") or body
    paragraphs = [p.get_text(" ", strip=True) for p in content.find_all("p")]
    paragraphs = [paragraph for paragraph in paragraphs if paragraph]
    text = "\n".join(paragraphs)
    if len(text) < 100:
        return None, "article text is too short"

    section = _article_section(soup)
    not_khmer = non_khmer_reason(section, text)
    if not_khmer:
        return None, not_khmer

    author = _meta_content(soup, "author")
    wire = wire_reason(author, paragraphs)
    if wire:
        return None, wire

    heading = soup.find("h1")
    title = heading.get_text(" ", strip=True) if heading else ""
    if not title:
        title = _meta_content(soup, "og:title", "twitter:title")

    publication_date = ""
    time_element = soup.find("time", datetime=True)
    if time_element:
        publication_date = time_element["datetime"].strip()
    if not publication_date:
        publication_date = _meta_content(
            soup, "article:published_time", "date", "datepublished"
        )

    match = re.search(r"/(\d+)\.html$", urlparse(url).path)
    article_id = match.group(1) if match else ""
    return (
        {
            "source": "VOA Khmer",
            "id": article_id,
            "url": url,
            "title": title,
            "text": text,
            "paragraphs": paragraphs,
            "section": section,
            "author": author,
            "publication_date": publication_date,
            "licence": "Public domain only when produced exclusively by VOA; wire content excluded",
            "access_date": datetime.now(timezone.utc).date().isoformat(),
        },
        "",
    )


def scrape_article(
    session: requests.Session,
    robots: RobotFileParser,
    url: str,
    *,
    delay: float,
) -> tuple[dict | None, str]:
    if not robots.can_fetch(USER_AGENT, url):
        return None, "disallowed by robots.txt"
    response = get(session, url, delay=delay)
    if response is None:
        return None, "download failed"
    return extract_article(response.content, url)


def read_records(path: Path) -> list[dict]:
    """All records of a JSONL file (empty list if the file does not exist)."""
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc
    return records


def existing_urls(*paths: Path) -> set[str]:
    """URLs already saved in any of the given JSONL files."""
    return {r["url"] for path in paths for r in read_records(path) if r.get("url")}


def unique_in_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max", "--max-articles", dest="max_articles", type=int, default=50,
                        help="number of new articles to save in this run (default 50)")
    parser.add_argument("--source", choices=("category", "sitemap"), default="category")
    parser.add_argument("--spread", action="store_true",
                        help="use all archive sitemaps (2002-2025) and pick articles spread over time "
                             "(overrides --source)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed for --spread, so the same order is used each run (default 42)")
    parser.add_argument("--favour-economy", action="store_true",
                        help="with --spread, try links whose URL looks like an economy/business "
                             "story more often (see --favour-share)")
    parser.add_argument("--favour-share", type=float, default=0.25,
                        help="share of tried links that are economy/business links (default 0.25)")
    parser.add_argument("--min-year", type=int, help="skip articles published before this year")
    parser.add_argument("--max-per-year", type=int, help="save at most this many articles per year")
    parser.add_argument("--max-per-section", type=int, help="save at most this many articles per section")
    parser.add_argument("--exclude", type=Path, nargs="*", default=[],
                        help="JSONL files whose URLs must not be saved again")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.max_articles < 1:
        raise SystemExit("--max must be at least 1")
    if args.delay < 0:
        raise SystemExit("--delay cannot be negative")
    if not 0 <= args.favour_share <= 1:
        raise SystemExit("--favour-share must be between 0 and 1")
    if args.favour_economy and not args.spread:
        raise SystemExit("--favour-economy needs --spread")
    for name in ("max_per_year", "max_per_section"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be at least 1")
    for path in args.exclude:
        if not path.is_file():
            raise SystemExit(f"--exclude file not found: {path}")
        if path.resolve() == args.out.resolve():
            raise SystemExit("--exclude must not be the --out file")

    # Articles already in the output file count towards the limits (resume),
    # except ones saved before the Khmer-only check that would now fail it.
    saved_before = [] if args.overwrite else read_records(args.out)
    limits = Limits(args.min_year, args.max_per_year, args.max_per_section)
    not_counted = 0
    for record in saved_before:
        if non_khmer_reason(record.get("section") or "", record.get("text") or ""):
            not_counted += 1
            continue
        limits.add(record)
    if not_counted:
        print(f"{not_counted} non-Khmer articles already in {args.out} do not count towards the limits.")

    session = make_session()
    try:
        robots = load_robots(session)
    except requests.RequestException as exc:
        raise SystemExit(f"Could not read VOA robots.txt; stopping safely: {exc}") from exc

    source = "spread" if args.spread else args.source
    print(f"Collecting VOA links (source={source})...")
    if args.spread:
        candidates = spread_order(
            links_from_archive_sitemaps(session, robots, delay=args.delay), args.seed
        )
        if args.favour_economy:
            candidates = favour_order(candidates, is_economy_url, args.favour_share)
    elif args.source == "category":
        candidates = []
        for path in CATEGORY_PAGES:
            print(f"  category {path}")
            candidates.extend(
                links_from_category(session, robots, path, delay=args.delay)
            )
            time.sleep(args.delay)
    else:
        candidates = links_from_sitemaps(
            session, robots, args.max_articles, delay=args.delay
        )

    candidates = unique_in_order(candidates)
    known = {r["url"] for r in saved_before if r.get("url")} | existing_urls(*args.exclude)
    candidates = [url for url in candidates if url not in known]
    print(f"Found {len(candidates)} new unique candidate links.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "a"
    saved = 0
    examined = 0
    skipped: Counter = Counter()
    with args.out.open(mode, encoding="utf-8", newline="\n") as stream:
        for url in candidates:
            if saved >= args.max_articles:
                break
            reason = limits.skip_before_download(url)
            if reason:
                skipped["limit (no download)"] += 1
                continue
            examined += 1
            print(f"[candidate {examined}, saved {saved}/{args.max_articles}] {url}")
            article, reason = scrape_article(session, robots, url, delay=args.delay)
            time.sleep(args.delay)
            if article is None:
                print(f"  skipped: {reason}")
                skipped[reason] += 1
                continue
            reason = limits.check(article)
            if reason:
                print(f"  skipped: {reason}")
                skipped["limit"] += 1
                continue
            stream.write(json.dumps(article, ensure_ascii=False) + "\n")
            stream.flush()
            limits.add(article)
            saved += 1

    print(f"Done. Saved {saved} new articles to {args.out} (downloaded {examined} pages).")
    if skipped:
        print("Skipped: " + ", ".join(f"{key} x{value}" for key, value in skipped.most_common()))
    if saved < args.max_articles:
        print(f"Note: only {saved} of {args.max_articles} saved; the limits or the link list ran out.")


if __name__ == "__main__":
    main()
