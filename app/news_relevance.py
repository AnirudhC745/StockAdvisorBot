"""Article-to-company relevance filter: is this article actually ABOUT this stock?

Finnhub's /company-news is generous — it returns anything that so much as
name-drops the ticker, so NVDA ends up with pharma articles and PLTR with
Rackspace coverage. This module sits between fetch and analysis and decides,
deterministically and explainably, MATCH or IGNORE for every (article, ticker)
pair. No LLM, no network, stdlib only.

It is a weighted scoring pipeline (0-100), one rule per function:

  extract_companies()        dictionary NER + capitalization heuristics
  score_headline()           name presence, position, grammatical subject
  detect_list_article()      "Top 10 AI Stocks..." style roundups
  detect_comparison()        "X vs Y" / "better than" framing
  detect_subject()           who the headline is about (heuristic parse)
  count_company_mentions()   target vs. other companies, per text section
  detect_event()             earnings / M&A / launches / lawsuits / ...
  detect_generic_commentary()"Here's why..." opinion filler
  score_source()             Reuters/AP/press releases up, blogs down
  score_url()                URL-slug cross-check against the ticker
  compute_relevance_score()  combine everything into a scored verdict
  dedupe_articles()          cluster near-identical headlines, keep one
  filter_articles()          the pipeline entry point used by the scanner

Every weight lives in RelevanceConfig so thresholds and penalties can be tuned
without touching rule logic. Every scored article carries a trace — one line
per rule that fired — which is logged so any accept/reject can be audited:

    NVDA MATCH (95): Nvidia launches Blackwell...
      +30 company name in headline
      +25 company is the headline subject
      ...

Sections are weighted headline > summary > body (Rule 7): a body mention can
never rescue an article whose headline ignores the company, because the score
is hard-capped below MATCH when the headline lacks any target mention.
"""

import difflib
import logging
import re
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field

from app.news_engine import _source_tier

log = logging.getLogger(__name__)


# =============================================================================
# Company alias database (bonus 3)
# =============================================================================
# ticker -> names/aliases the company appears under in headlines. Lowercase;
# matched case-insensitively on word boundaries. Bare tickers are matched
# separately (case-sensitively) so "Meta" the company never collides with
# "meta" the adjective, and "AI" the ticker never matches "AI" the topic.
COMPANY_ALIASES: dict[str, list[str]] = {
    "AAPL": ["apple"],
    "MSFT": ["microsoft"],
    "GOOGL": ["alphabet", "google"],
    "GOOG": ["alphabet", "google"],
    "AMZN": ["amazon", "aws", "amazon web services"],
    "META": ["meta platforms", "meta", "facebook", "instagram", "whatsapp"],
    "NVDA": ["nvidia"],
    "TSLA": ["tesla"],
    "NFLX": ["netflix"],
    "AMD": ["advanced micro devices", "amd"],
    "INTC": ["intel"],
    "AVGO": ["broadcom"],
    "TSM": ["taiwan semiconductor", "tsmc"],
    "QCOM": ["qualcomm"],
    "MU": ["micron"],
    "ARM": ["arm holdings"],
    "ASML": ["asml"],
    "LRCX": ["lam research"],
    "AMAT": ["applied materials"],
    "KLAC": ["kla corporation", "kla-tencor"],
    "TXN": ["texas instruments"],
    "ADI": ["analog devices"],
    "MRVL": ["marvell"],
    "SMCI": ["super micro", "supermicro"],
    "ORCL": ["oracle"],
    "CRM": ["salesforce"],
    "IBM": ["ibm", "international business machines"],
    "CSCO": ["cisco"],
    "JNPR": ["juniper networks", "juniper"],
    "ANET": ["arista networks", "arista"],
    "CIEN": ["ciena"],
    "RXT": ["rackspace technology", "rackspace"],
    "HPE": ["hewlett packard enterprise"],
    "DELL": ["dell technologies", "dell"],
    "PLTR": ["palantir technologies", "palantir"],
    "SNOW": ["snowflake"],
    "DDOG": ["datadog"],
    "MDB": ["mongodb"],
    "NET": ["cloudflare"],
    "CRWD": ["crowdstrike"],
    "ZS": ["zscaler"],
    "PANW": ["palo alto networks"],
    "FTNT": ["fortinet"],
    "OKTA": ["okta"],
    "SHOP": ["shopify"],
    "SPOT": ["spotify"],
    "UBER": ["uber"],
    "LYFT": ["lyft"],
    "ABNB": ["airbnb"],
    "COIN": ["coinbase"],
    "PYPL": ["paypal"],
    # NB: no bare "square" alias — it matches idioms ("back to square one").
    "SQ": ["block inc"],
    "V": ["visa"],
    "MA": ["mastercard"],
    "JPM": ["jpmorgan", "jp morgan", "jpmorgan chase"],
    "BAC": ["bank of america"],
    "GS": ["goldman sachs"],
    "MS": ["morgan stanley"],
    "WFC": ["wells fargo"],
    "BRK.B": ["berkshire hathaway", "berkshire"],
    "BRK.A": ["berkshire hathaway", "berkshire"],
    "PFE": ["pfizer"],
    "MRNA": ["moderna"],
    "JNJ": ["johnson & johnson", "johnson and johnson"],
    "LLY": ["eli lilly", "lilly"],
    "UNH": ["unitedhealth"],
    "ABBV": ["abbvie"],
    "BMY": ["bristol myers squibb", "bristol-myers"],
    "MRK": ["merck"],
    "NVO": ["novo nordisk"],
    "XOM": ["exxon mobil", "exxonmobil", "exxon"],
    "CVX": ["chevron"],
    "BA": ["boeing"],
    "LMT": ["lockheed martin", "lockheed"],
    "RTX": ["rtx corp", "raytheon"],
    "NOC": ["northrop grumman", "northrop"],
    "GD": ["general dynamics"],
    "CAT": ["caterpillar"],
    "DE": ["john deere", "deere"],
    "F": ["ford"],
    "GM": ["general motors"],
    "RIVN": ["rivian"],
    "LCID": ["lucid motors", "lucid group"],
    "NIO": ["nio"],
    "DIS": ["disney", "walt disney"],
    "CMCSA": ["comcast"],
    "T": ["at&t"],
    "VZ": ["verizon"],
    "TMUS": ["t-mobile"],
    "WMT": ["walmart"],
    "COST": ["costco"],
    "TGT": ["target corp"],
    "HD": ["home depot"],
    "NKE": ["nike"],
    "SBUX": ["starbucks"],
    "MCD": ["mcdonald's", "mcdonalds"],
    "KO": ["coca-cola", "coca cola"],
    "PEP": ["pepsico", "pepsi"],
    "RBLX": ["roblox"],
    "U": ["unity software"],
    "AI": ["c3.ai", "c3 ai"],
    "SOUN": ["soundhound"],
    "MSTR": ["microstrategy", "strategy inc"],
    "SOFI": ["sofi"],
    "HOOD": ["robinhood"],
}

# Bare tickers that are also everyday words. These only count as a mention
# with an explicit stock cue ($AI, "NASDAQA: AI", "AI stock") — a plain
# uppercase hit is far more likely to be the word than the company.
_AMBIGUOUS_TICKERS = {
    "AI", "ON", "ALL", "IT", "NOW", "U", "F", "T", "A", "SO", "BY", "FOR",
    "ARE", "CAT", "KEY", "OR", "AN", "GO", "LOVE", "PLAY", "REAL", "OPEN",
    "FAST", "NICE", "MA", "GS", "MS", "DE", "GD", "BA", "V", "HD", "KO",
}

# Capitalized phrases the heuristic extractor must never treat as companies.
_NON_COMPANY_ENTITIES = {
    "wall street", "main street", "white house", "federal reserve", "the fed",
    "fed", "congress", "senate", "treasury", "sec", "fda", "doj", "ftc",
    "nasdaq", "nyse", "dow jones", "dow", "s&p", "s&p 500", "russell",
    "united states", "u.s.", "us", "america", "china", "europe", "japan",
    "artificial intelligence", "ai", "wall st", "big tech", "silicon valley",
    "magnificent seven", "warren buffett", "jim cramer", "cathie wood",
    "elon musk", "jensen huang", "motley fool", "seeking alpha", "zacks",
    "morningstar", "bloomberg", "reuters", "cnbc", "barron's",
}

# Trailing name tokens generic enough to strip when deriving a short alias
# ("Palantir Technologies" -> "palantir"), provided what's left is distinctive.
_GENERIC_NAME_TAILS = {
    "technologies", "technology", "systems", "networks", "platforms", "labs",
    "solutions", "pharmaceuticals", "therapeutics", "biosciences", "sciences",
    "semiconductor", "semiconductors", "communications", "digital", "media",
    "financial", "capital", "energy", "motors", "airlines", "brands",
    "enterprises", "industries", "interactive", "dynamics", "software",
}
_CORP_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd",
    "limited", "plc", "llc", "lp", "sa", "nv", "ag", "se", "spa", "ab",
    "holding", "holdings", "group", "the",
}
# First words too generic to stand alone as a stripped alias ("General
# Motors" must not produce the alias "general").
_UNSAFE_ALIAS_HEADS = {
    "general", "american", "united", "national", "first", "global", "digital",
    "advanced", "international", "standard", "pacific", "northern", "southern",
    "new", "old", "big", "smart", "next", "one", "true", "core", "target",
    "block",
}


def normalize_name(name: str) -> str:
    """Lowercase a company name and drop punctuation + corporate suffixes."""
    cleaned = re.sub(r"[^\w\s&'\-.]", " ", name.lower())
    words = [w for w in cleaned.split() if w.strip(".") not in _CORP_SUFFIXES]
    return " ".join(words).strip()


def aliases_for(ticker: str, company_name: str = "") -> list[str]:
    """All name variants a company may appear under, longest first.

    Combines the curated COMPANY_ALIASES entry with variants derived from the
    (e.g. Finnhub-provided) official name: the suffix-stripped name, and a
    short form with a generic tail word removed when that leaves something
    distinctive ("arista networks" -> "arista", but never "general" from
    "general motors").
    """
    ticker = ticker.upper().strip()
    out: list[str] = []

    def _add(alias: str):
        alias = alias.strip()
        if len(alias) >= 3 and alias not in out:
            out.append(alias)

    for alias in COMPANY_ALIASES.get(ticker, []):
        _add(alias)

    base = normalize_name(company_name) if company_name else ""
    if base:
        _add(base)
        words = base.split()
        if len(words) >= 2 and words[-1] in _GENERIC_NAME_TAILS:
            head = " ".join(words[:-1])
            if words[0] not in _UNSAFE_ALIAS_HEADS:
                _add(head)

    out.sort(key=len, reverse=True)
    return out


# =============================================================================
# Configurable scoring (weights + thresholds in one tunable place)
# =============================================================================
@dataclass
class RelevanceConfig:
    # --- positive evidence ---
    w_name_in_headline: int = 30        # company name appears in headline
    w_headline_subject: int = 25        # company is the grammatical subject
    w_early_in_headline: int = 15       # first mention in the first half
    w_ticker_only_headline: int = 5     # only the bare ticker, not the name
    w_summary_mention: int = 15         # summary discusses the company
    w_event_headline: int = 15          # concrete corporate event in headline
    w_event_summary: int = 8            # event language only in the summary
    w_body_heavy_mentions: int = 10     # >5 mentions in full body text
    w_url_slug_match: int = 5           # article URL slug names the company
    # --- source credibility (Rule 9), keyed by news_engine source tier ---
    source_bonus: dict = field(default_factory=lambda: {1: 15, 2: 8, 3: 0, 4: -8})
    # --- negative evidence ---
    p_list_article: int = -50           # "Top 10 AI Stocks"-style roundup
    p_casual_single_mention: int = -40  # mentioned once, and not in headline
    p_comparison_not_main: int = -20    # comparison piece, company peripheral
    p_other_company_dominant: int = -40 # another company owns the article
    p_generic_commentary: int = -15     # "Here's why..." opinion filler
    p_url_slug_other: int = -25         # URL slug names a different company
    p_biographical_mention: int = -30   # only appears as "former <Company> exec"
    # --- structural rules ---
    # Rule 7: a headline with zero target mentions caps the total below MATCH,
    # so summary/body mentions can never rescue an off-topic article.
    headline_missing_cap: int = 55
    body_heavy_mention_count: int = 5
    # --- verdict bands ---
    match_threshold: int = 80           # >= this: MATCH
    review_threshold: int = 60          # >= this: REVIEW (kept by default)
    # Keep REVIEW-band articles? "Nvidia vs AMD" style pieces where the
    # company is a main entity land here; drop to strict MATCH-only by
    # setting news_relevance_min_score to 80 in settings.
    keep_review: bool = True
    # --- duplicate clustering ---
    dedupe_token_jaccard: float = 0.55
    dedupe_seq_ratio: float = 0.82


DEFAULT_CONFIG = RelevanceConfig()


def config_from_settings(settings: dict | None) -> RelevanceConfig:
    """Build a config honoring the user-tunable settings keys."""
    cfg = RelevanceConfig()
    if settings:
        min_score = int(settings.get("news_relevance_min_score", cfg.review_threshold))
        cfg.review_threshold = min_score
        cfg.match_threshold = max(cfg.match_threshold, min_score)
        cfg.keep_review = min_score < cfg.match_threshold
    return cfg


@dataclass
class RelevanceResult:
    ticker: str
    verdict: str            # "MATCH" | "REVIEW" | "IGNORE"
    score: int              # 0-100
    trace: list[str]        # one "+30 company name in headline" line per rule
    headline: str = ""

    @property
    def accepted(self) -> bool:
        return self.verdict != "IGNORE"

    def log_block(self) -> str:
        """The audit block: 'NVDA - ACCEPT (92)' plus one line per rule."""
        word = "ACCEPT" if self.accepted else "REJECT"
        lines = [f"{self.ticker} - {word} ({self.score}) {self.headline[:90]}"]
        lines += [f"  {t}" for t in self.trace]
        return "\n".join(lines)


# =============================================================================
# Mention finding
# =============================================================================
def _name_pattern(alias: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", re.IGNORECASE)


def find_mentions(text: str, aliases: list[str], ticker: str) -> list[int]:
    """Char offsets of every target-company mention (names or bare ticker).

    Names match case-insensitively on word boundaries. The bare ticker matches
    case-sensitively (NVDA, $NVDA, NASDAQ: NVDA); tickers that double as
    common words additionally need a stock cue next to them.
    """
    spans: list[tuple[int, int]] = []
    for alias in aliases:
        for m in _name_pattern(alias).finditer(text):
            spans.append((m.start(), m.end()))

    tk = re.escape(ticker.upper())
    if ticker.upper() in _AMBIGUOUS_TICKERS:
        pat = re.compile(
            r"(?:\$" + tk + r"\b"
            r"|(?:NYSE|NASDAQ|AMEX)\s*:\s*" + tk + r"\b"
            r"|\b" + tk + r"(?=\s+(?:stock|shares|investors|earnings)\b))"
        )
    else:
        pat = re.compile(r"(?<![\w$])\$?" + tk + r"(?!\w)")
    for m in pat.finditer(text):
        spans.append((m.start(), m.end()))

    # Collapse overlaps (ticker inside a name match, nested aliases).
    spans.sort()
    starts: list[int] = []
    last_end = -1
    for s, e in spans:
        if s >= last_end:
            starts.append(s)
            last_end = e
    return starts


def count_company_mentions(text: str, aliases: list[str], ticker: str) -> int:
    """Rule 6 helper: how many times the target company is mentioned."""
    return len(find_mentions(text, aliases, ticker))


# =============================================================================
# Rule 1: company extraction (dictionary NER + capitalization heuristics)
# =============================================================================
_ALIAS_INDEX: list[tuple[re.Pattern, str, str]] = [
    (_name_pattern(alias), alias, tk)
    for tk, aliases in COMPANY_ALIASES.items()
    for alias in aliases
]

_CAP_SEQ_RE = re.compile(
    r"\b[A-Z][\w&.\-']*(?:\s+(?:of|the|&)\s+|\s+)?(?:[A-Z][\w&.\-']*\s*){0,3}"
)
_HEURISTIC_STOPWORDS = {
    "the", "a", "an", "this", "that", "these", "those", "why", "how", "what",
    "when", "where", "who", "which", "here", "there", "is", "are", "was",
    "will", "should", "could", "can", "if", "as", "after", "before", "amid",
    "despite", "with", "without", "analyst", "analysts", "investors", "stock",
    "stocks", "shares", "market", "markets", "earnings", "report", "reports",
    "news", "update", "opinion", "exclusive", "breaking", "watch", "buy",
    "sell", "hold", "top", "best", "new", "big", "chipmaker", "ceo", "cfo",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "q1", "q2",
    "q3", "q4", "startup", "startups", "company", "companies", "firm",
    "shareholders", "billion", "million", "trillion", "prediction", "here's",
    "it", "its", "not", "and", "but", "just", "still", "even", "more",
}
_CORP_SUFFIX_RE = re.compile(
    r"\b(?:Inc|Corp|Corporation|Ltd|Limited|Plc|LLC|Co|Group|Holdings)\.?$"
)


def _is_title_case(text: str) -> bool:
    """Headlines like 'Why This Biotech Stock Beat Nvidia' capitalize every
    word, which makes capitalization useless as an entity signal."""
    words = [w for w in re.findall(r"[A-Za-z][\w'&.\-]*", text) if len(w) > 3]
    if len(words) < 3:
        return False
    caps = sum(1 for w in words if w[0].isupper())
    return caps / len(words) >= 0.7


def extract_companies(text: str) -> Counter:
    """All companies mentioned, as Counter(canonical_id -> mention count).

    Dictionary pass first (known tickers, resolves aliases like
    Facebook -> META). Then a conservative capitalized-phrase pass catches
    companies outside the dictionary ("Ciena", "Rackspace") — skipped for
    title-case text where capitalization carries no information.
    """
    found: Counter = Counter()
    claimed: list[tuple[int, int]] = []

    for pattern, _alias, tk in _ALIAS_INDEX:
        for m in pattern.finditer(text):
            found[tk] += 1
            claimed.append((m.start(), m.end()))

    if _is_title_case(text):
        return found

    for m in _CAP_SEQ_RE.finditer(text):
        s, e = m.start(), m.end()
        if any(cs < e and s < ce for cs, ce in claimed):
            continue
        phrase = m.group(0).strip(" .,;:!?'\"")
        words = phrase.split()
        # Trim leading/trailing stopwords ("After Nvidia" -> "Nvidia").
        while words and words[0].lower().strip(".,'") in _HEURISTIC_STOPWORDS:
            words = words[1:]
        while words and words[-1].lower().strip(".,'") in _HEURISTIC_STOPWORDS:
            words = words[:-1]
        if not words:
            continue
        phrase = " ".join(words)
        key = phrase.lower()
        if key in _NON_COMPANY_ENTITIES or len(key) < 3:
            continue
        # Sentence-initial single words are usually just sentence case, not
        # entities; accept them only with a corporate suffix cue.
        at_sentence_start = s == 0 or text[max(0, s - 2):s].strip() in ("", ".", "!", "?")
        if len(words) == 1 and at_sentence_start and not _CORP_SUFFIX_RE.search(phrase):
            continue
        if all(w.lower() in _HEURISTIC_STOPWORDS for w in words):
            continue
        found[normalize_name(phrase) or key] += 1

    return found


# =============================================================================
# Rule 3: list / roundup articles
# =============================================================================
_LIST_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\btop\s+\d+\b",
        r"\b\d+\s+(?:\w+[\s-]+){0,3}stocks\b",          # "7 Growth Stocks", "3 No-Brainer AI Stocks"
        r"\bstocks?\s+to\s+(?:buy|watch|own|sell|avoid|hold|consider)\b",
        r"\bbest\s+(?:\w+\s+){0,3}stocks\b",
        r"\bstocks?\s+that\s+could\b",
        r"\bcould\s+(?:double|triple|soar|10x)\b",
        r"\bmagnificent\s+(?:seven|7)\b",
        r"\betf\s+holdings?\b",
        r"\betfs?\s+to\s+buy\b",
        r"\bwatchlist\b",
        r"\bportfolio\b",
        r"\bstock\s+picks?\b",
        r"\bbuy\s+list\b",
        r"\bmillionaire[\s-]maker\b",
        r"\bset\s+you\s+up\s+for\s+life\b",
        r"\bno[\s-]brainer\b",
        r"\bfinal\s+trades?\b",
        r"\bwhale\s+alerts?\b",
        # market-wrap roundups that tick through many tickers
        r"\bdow\s+jones\s+futures\b",
        r"\bstock\s+market\s+today\b",
        r"\bmarkets?\s+now\b",
        r"\bmidday\s+movers\b",
        r"\bpremarket\s+movers\b",
    )
]


def detect_list_article(headline: str) -> bool:
    """Rule 3: roundups are almost never company-specific news."""
    return any(p.search(headline) for p in _LIST_PATTERNS)


# =============================================================================
# Rule 4: comparison articles
# =============================================================================
_COMPARISON_RE = re.compile(
    r"\bvs\.?\b|\bversus\b|\bcompared\s+(?:to|with)\b|\bbetter\s+(?:than|buy)\b"
    r"|\bwhich\s+(?:stock|is\s+the\s+better)\b|\boutperform(?:s|ed|ing)?\b"
    r"|\bbeat(?:s)?\b(?=[^.]*\b(?:stock|shares|rival|competitor)\b)",
    re.IGNORECASE,
)


def detect_comparison(headline: str) -> bool:
    return bool(_COMPARISON_RE.search(headline))


# =============================================================================
# Rule 5: headline subject detection (heuristic dependency approximation)
# =============================================================================
# Words that mark the mention as an object/afterthought rather than subject
# when they immediately precede it: "chosen BY Nvidia", "demand FOR Nvidia",
# "stock that beat Nvidia".
_SUBJECT_BLOCKERS = {
    "by", "for", "than", "from", "over", "after", "before", "at", "with",
    "against", "to", "on", "of", "behind", "like", "including", "versus",
    "vs", "vs.", "beat", "beats", "topped", "tops", "outperforms",
    "outperformed", "outpaces", "rivals", "rival", "toward", "towards",
    "into", "about", "amid", "despite", "unlike", "via", "per",
    # leading verbs whose object the company is ("Missed Nvidia's run?"),
    # and biographical prefixes ("Former Apple exec joins startup").
    "missed", "forget", "meet", "watch", "buy", "sell", "skip", "avoid",
    "former", "ex", "onetime", "one-time",
}

# "Former Apple executive..." / "ex-Nvidia engineer..." — the company is a
# biographical credential, not the story. Checked against the word directly
# before each headline mention.
_BIOGRAPHICAL_PREFIXES = {"former", "ex", "onetime", "one-time", "then"}


def all_mentions_biographical(text: str, aliases: list[str], ticker: str) -> bool:
    """True when every mention is a credential like 'former Apple exec' or
    'ex-Nvidia engineer' — the person is the story, not the company."""
    starts = find_mentions(text, aliases, ticker)
    if not starts:
        return False
    for s in starts:
        before = text[:s].rstrip()
        m = re.search(r"[\w-]+$", before)
        word = m.group(0).rstrip("-").lower() if m else ""
        if word not in _BIOGRAPHICAL_PREFIXES:
            return False
    return True


def detect_subject(headline: str, aliases: list[str], ticker: str) -> bool:
    """Is the target company the grammatical subject of the headline?

    Deterministic approximation of a dependency parse: the company is the
    subject when its first mention opens the headline (allowing a short
    descriptor like "Chipmaker Nvidia..."), is not introduced by a
    preposition/comparative, and no other company precedes it.
    """
    mentions = find_mentions(headline, aliases, ticker)
    if not mentions:
        return False
    first = mentions[0]
    prefix = headline[:first].strip(" \"'‘’“”-–—:,")
    if not prefix:
        return True
    prefix_words = re.findall(r"[\w$&.\-']+", prefix)
    if len(prefix_words) > 3:
        return False
    if prefix_words and prefix_words[-1].lower() in _SUBJECT_BLOCKERS:
        return False
    # Another company named before the target ("AMD and Nvidia...") makes the
    # target a co-subject at best — only count clear leads.
    for company in extract_companies(prefix):
        if company != ticker.upper():
            return False
    # "Nvidia, Citigroup, Live Nation and ...": opening a comma enumeration
    # that names other companies is a roundup slot, not subjecthood. Only a
    # comma close after the mention counts ("Nvidia, the chipmaker, said..."
    # is safe because no other company follows it).
    rest = headline[first:]
    comma_pos = rest.find(",")
    if 0 <= comma_pos <= 24:
        for company in extract_companies(rest[comma_pos + 1:]):
            if company != ticker.upper():
                return False
    return True


# =============================================================================
# Rule 8: event detection
# =============================================================================
_EVENT_TYPES: list[tuple[str, re.Pattern]] = [
    (name, re.compile("|".join(pats), re.IGNORECASE))
    for name, pats in (
        ("earnings", [r"\bearnings\b", r"\bquarterly results\b", r"\brevenue\b",
                      r"\bprofit\b", r"\bguidance\b", r"\bforecasts?\b",
                      r"\boutlook\b", r"\beps\b", r"\bq[1-4]\s+results\b"]),
        ("product launch", [r"\blaunch(?:es|ed)?\b", r"\bunveil(?:s|ed)?\b",
                            r"\bintroduc(?:es|ed)\b", r"\breleas(?:es|ed)\b",
                            r"\bdebuts?\b", r"\brolls?\s+out\b", r"\bnew\s+chip\b",
                            r"\bnew\s+product\b"]),
        ("partnership", [r"\bpartnership\b", r"\bpartners?\s+with\b",
                         r"\bteams?\s+up\b", r"\bcollaborat", r"\balliance\b",
                         r"\bjoint\s+venture\b"]),
        ("contract", [r"\bcontract\b", r"\bawarded\b", r"\bwins?\s+deal\b",
                      r"\bsecures?\b", r"\bgovernment\s+deal\b", r"\border\s+from\b"]),
        ("merger/M&A", [r"\bacquir(?:es?|ed|ing|sition)\b", r"\bmerger\b",
                        r"\bto\s+buy\b", r"\btakeover\b", r"\bbuyout\b",
                        r"\bstake\s+in\b", r"\bagrees?\s+to\s+buy\b"]),
        ("lawsuit/regulatory", [r"\blawsuit\b", r"\bsue[sd]?\b", r"\bsettlement\b",
                                r"\bantitrust\b", r"\bprobe\b", r"\binvestigation\b",
                                r"\bfined?\b", r"\bsec\s+(?:charges|filing)\b",
                                r"\bregulators?\b", r"\bfda\b", r"\brecall\b",
                                r"\bsubpoena\b", r"\bcourt\b"]),
        ("executive change", [r"\bceo\b", r"\bcfo\b", r"\bchief\s+executive\b",
                              r"\bresign(?:s|ed|ation)\b", r"\bsteps?\s+down\b",
                              r"\bappoints?\b", r"\bnames?\s+new\b", r"\bousted\b"]),
        ("capital return", [r"\bbuyback\b", r"\brepurchase\b", r"\bdividends?\b",
                            r"\bstock\s+split\b", r"\bspecial\s+dividend\b"]),
        ("filing", [r"\b10-[kq]\b", r"\b8-k\b", r"\bs-1\b", r"\bipo\b",
                    r"\bprospectus\b", r"\boffering\b", r"\bsec\s+filing\b"]),
        ("analyst action", [r"\bupgrad(?:es?|ed)\b", r"\bdowngrad(?:es?|ed)\b",
                            r"\bprice\s+target\b", r"\binitiat(?:es?|ed)\s+coverage\b",
                            r"\b(?:buy|sell|hold|outperform|overweight)\s+rating\b",
                            r"\breiterat(?:es?|ed)\b"]),
    )
]


def detect_event(text: str) -> str | None:
    """Rule 8: name the concrete corporate event, or None for commentary."""
    for name, pattern in _EVENT_TYPES:
        if pattern.search(text):
            return name
    return None


_GENERIC_COMMENTARY_RE = re.compile(
    r"\bhere'?s\s+why\b|\bwhy\s+you\s+should\b|\bshould\s+you\s+buy\b"
    r"|\bis\s+it\s+(?:too\s+late|a\s+buy)\b|\bprediction\b|\bhistory\s+says\b"
    r"|\bif\s+you(?:'d)?\s+invested\b|\bwhat\s+(?:you\s+need\s+)?to\s+know\b"
    r"|\breasons?\s+to\s+(?:buy|sell|love)\b|\bbull\s+case\b|\bbear\s+case\b"
    r"|\bwhere\s+will\b|\bin\s+(?:5|10)\s+years\b|\bonce[\s-]in[\s-]a\b"
    r"|\bthing(?:s)?\s+to\s+watch\b|\bsmartest\b|\bgenius\b",
    re.IGNORECASE,
)


def detect_generic_commentary(headline: str) -> bool:
    return bool(_GENERIC_COMMENTARY_RE.search(headline))


# =============================================================================
# Per-section scorers (Rule 2, 7, 9 + URL cross-check)
# =============================================================================
def score_headline(headline: str, aliases: list[str], ticker: str,
                   cfg: RelevanceConfig) -> tuple[int, list[str], bool]:
    """Name presence, position, and subject-hood in the headline.

    Returns (points, trace, mentioned_at_all) — the flag drives the Rule 7
    cap when the headline never names the company.
    """
    pts, trace = 0, []
    name_hits = [m for alias in aliases for m in _name_pattern(alias).finditer(headline)]
    mentions = find_mentions(headline, aliases, ticker)
    if not mentions:
        return 0, trace, False

    if name_hits:
        pts += cfg.w_name_in_headline
        trace.append(f"+{cfg.w_name_in_headline} company name in headline")
    else:
        pts += cfg.w_ticker_only_headline
        trace.append(f"+{cfg.w_ticker_only_headline} ticker (only) in headline")

    if detect_subject(headline, aliases, ticker):
        pts += cfg.w_headline_subject
        trace.append(f"+{cfg.w_headline_subject} company is the headline subject")

    if mentions[0] < len(headline) / 2:
        pts += cfg.w_early_in_headline
        trace.append(f"+{cfg.w_early_in_headline} appears in first half of headline")

    return pts, trace, True


def score_summary(summary: str, aliases: list[str], ticker: str,
                  cfg: RelevanceConfig) -> tuple[int, list[str]]:
    if summary and count_company_mentions(summary, aliases, ticker) > 0:
        return cfg.w_summary_mention, [f"+{cfg.w_summary_mention} summary discusses company"]
    return 0, []


def score_body(body: str, aliases: list[str], ticker: str,
               cfg: RelevanceConfig) -> tuple[int, list[str]]:
    """Full-text mention density (Rule 6) — only when a body is available."""
    if not body:
        return 0, []
    n = count_company_mentions(body, aliases, ticker)
    if n > cfg.body_heavy_mention_count:
        return cfg.w_body_heavy_mentions, [
            f"+{cfg.w_body_heavy_mentions} mentioned {n}x in article body"
        ]
    return 0, []


def score_source(source: str, cfg: RelevanceConfig) -> tuple[int, list[str]]:
    """Rule 9: reuse the engine's source tiers, mapped to relevance points."""
    tier, _weight = _source_tier(source or "")
    pts = cfg.source_bonus.get(tier, 0)
    if pts:
        return pts, [f"{pts:+d} source tier {tier} ({source or 'unknown'})"]
    return 0, []


_SLUG_TOKEN_RE = re.compile(r"[a-z]{3,}")


def score_url(url: str, aliases: list[str], ticker: str,
              cfg: RelevanceConfig) -> tuple[int, list[str]]:
    """Bonus 2: cross-check the URL slug against the target company."""
    if not url:
        return 0, []
    try:
        path = urllib.parse.urlparse(url).path.lower()
    except ValueError:
        return 0, []
    tokens = set(_SLUG_TOKEN_RE.findall(path))
    if not tokens:
        return 0, []

    target_words = {w for alias in aliases for w in alias.split() if len(w) >= 4}
    if ticker.upper() not in _AMBIGUOUS_TICKERS and len(ticker) >= 3:
        target_words.add(ticker.lower())
    if target_words & tokens:
        return cfg.w_url_slug_match, [f"+{cfg.w_url_slug_match} URL slug names company"]

    other_words = {
        w
        for tk, tk_aliases in COMPANY_ALIASES.items()
        if tk != ticker.upper()
        for alias in tk_aliases
        for w in alias.split()
        if len(w) >= 5
    } - target_words
    hit = other_words & tokens
    if hit:
        return cfg.p_url_slug_other, [
            f"{cfg.p_url_slug_other} URL slug is about another company ({sorted(hit)[0]})"
        ]
    return 0, []


# =============================================================================
# The combined score
# =============================================================================
def compute_relevance_score(
    ticker: str,
    company_name: str,
    headline: str,
    summary: str = "",
    source: str = "",
    url: str = "",
    body: str = "",
    config: RelevanceConfig | None = None,
) -> RelevanceResult:
    """Run every rule and combine into a 0-100 score with a full audit trace."""
    cfg = config or DEFAULT_CONFIG
    ticker = ticker.upper().strip()
    aliases = aliases_for(ticker, company_name)
    score, trace = 0, []

    h_pts, h_trace, in_headline = score_headline(headline, aliases, ticker, cfg)
    score += h_pts
    trace += h_trace

    s_pts, s_trace = score_summary(summary, aliases, ticker, cfg)
    score += s_pts
    trace += s_trace

    b_pts, b_trace = score_body(body, aliases, ticker, cfg)
    score += b_pts
    trace += b_trace

    # Rule 8: concrete event beats generic commentary.
    event = detect_event(headline)
    if event:
        score += cfg.w_event_headline
        trace.append(f"+{cfg.w_event_headline} {event} event in headline")
    else:
        event = detect_event(summary) if summary else None
        if event:
            score += cfg.w_event_summary
            trace.append(f"+{cfg.w_event_summary} {event} event in summary")

    if detect_generic_commentary(headline):
        score += cfg.p_generic_commentary
        trace.append(f"{cfg.p_generic_commentary} generic opinion/commentary headline")

    if in_headline and all_mentions_biographical(headline, aliases, ticker):
        score += cfg.p_biographical_mention
        trace.append(
            f"{cfg.p_biographical_mention} company appears only as a "
            f"biographical credential (\"former ...\")"
        )

    src_pts, src_trace = score_source(source, cfg)
    score += src_pts
    trace += src_trace

    url_pts, url_trace = score_url(url, aliases, ticker, cfg)
    score += url_pts
    trace += url_trace

    # Rule 3: roundups.
    if detect_list_article(headline):
        score += cfg.p_list_article
        trace.append(f"{cfg.p_list_article} list/roundup article")

    # Rules 1+6: who dominates the article?
    scan_text = "\n".join(t for t in (headline, summary, body) if t)
    companies = extract_companies(scan_text)
    target_count = count_company_mentions(scan_text, aliases, ticker)
    others = {c: n for c, n in companies.items() if c != ticker}
    max_other = max(others.values()) if others else 0

    if others and (target_count == 0 or max_other >= target_count + 2):
        dominant = max(others, key=others.get)
        score += cfg.p_other_company_dominant
        trace.append(
            f"{cfg.p_other_company_dominant} another company dominates "
            f"({dominant}: {max_other}x vs {target_count}x)"
        )

    # Rule 4: comparison framing only hurts when the company is peripheral —
    # i.e. it isn't the subject and doesn't open the headline.
    if detect_comparison(headline):
        headline_mentions = find_mentions(headline, aliases, ticker)
        central = bool(headline_mentions) and (
            detect_subject(headline, aliases, ticker)
            or headline_mentions[0] < len(headline) / 2
        )
        if not central:
            score += cfg.p_comparison_not_main
            trace.append(f"{cfg.p_comparison_not_main} comparison article, company peripheral")

    # One passing name-drop outside the headline is the classic false positive.
    if target_count == 1 and not in_headline:
        score += cfg.p_casual_single_mention
        trace.append(f"{cfg.p_casual_single_mention} only one casual mention, not in headline")

    # Rule 7: the body/summary can never override an irrelevant headline.
    if not in_headline and score > cfg.headline_missing_cap:
        trace.append(
            f"capped at {cfg.headline_missing_cap}: company never named in headline"
        )
        score = cfg.headline_missing_cap

    score = max(0, min(100, score))
    if score >= cfg.match_threshold:
        verdict = "MATCH"
    elif score >= cfg.review_threshold:
        verdict = "REVIEW"
    else:
        verdict = "IGNORE"
    return RelevanceResult(ticker=ticker, verdict=verdict, score=score,
                           trace=trace, headline=headline)


def decide(result: RelevanceResult, cfg: RelevanceConfig | None = None) -> str:
    """Binary verdict: MATCH or IGNORE, no maybe. REVIEW-band articles count
    as MATCH when the config keeps them (the default)."""
    cfg = cfg or DEFAULT_CONFIG
    if result.verdict == "MATCH":
        return "MATCH"
    if result.verdict == "REVIEW" and cfg.keep_review:
        return "MATCH"
    return "IGNORE"


# =============================================================================
# Rule 10: duplicate clustering
# =============================================================================
_DEDUP_STOP = {
    "the", "a", "an", "to", "of", "in", "on", "for", "and", "as", "at", "by",
    "is", "its", "with", "after", "over", "amid", "says", "said", "new",
    "stock", "stocks", "shares", "inc", "corp",
}


def _dedup_tokens(headline: str) -> set:
    return {
        w for w in re.findall(r"[a-z0-9]+", headline.lower())
        if len(w) >= 2 and w not in _DEDUP_STOP
    }


def _similar(h1: str, h2: str, t1: set, t2: set, cfg: RelevanceConfig) -> bool:
    if not t1 or not t2:
        return False
    jaccard = len(t1 & t2) / len(t1 | t2)
    if jaccard >= cfg.dedupe_token_jaccard:
        return True
    # Cheap token screen first; SequenceMatcher only on plausible pairs.
    if jaccard >= 0.30:
        ratio = difflib.SequenceMatcher(None, h1.lower(), h2.lower()).ratio()
        return ratio >= cfg.dedupe_seq_ratio
    return False


def dedupe_articles(articles: list, cfg: RelevanceConfig | None = None) -> tuple[list, int]:
    """Collapse near-identical headlines (syndicated copies of one story).

    Clusters transitively via union-find; keeps the copy from the most
    credible source (newest wins ties) so the engine scores the best version.
    Returns (kept_articles_in_original_order, number_removed).
    """
    cfg = cfg or DEFAULT_CONFIG
    n = len(articles)
    if n < 2:
        return list(articles), 0

    tokens = [_dedup_tokens(a.headline) for a in articles]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if find(i) != find(j) and _similar(
                articles[i].headline, articles[j].headline, tokens[i], tokens[j], cfg
            ):
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    keep: set[int] = set()
    for members in groups.values():
        best = min(
            members,
            key=lambda i: (
                _source_tier(articles[i].source or "")[0],   # best tier first
                -articles[i].published.timestamp(),           # then newest
                i,                                            # deterministic tie-break
            ),
        )
        keep.add(best)

    kept = [a for i, a in enumerate(articles) if i in keep]
    return kept, n - len(kept)


# =============================================================================
# Pipeline entry point
# =============================================================================
def filter_articles(
    articles: list,
    ticker: str,
    company_name: str = "",
    settings: dict | None = None,
    config: RelevanceConfig | None = None,
) -> list:
    """Relevance-gate then dedupe a symbol's fetched articles.

    Returns the articles that are genuinely about `ticker`, one per story.
    Logs each accept (INFO) and reject (DEBUG) with its full rule trace, plus
    a per-symbol summary, so every decision is auditable (bonus 4).
    """
    cfg = config or config_from_settings(settings)
    kept = []
    rejected = 0
    for article in articles:
        result = compute_relevance_score(
            ticker=ticker,
            company_name=company_name,
            headline=article.headline,
            summary=article.summary,
            source=article.source,
            url=article.url,
            config=cfg,
        )
        if decide(result, cfg) == "MATCH":
            kept.append(article)
            log.info("%s", result.log_block())
        else:
            rejected += 1
            log.debug("%s", result.log_block())

    kept, duplicates = dedupe_articles(kept, cfg)
    log.info(
        "%s relevance: kept %d of %d article(s) (%d irrelevant, %d duplicate)",
        ticker.upper(), len(kept), len(articles), rejected, duplicates,
    )
    return kept
