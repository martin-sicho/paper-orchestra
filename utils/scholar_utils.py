# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
import html
import json
import os
import re
import requests
import threading
import time
from dataclasses import dataclass, field
from typing import List, Dict, FrozenSet, Tuple, Union, Optional
from thefuzz import fuzz  # type: ignore
import datetime

from dotenv import load_dotenv  # type: ignore

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
# Never print the key itself: this line runs on import, so the secret would be
# copied into every run log, and those logs get shared and archived.
print(
    f"Using S2 API Key: ...{S2_API_KEY[-4:]}"
    if S2_API_KEY
    else "No S2 API Key set; Semantic Scholar calls will be rate-limited."
)

# Semantic Scholar allows one request per second, counted across all
# endpoints, both for an issued API key and for the anonymous pool (which is
# shared with every other anonymous client, so it is effectively slower).
# Every S2 call goes through one lock, which is what makes the cumulative
# limit hold: concurrent search tasks queue instead of collecting 429s.
# The interval sits just above one second so that clock jitter and the
# server's own accounting cannot push two requests into the same second.
# Europe PMC is slower than its documentation suggests and degrades sharply
# when several threads query it at once. Capping concurrency keeps each call
# inside the timeout instead of making them all fail together.
_EPMC_TIMEOUT = float(os.environ.get("EUROPEPMC_TIMEOUT_SEC", "60"))
_EPMC_SLOT = threading.Semaphore(
    max(1, int(os.environ.get("EUROPEPMC_MAX_PARALLEL", "2")))
)

_S2_LOCK = threading.Lock()
try:
    _S2_MIN_INTERVAL = max(
        1.1, float(os.environ.get("SEMANTIC_SCHOLAR_MIN_INTERVAL_SEC", "1.1"))
    )
except ValueError:
    _S2_MIN_INTERVAL = 1.1
_s2_last_call = [0.0]
# Consecutive failures before Semantic Scholar is given up on for this run.
_S2_FAILURE_LIMIT = 6
_s2_failures = [0]
_s2_disabled = [False]


def _s2_get(path: str, params: Dict, timeout: int = 10, max_retries: int = 3):
    """Performs a throttled GET against the Semantic Scholar graph API.

    Retries on 429/5xx with exponential backoff. Returns the parsed JSON body,
    or None if the request could not be completed.

    Without an API key S2 often refuses every request. Once enough calls have
    failed in a row the backend is disabled for the rest of the run, so the
    pipeline stops spending seconds per lookup on retries that cannot succeed.
    """
    if _s2_disabled[0]:
        return None

    headers = {"X-API-KEY": S2_API_KEY} if S2_API_KEY else {}
    url = f"https://api.semanticscholar.org/graph/v1/{path.lstrip('/')}"

    for attempt in range(max_retries):
        with _S2_LOCK:
            wait = _S2_MIN_INTERVAL - (time.time() - _s2_last_call[0])
            if wait > 0:
                time.sleep(wait)
            try:
                rsp = requests.get(url, headers=headers, params=params, timeout=timeout)
            except Exception as e:
                rsp = None
                err = e
            finally:
                _s2_last_call[0] = time.time()

        if rsp is None:
            if attempt + 1 == max_retries:
                print(f"      ⚠️ S2 request failed: {err}")
                return None
        elif rsp.status_code == 200:
            _s2_failures[0] = 0
            try:
                return rsp.json()
            except Exception:
                return None
        elif rsp.status_code in (429, 500, 502, 503, 504):
            pass  # transient; back off and retry
        else:
            return None

        time.sleep(2.0 * (2**attempt))

    _s2_failures[0] += 1
    if _s2_failures[0] >= _S2_FAILURE_LIMIT and not _s2_disabled[0]:
        _s2_disabled[0] = True
        print(
            "      ℹ️ Semantic Scholar unavailable "
            f"({_S2_FAILURE_LIMIT} consecutive failures); "
            "continuing without it. "
            "Set SEMANTIC_SCHOLAR_API_KEY in .env to re-enable it."
        )
    return None


def _coarse_year_ok(year, cutoff_date: str = None) -> bool:
    """Cheap year-level cutoff filter used while gathering search hits.

    The precise per-paper date check still happens later in s2_title_search.
    """
    if not cutoff_date or not year:
        return True
    try:
        return int(year) <= int(str(cutoff_date).split("-")[0])
    except (ValueError, TypeError):
        return True


def _normalize_for_dedup(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())


# Words carrying no topical signal: English function words plus the
# instruction verbs that search-task descriptions are phrased with.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by for from had has have how in into is it its
    not of on or that the their them then there these they this those to was were
    what when where which who why will with within
    find finds identify identifies search searching look locate seek paper papers work
    works study studies article articles publication publications literature review
    reviews survey surveys highly cited citation citations foundational seminal canonical
    key core main primary relevant related establish establishing established including
    include includes e.g i.e etc any some such other others more most new novel recent
    real world level macro micro general specific
    research technical report reports introducing introduce introduces introduced
    introduction describing describes describe presenting presents proposing
    proposes propose detailing details original source reference references
    surveying reviewing examining exploring investigating discussing covering
    outlining summarising summarizing establishing demonstrating reporting
    characterising characterizing
    """.split()
)


def content_terms(text: str, limit: int = 12) -> List[str]:
    """Extracts topical keywords from a search task phrased as a sentence.

    Search-task text is written for a human ("Find highly cited papers
    establishing..."), so the instruction wrapper has to be stripped before the
    remainder can be used as a database query.
    """
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", (text or "").lower())
    terms, seen = [], set()
    for w in words:
        # A hyphenated term is also its parts. Search tasks are written with
        # compounds ("fusion-peptide", "classifier-guided", "template-based")
        # that no title repeats verbatim, so keeping only the whole token means
        # the term can never match anything.
        for candidate in [w, *(w.split("-") if "-" in w else ())]:
            if len(candidate) < 3 or candidate in _STOPWORDS or candidate in seen:
                continue
            seen.add(candidate)
            terms.append(candidate)
        if len(terms) >= limit:
            break
    return terms[:limit]


# Methodology vocabulary. These words describe how a study was done, not what
# it was about, so sharing one with a query is no evidence of topical overlap.
# Only field-neutral research vocabulary is listed here. Which words count as
# "method" depends on the field: in a biology paper "random forest" or
# "transformer" is merely the tool, in a machine-learning paper it is the
# subject itself. Field-specific method words therefore come from the
# project's literature_search.json (see SearchConfig), never from this list.
_METHOD_TERMS = frozenset(
    """
    dataset datasets benchmark benchmarks accuracy performance evaluation evaluating
    framework frameworks pipeline pipelines computational silico analysis analyses
    statistical statistics optimisation optimization comparison comparing assessment
    approach approaches technique techniques tool tools metric metrics score scores
    index indices theoretical empirical quantitative qualitative
    """.split()
)

# Search backends, by the name used in literature_search.json.
SEMANTIC_SCHOLAR = "semantic_scholar"
EUROPE_PMC = "europe_pmc"
KNOWN_SOURCES = (SEMANTIC_SCHOLAR, EUROPE_PMC)


@dataclass(frozen=True)
class SearchConfig:
    """Per-project settings for literature search and topical screening.

    The defaults are field-neutral: Semantic Scholar only, and no
    abbreviations, aliases or extra method words. A project overrides them with
    a literature_search.json file in its raw materials (see
    load_search_config), so vocabulary tuned for one field never leaks into
    papers from another.

    sources: backends to query, in order. "europe_pmc" indexes PubMed/MEDLINE
        and life-science preprints; it is the better source for biomedical
        work and of little use for computer science.
    abbreviations: abbreviation -> the words it stands for. An abbreviation
        and its expansion share no letters, so without this a query saying
        "AMP" can never match a title saying "antimicrobial peptides".
    subject_aliases: query term -> concrete names a title may use instead.
        Lexical screening cannot see that "gp41" is a "viral fusion" protein;
        an alias lets such a paper survive screening.
    method_terms: extra words that describe a technique rather than a subject
        in this field, added to the field-neutral _METHOD_TERMS.
    """

    sources: Tuple[str, ...] = (SEMANTIC_SCHOLAR,)
    abbreviations: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    subject_aliases: Dict[str, FrozenSet[str]] = field(default_factory=dict)
    method_terms: FrozenSet[str] = _METHOD_TERMS

    def uses(self, source: str) -> bool:
        return source in self.sources


DEFAULT_SEARCH_CONFIG = SearchConfig()

SEARCH_CONFIG_FILENAME = "literature_search.json"


def _word_list(value, key: str) -> List[str]:
    """Accepts a list of words or one whitespace-separated string."""
    if isinstance(value, str):
        value = value.split()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"'{key}' must be a list of strings or a string of words.")
    return [v.strip().lower() for v in value if v.strip()]


def load_search_config(path: Optional[str]) -> SearchConfig:
    """Reads a literature_search.json file; returns the defaults if absent.

    Every key is optional:
        {
          "sources": ["europe_pmc", "semantic_scholar"],
          "abbreviations": {"amp": ["antimicrobial", "peptide"]},
          "subject_aliases": {"membrane": ["bilayer", "liposome"]},
          "method_terms": ["machine", "learning", "classifier"]
        }
    Keys starting with "_" are ignored, so the file can carry comments.
    """
    if not path or not os.path.exists(path):
        return DEFAULT_SEARCH_CONFIG

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object.")

    known = {"sources", "abbreviations", "subject_aliases", "method_terms"}
    unknown = [k for k in data if k not in known and not k.startswith("_")]
    if unknown:
        raise ValueError(
            f"{path}: unknown key(s) {', '.join(unknown)}; "
            f"expected {', '.join(sorted(known))}."
        )

    sources = tuple(_word_list(data.get("sources", [SEMANTIC_SCHOLAR]), "sources"))
    bad = [s for s in sources if s not in KNOWN_SOURCES]
    if bad or not sources:
        raise ValueError(
            f"{path}: 'sources' must name at least one of {', '.join(KNOWN_SOURCES)}"
            + (f"; got {', '.join(bad)}." if bad else ".")
        )

    abbreviations = {
        str(abbr).lower(): tuple(_word_list(words, f"abbreviations.{abbr}"))
        for abbr, words in (data.get("abbreviations") or {}).items()
    }
    # Aliases are compared against stemmed title words, so they are stemmed
    # too: an alias "virus" must match a title word "virus", stored as "viru".
    subject_aliases = {
        _stem(str(term).lower()): frozenset(
            _stems(_word_list(words, f"subject_aliases.{term}"), {})
        )
        for term, words in (data.get("subject_aliases") or {}).items()
    }
    method_terms = _METHOD_TERMS | frozenset(
        _word_list(data.get("method_terms", []), "method_terms")
    )

    return SearchConfig(
        sources=sources,
        abbreviations=abbreviations,
        subject_aliases=subject_aliases,
        method_terms=method_terms,
    )


def subject_terms(
    text: str, limit: int = 25, config: SearchConfig = DEFAULT_SEARCH_CONFIG
) -> List[str]:
    """Content terms with methodology vocabulary removed."""
    return [
        t for t in content_terms(text, limit=limit) if t not in config.method_terms
    ]


def _stem(term: str) -> str:
    """Folds the commonest inflections so variants of a word compare equal.

    Deliberately shallow: "peptides"/"peptide" and "membranes"/"membrane" must
    match, but aggressive stemming would collide unrelated words and let
    off-topic papers back in.
    """
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    # Only the plural "s" comes off. Stripping "es" as a unit would turn
    # "peptides" into "peptid" while "peptide" stayed whole, so the two would
    # no longer compare equal - the exact failure this is meant to prevent.
    if len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
        return term[:-1]
    return term


# Verb and noun forms of one root ("generative" / "generating" / "generation")
# otherwise count as unrelated words.
_SUFFIXES = ("ation", "ing", "ive", "ion", "ed")


def _variants(term: str, abbreviations: Dict[str, Tuple[str, ...]]) -> set:
    """Every spelling of a term that should count as the same word."""
    out = {_stem(term)}
    # Both sides are expanded, so either spelling matches the other.
    out |= {_stem(w) for w in abbreviations.get(term, ())}
    for suffix in _SUFFIXES:
        if term.endswith(suffix) and len(term) - len(suffix) >= 5:
            out.add(term[: -len(suffix)])
            break
    return out


def _stems(terms, abbreviations: Dict[str, Tuple[str, ...]]) -> set:
    expanded = set()
    for t in terms:
        expanded |= _variants(t, abbreviations)
    return expanded


def _expand_subject(terms: set, config: SearchConfig) -> set:
    """Adds the concrete names a title may use for each query term."""
    expanded = set(terms)
    for term in terms:
        expanded |= config.subject_aliases.get(term, frozenset())
    return expanded


def is_topically_relevant(
    title: str,
    query: str,
    min_overlap: int = 1,
    require_subject: bool = False,
    config: SearchConfig = DEFAULT_SEARCH_CONFIG,
) -> bool:
    """Checks that a candidate title shares subject vocabulary with the query.

    Used to screen papers recalled by the model, which are frequently real but
    from an unrelated field. One shared content word is enough: a title on the
    right subject almost always repeats a term from the query, while unrelated
    literature that recall drags in shares none. Demanding two also rejects
    on-topic papers whose titles are short.

    With require_subject, the overlap must include a word that names a subject
    rather than a method. Database hits need this: a keyword query is ANDed by
    the search backend, so every hit already repeats the query's words, and
    only a subject word distinguishes a paper on the topic from one that merely
    shares a technique. A query made purely of method words has no subject to
    match on, so the check falls back to plain content overlap.
    """
    abbreviations = config.abbreviations
    q_terms = _stems(content_terms(query, limit=25), abbreviations)
    if not q_terms:
        return True
    t_terms = _stems(content_terms(title, limit=40), abbreviations)

    if require_subject:
        q_subject = _stems(subject_terms(query, limit=25, config=config), abbreviations)
        if q_subject:
            return len(_expand_subject(q_subject, config) & t_terms) >= min_overlap

    return len(q_terms & t_terms) >= min_overlap


# --- SEMANTIC SCHOLAR UTILS ---


def s2_title_search(
    title_query: str,
    year_hint: int = None,
    cutoff_date: str = None,
    config: SearchConfig = DEFAULT_SEARCH_CONFIG,
) -> Optional[Dict]:
    """Resolves a paper title to verified metadata.

    Semantic Scholar is always tried first: it is the general-purpose index.
    When the project enables Europe PMC, it is the fallback. Without an API key
    S2 frequently answers 429, and a failure here silently discards a real
    paper, so for biomedical work the Europe PMC fallback is what keeps the
    bibliography populated.
    """
    result = _s2_title_search(title_query, year_hint, cutoff_date)
    if result or not config.uses(EUROPE_PMC):
        return result
    return europepmc_fetch(title_query, year_hint, cutoff_date)


def _s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
    headers = {"X-API-KEY": S2_API_KEY} if S2_API_KEY else {}

    def is_date_valid(p_date, p_year, cutoff_str):
        if not cutoff_str:
            return True
        try:
            c_year, c_month = map(int, cutoff_str.split("-"))
            cutoff_dt = datetime.datetime(c_year, c_month, 1)
            if p_date:
                try:
                    p_dt = datetime.datetime.strptime(p_date, "%Y-%m-%d")
                    return p_dt < cutoff_dt
                except ValueError:
                    pass
            if p_year:
                if p_year < c_year:
                    return True
                if p_year == c_year and c_month > 1:
                    return True
                return False
            return True
        except Exception:
            return True

    try:
        rsp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            headers=headers,
            params={
                "query": title_query,
                "limit": 3,
                "fields": "title,authors,venue,year,abstract,citationCount,journal,publicationDate,externalIds",
            },
            timeout=5,
        )
        if rsp.status_code != 200:
            return None
        results = rsp.json().get("data", [])
        if not results:
            return None

        best_match = None
        highest_ratio = 0

        for r in results:
            if not r.get("title"):
                continue
            if not is_date_valid(r.get("publicationDate"), r.get("year"), cutoff_date):
                continue

            ratio = fuzz.ratio(title_query.lower(), r["title"].lower())
            if year_hint and r.get("year") == year_hint:
                ratio += 10

            if ratio > highest_ratio:
                highest_ratio = ratio
                best_match = r

        if highest_ratio > 70:
            return best_match
        return None
    except Exception as e:
        print(f"      ⚠️ S2 Error for '{title_query}': {e}")
        return None


# --- KEYWORD LITERATURE SEARCH ---
#
# Paper discovery used to rely on the model's built-in Google Search tool,
# which is not available through an OpenAI-compatible endpoint. Without it the
# model can only recall papers from memory: invented titles are caught later by
# s2_title_search, but genuine papers are simply missed. These functions query
# real bibliographic APIs instead, so discovery returns titles that exist.


def s2_keyword_search(
    query: str, limit: int = 15, cutoff_date: str = None
) -> List[Dict]:
    """Searches Semantic Scholar by keyword. Returns [{title, year, source}]."""
    data = _s2_get(
        "paper/search",
        {
            "query": query,
            "limit": max(1, min(limit, 100)),
            "fields": "title,year,abstract,citationCount",
        },
    )
    if not data:
        return []

    hits = []
    for r in data.get("data", []) or []:
        title = (r.get("title") or "").strip()
        if not title or not _coarse_year_ok(r.get("year"), cutoff_date):
            continue
        hits.append(
            {
                "title": title,
                "year": r.get("year"),
                "citation_count": r.get("citationCount") or 0,
                "source": "semantic_scholar",
            }
        )
    return hits


def build_europepmc_queries(
    query: str, config: SearchConfig = DEFAULT_SEARCH_CONFIG
) -> List[str]:
    """Builds Europe PMC queries from precise to permissive.

    Europe PMC ANDs every bare term, so one long query is all-or-nothing.
    Rather than only shortening it from the end, which drops whichever words
    happen to come last, this pins the distinctive terms and lets the rest
    match as alternatives, falling back to truncation.

    Quoted adjacent-word phrases were tried first and removed: measured
    against the live API they were erratic (0, 4 and 130 hits on three
    representative queries, against 92-1327 for the pinned form), because
    which pairs fall out of a keyword string is arbitrary - "machine learning"
    is a real phrase, "learning antimicrobial" is not. Long phrase queries
    also hit the 30 s read timeout, so each attempt cost a stall before
    returning nothing.
    """
    terms = content_terms(query)
    if not terms:
        return []

    # Order subject words first. Selecting the core by position alone pins
    # whatever the sentence happens to open with: "...report surveying
    # computational discovery and design of antimicrobial peptides" pinned
    # "surveying AND computational AND discovery", asking Europe PMC for
    # papers containing the word "surveying", so every rung of the ladder
    # returned nothing. Method and wrapper words may still appear, but only
    # after the subject, where they relax the query instead of fixing it.
    # A compound ranks below its own parts: pinning "membrane-disruption AND
    # membrane AND disruption" demands the hyphenated spelling that titles
    # rarely use, while the parts match either way.
    subject = set(subject_terms(query, limit=len(terms), config=config))

    def rank(term):
        return (term not in subject, "-" in term)

    terms = sorted(terms, key=rank)

    queries = []

    # Pin the distinctive terms, let the remainder match as alternatives.
    # Keeps the subject fixed while relaxing the modifiers.
    core = [t for t in terms if len(t) >= 4][:3] or terms[:3]
    rest = [t for t in terms if t not in core][:6]
    if rest:
        pinned = " AND ".join(f"TITLE_ABS:{t}" for t in core)
        alternatives = " OR ".join(f"TITLE_ABS:{t}" for t in rest)
        queries.append(f"{pinned} AND ({alternatives})")

    # Fallback: progressive truncation. Stops at three terms; any fewer matches
    # on generic vocabulary and, sorted by citations, returns whatever is most
    # cited in all of biomedicine rather than anything on topic.
    for n in (8, 5, 3, 2):
        subset = terms[:n]
        if not subset or len(subset) < min(2, len(terms)):
            break
        candidate = f"TITLE_ABS:({' '.join(subset)})"
        if candidate not in queries:
            queries.append(candidate)

    # Last resort for a search naming a single tool or metric. "HemoPI
    # hemolysis predictor" ANDs to nothing, because the paper introducing
    # HemoPI never calls itself a predictor, while "hemopi" alone finds it at
    # once. Only a distinctive word is worth trying bare, for the reason given
    # above: a bare "peptide" would return the most-cited paper in the field
    # rather than anything on topic.
    for term in terms:
        if len(term) >= 6 and term not in config.method_terms:
            candidate = f"TITLE_ABS:{term}"
            if candidate not in queries:
                queries.append(candidate)
            break

    return queries


def europepmc_search(
    query: str,
    limit: int = 15,
    cutoff_date: str = None,
    config: SearchConfig = DEFAULT_SEARCH_CONFIG,
) -> List[Dict]:
    """Searches Europe PMC by keyword. Returns [{title, year, source}].

    Europe PMC indexes PubMed/MEDLINE and preprints, so it has far better
    coverage of life-science literature than Semantic Scholar's relevance
    ranking, which skews toward computer science.
    """
    failed = []

    def _query(q, retries: int = 2):
        # Measured against the live API under load, a citation-sorted query
        # takes 8-28 s and occasionally longer. At the previous 30 s ceiling
        # most searches timed out whenever several literature threads ran at
        # once, and a timeout is indistinguishable downstream from a genuine
        # empty result, so the run looked like it was asking bad questions
        # when it was really just being cut off.
        for attempt in range(retries + 1):
            try:
                with _EPMC_SLOT:
                    rsp = requests.get(
                        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                        params={
                            "query": q,
                            "format": "json",
                            "pageSize": max(1, min(limit, 100)),
                            "resultType": "core",
                            # Rank by citations so foundational work surfaces
                            # first; the default ordering favours the newest.
                            "sort": "CITED desc",
                        },
                        timeout=_EPMC_TIMEOUT,
                    )
                if rsp.status_code != 200:
                    if attempt == retries:
                        failed.append(f"HTTP {rsp.status_code}")
                        return []
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return rsp.json().get("resultList", {}).get("result", []) or []
            except Exception as e:
                if attempt == retries:
                    print(f"      ⚠️ Europe PMC error for '{q[:60]}': {e}")
                    failed.append(type(e).__name__)
                    return []
                time.sleep(1.5 * (attempt + 1))
        return []

    # Tried from most precise to most permissive; the first tier that returns
    # anything wins, so a sharper query is always preferred to a broader one.
    results = []
    for tier in build_europepmc_queries(query, config):
        if results := _query(tier):
            break

    # A search the database never answered is not a search that found nothing.
    # Reporting both as "no hits" hides an outage behind what looks like a badly
    # phrased question, and sends the caller to model recall believing the
    # literature simply does not exist.
    if not results and failed:
        print(
            f"      ⚠️ Europe PMC unreachable for '{query[:60]}' "
            f"({', '.join(sorted(set(failed)))}); results are incomplete."
        )

    # Deliberately no unrestricted fallback: a bare query searches full text
    # and, sorted by citations, returns the most-cited papers in all of
    # biomedicine (clinical guidelines, meeting abstract collections) rather
    # than anything on topic. Returning nothing is better than that.

    hits = []
    for r in results:
        title = _clean_text(r.get("title", "")).rstrip(".")
        if not title or not _coarse_year_ok(r.get("pubYear"), cutoff_date):
            continue
        try:
            cites = int(r.get("citedByCount") or 0)
        except (ValueError, TypeError):
            cites = 0
        year = int(r["pubYear"]) if str(r.get("pubYear", "")).isdigit() else None
        hits.append(
            {
                "title": title,
                "year": year,
                "citation_count": cites,
                "source": "europe_pmc",
                # The search already returned everything PaperData needs, so
                # the caller can register this paper without looking it up
                # again. That second lookup, run once per candidate, dominated
                # the runtime of the whole literature stage.
                "metadata": europepmc_record_to_s2(r, title, year, cites),
            }
        )
    return hits


def literature_search(
    query: str,
    limit: int = 15,
    cutoff_date: str = None,
    config: SearchConfig = DEFAULT_SEARCH_CONFIG,
) -> List[Dict]:
    """Queries the project's search backends, merging deduplicated hits.

    The backends are config.sources: Semantic Scholar by default, plus or
    instead Europe PMC for biomedical work. Results are ordered by citation
    count so that well-established work is offered to the model first.
    """
    backends = {
        SEMANTIC_SCHOLAR: lambda: s2_keyword_search(
            query, limit=limit, cutoff_date=cutoff_date
        ),
        EUROPE_PMC: lambda: europepmc_search(
            query, limit=limit, cutoff_date=cutoff_date, config=config
        ),
    }
    merged = {}
    for source in config.sources:
        try:
            for hit in backends[source]():
                key = _normalize_for_dedup(hit["title"])
                if not key:
                    continue
                existing = merged.get(key)
                if existing is None or (hit.get("citation_count") or 0) > (
                    existing.get("citation_count") or 0
                ):
                    merged[key] = hit
        except Exception as e:
            print(f"      ⚠️ Search backend {source} failed: {e}")

    return sorted(
        merged.values(), key=lambda h: h.get("citation_count") or 0, reverse=True
    )


def _clean_text(value: str) -> str:
    """Strips the HTML markup Europe PMC embeds in titles and abstracts."""
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", "", value)
    return html.unescape(text).strip()


def _europepmc_authors(record: Dict) -> List[Dict]:
    authors = []
    for a in (record.get("authorList") or {}).get("author", []) or []:
        name = a.get("fullName") or " ".join(
            x for x in [a.get("firstName"), a.get("lastName")] if x
        )
        if name:
            authors.append({"name": name})
    if not authors and record.get("authorString"):
        authors = [
            {"name": n.strip()}
            for n in record["authorString"].rstrip(".").split(",")
            if n.strip()
        ]
    return authors


def doi_from_record(record: dict) -> Optional[str]:
    """The DOI of an S2-shaped record, from either source.

    Semantic Scholar reports it under externalIds["DOI"]; Europe PMC records
    built by europepmc_record_to_s2 carry a plain "doi" key. Returns None when
    the record has neither, which is normal for preprints and old entries.
    """
    if not isinstance(record, dict):
        return None
    doi = record.get("doi")
    if not doi:
        doi = (record.get("externalIds") or {}).get("DOI")
    doi = (doi or "").strip()
    return doi or None


def europepmc_record_to_s2(
    record: Dict, title: str = None, year: int = None, citations: int = None
) -> Dict:
    """Reshapes a Europe PMC record into Semantic Scholar's field names.

    Callers downstream were written against the S2 response, so presenting both
    sources in one shape keeps them unchanged.
    """
    j_info = record.get("journalInfo") or {}
    journal_name = (j_info.get("journal") or {}).get("title") or record.get(
        "journalTitle"
    )
    if title is None:
        title = _clean_text(record.get("title", "")).rstrip(".")
    if year is None:
        raw_year = record.get("pubYear")
        year = int(raw_year) if str(raw_year).isdigit() else None
    if citations is None:
        try:
            citations = int(record.get("citedByCount") or 0)
        except (ValueError, TypeError):
            citations = 0

    return {
        "title": title,
        "authors": _europepmc_authors(record),
        "venue": journal_name or "Europe PMC",
        "year": year,
        "abstract": _clean_text(record.get("abstractText", "")),
        "citationCount": citations,
        "journal": {
            "name": journal_name,
            "volume": j_info.get("volume"),
            "pages": record.get("pageInfo"),
        },
        "publicationDate": record.get("firstPublicationDate"),
        "doi": record.get("doi"),
    }


def europepmc_fetch(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
    """Looks a paper up in Europe PMC and returns it shaped like an S2 record.

    The returned dict uses Semantic Scholar's field names so that callers which
    already understand s2_title_search output need no changes.
    """
    if not title_query:
        return None

    try:
        rsp = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": f'TITLE:"{title_query}"',
                "format": "json",
                "pageSize": 5,
                "resultType": "core",
            },
            # Same ceiling as the keyword search: this endpoint is no faster,
            # and a lookup that times out leaves a recalled citation
            # unverified, which is worse than waiting for it.
            timeout=_EPMC_TIMEOUT,
        )
        if rsp.status_code != 200:
            return None
        results = rsp.json().get("resultList", {}).get("result", []) or []
    except Exception as e:
        print(f"      ⚠️ Europe PMC lookup error for '{title_query}': {e}")
        return None

    best, best_ratio = None, 0
    for r in results:
        title = _clean_text(r.get("title", "")).rstrip(".")
        if not title:
            continue

        year = r.get("pubYear")
        year = int(year) if str(year).isdigit() else None
        if not _coarse_year_ok(year, cutoff_date):
            continue

        ratio = fuzz.ratio(title_query.lower(), title.lower())
        if year_hint and year == year_hint:
            ratio += 10
        if ratio > best_ratio:
            best_ratio, best = ratio, (r, title, year)

    if best_ratio <= 70 or best is None:
        return None

    record, title, year = best
    return europepmc_record_to_s2(record, title, year)
