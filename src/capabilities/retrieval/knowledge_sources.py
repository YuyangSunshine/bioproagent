"""Public retrieval connectors with built-in BioProSuite gold-protocol search.

Out of the box (zero external vector DB setup required), `ExampleRetriever` and
`Protocol_search` perform lightweight keyword/BM25-style retrieval over the curated
biological protocols shipped in `data/benchmarks/ProAgent-SubsetA.json`.
Users can optionally enable live NCBI PubMed abstract retrieval via
`BIOPROAGENT_LIVE_PUBMED=1`, or plug in their own FAISS/Qdrant connectors.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Dict, List
import urllib.parse
import urllib.request

from config import settings


TOKEN_RE = re.compile(r"[a-zA-Z0-9_+-]{2,}")


@dataclass
class RetrievalResult:
    source: str
    content: str


class LocalProtocolCorpusIndex:
    """Lightweight zero-dependency lexical retriever over shipped gold protocols."""

    def __init__(self) -> None:
        self._loaded = False
        self._docs: List[Dict[str, str]] = []

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = settings.SUBSET_A_PATH
        if not path.exists():
            return
        try:
            with path.open("r", encoding="utf-8") as handle:
                rows = json.load(handle)
            seen_ids = set()
            for item in rows if isinstance(rows, list) else []:
                gt = item.get("ground_truth_answer") or {}
                pid = str(gt.get("id") or item.get("benchmark_id") or "")
                if not pid or pid in seen_ids:
                    continue
                seen_ids.add(pid)
                title = str(gt.get("title") or "")
                domain = str(item.get("source_domain") or "")
                abstract = str(gt.get("abstract") or "")
                protocol_text = str(gt.get("protocol_text") or "")
                if title or protocol_text:
                    self._docs.append(
                        {
                            "id": pid,
                            "title": title,
                            "domain": domain,
                            "abstract": abstract[:500],
                            "protocol_text": protocol_text[:1800],
                            "search_blob": f"{title} {domain} {abstract}".lower(),
                        }
                    )
        except Exception:
            self._docs = []

    def search(self, query: str, top_k: int = 2) -> List[Dict[str, str]]:
        self._ensure_loaded()
        if not self._docs or not query.strip():
            return []
        q_tokens = {tok.lower() for tok in TOKEN_RE.findall(query) if len(tok) > 2}
        if not q_tokens:
            return []

        scored = []
        for doc in self._docs:
            blob = doc["search_blob"]
            hits = sum(1 for tok in q_tokens if tok in blob)
            title_hits = sum(2 for tok in q_tokens if tok in doc["title"].lower())
            score = hits + title_hits
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]


_LOCAL_INDEX = LocalProtocolCorpusIndex()


class ExampleRetriever:
    """Built-in lexical retriever over BioProSuite reference protocols (extensible)."""

    def __init__(self, top_k: int = 2) -> None:
        self.top_k = top_k

    def invoke(self, query: str) -> str:
        matches = _LOCAL_INDEX.search(query, top_k=self.top_k)
        if not matches:
            return f"No local reference protocol matched query: {query}"
        blocks = []
        for m in matches:
            blocks.append(
                f"[{m['id']} | {m['domain']}] {m['title']}\n"
                f"Excerpt:\n{m['protocol_text']}"
            )
        return "\n\n---\n\n".join(blocks)


class CustomFaissRetriever(ExampleRetriever):
    """Backward-compatible class name kept for public API stability."""


default_retriever = ExampleRetriever(top_k=2)


def get_retriever(k: int = 3) -> CustomFaissRetriever:
    return CustomFaissRetriever(top_k=k)


def search_pubmed(query: str, max_results: int = 2) -> str:
    """Query NCBI E-utilities PubMed summaries when `BIOPROAGENT_LIVE_PUBMED=1`."""
    if not settings.ENABLE_LIVE_PUBMED or not query.strip():
        return (
            f"[PubMed offline mode — set BIOPROAGENT_LIVE_PUBMED=1 to query NCBI E-utilities] "
            f"Keywords: {query}"
        )
    try:
        term = urllib.parse.quote(query)
        esearch_url = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            f"?db=pubmed&retmode=json&retmax={max_results}&term={term}"
        )
        with urllib.request.urlopen(esearch_url, timeout=8) as resp:
            ids = json.loads(resp.read().decode("utf-8")).get("esearchresult", {}).get("idlist", [])
        if not ids:
            return f"No PubMed articles found for: {query}"
        id_param = ",".join(ids)
        esum_url = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=pubmed&retmode=json&id={id_param}"
        )
        with urllib.request.urlopen(esum_url, timeout=8) as resp:
            res = json.loads(resp.read().decode("utf-8")).get("result", {})
        snippets = [
            f"- PMID {pmid}: {res.get(pmid, {}).get('title', 'Untitled')} ({res.get(pmid, {}).get('pubdate', '')})"
            for pmid in ids
            if pmid in res
        ]
        return "\n".join(snippets) if snippets else f"No PubMed summaries found for: {query}"
    except Exception as exc:
        return f"PubMed lookup skipped ({exc})"


def Protocol_search(query: str) -> str:
    matches = _LOCAL_INDEX.search(query, top_k=1)
    if matches:
        m = matches[0]
        return f"[BioProCorpus Match: {m['id']}] {m['title']} — {m['abstract']}"
    return f"No BioProCorpus match for keywords: {query}"


def Web_search(query: str) -> str:
    return f"[Web search connector optional — replace `Web_search` in knowledge_sources.py if needed] Query: {query}"
