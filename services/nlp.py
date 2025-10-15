from typing import List, Dict, Any, Tuple, Optional, Callable
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    # Optional HF models (paraphrase-strong)
    from sentence_transformers import SentenceTransformer
    _hf_model = SentenceTransformer("all-mpnet-base-v2")
except Exception:  # pragma: no cover
    _hf_model = None

# Optional metrics
try:
    from rouge_score import rouge_scorer as _rouge_scorer
    _rouge = _rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
except Exception:  # pragma: no cover
    _rouge = None

try:
    from bert_score import score as _bert_score
except Exception:  # pragma: no cover
    _bert_score = None

ProgressCallback = Optional[Callable[[int, str], None]]


def split_into_sentences(text: str) -> List[str]:
    # Simple rule-based splitter; adequate for demo
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def _remove_quotes_and_bibliography(text: str, ignore_options: Dict[str, bool]) -> str:
    if not text:
        return text
    cleaned = text
    if ignore_options.get("quotes"):
        # Remove quoted blocks
        cleaned = re.sub(r"\"[^\"]+\"", " ", cleaned)
        cleaned = re.sub(r"'[^']+'", " ", cleaned)
    if ignore_options.get("bibliography"):
        # Drop sections starting with common bibliography markers
        cleaned = re.split(r"(?i)\b(references|bibliography|works cited)\b", cleaned)[0]
    if ignore_options.get("common"):
        # Remove very common phrases
        common = [
            r"in conclusion", r"in summary", r"as a result", r"the purpose of this", r"this paper discusses"
        ]
        for pat in common:
            cleaned = re.sub(pat, " ", cleaned, flags=re.I)
    return cleaned


def _compute_tfidf_similarity(query_sentences: List[str], corpus_sentences: List[str]) -> List[List[float]]:
    vectorizer = TfidfVectorizer(stop_words="english")
    all_sentences = corpus_sentences + query_sentences
    tfidf = vectorizer.fit_transform(all_sentences)
    corpus_vecs = tfidf[: len(corpus_sentences)]
    query_vecs = tfidf[len(corpus_sentences) :]
    sims = cosine_similarity(query_vecs, corpus_vecs)
    return sims.tolist()


def _compute_hf_similarity(query_sentences: List[str], corpus_sentences: List[str]) -> List[List[float]]:
    if _hf_model is None:
        return _compute_tfidf_similarity(query_sentences, corpus_sentences)
    q_emb = _hf_model.encode(query_sentences, convert_to_tensor=False, normalize_embeddings=True)
    c_emb = _hf_model.encode(corpus_sentences, convert_to_tensor=False, normalize_embeddings=True)
    # Cosine between normalized vectors = dot product
    sims = []
    for qe in q_emb:
        row = []
        for ce in c_emb:
            dot = sum(a * b for a, b in zip(qe, ce))
            row.append(float(dot))
        sims.append(row)
    return sims


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _ngram_jaccard(a: str, b: str, n: int) -> float:
    def ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
        return [tuple(tokens[i:i+n]) for i in range(0, max(0, len(tokens) - n + 1))]
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    ga, gb = set(ngrams(ta, n)), set(ngrams(tb, n))
    if not ga or not gb:
        return 0.0
    inter = len(ga & gb)
    union = len(ga | gb)
    return inter / union if union else 0.0


def _rouge_l(a: str, b: str) -> float:
    if _rouge is None:
        return 0.0
    scores = _rouge.score(a, b)
    return float(scores["rougeL"].fmeasure or 0.0)


def _bert_f1(a_list: List[str], b_list: List[str]) -> Optional[List[float]]:
    if _bert_score is None:
        return None
    try:
        P, R, F1 = _bert_score(a_list, b_list, lang="en", verbose=False)
        return [float(x) for x in F1]
    except Exception:
        return None


def analyze_similarity(
    query_text: str,
    db_documents: List[Dict],
    online_documents: List[Dict],
    use_hf: bool = False,
    threshold_percent: float = 80.0,
    ignore_options: Dict[str, bool] | None = None,
    progress_callback: ProgressCallback = None,
) -> Dict[str, Any]:
    ignore_options = ignore_options or {}
    if progress_callback:
        progress_callback(2, "Cleaning input")
    cleaned_query = _remove_quotes_and_bibliography(query_text, ignore_options)
    query_sentences = split_into_sentences(cleaned_query)
    if progress_callback:
        progress_callback(8, "Preparing corpus")

    # Build corpus sentences with provenance
    corpus_sentences = []
    provenance = []  # (source_type, source_id, snippet/title)

    for d in db_documents:
        content = _remove_quotes_and_bibliography(d.get("content", ""), ignore_options)
        sents = split_into_sentences(content)
        for s in sents:
            corpus_sentences.append(s)
            provenance.append({"type": "db", "id": d.get("id"), "title": d.get("title", "DB Document")})

    for i, od in enumerate(online_documents):
        content = _remove_quotes_and_bibliography(od.get("content", ""), ignore_options)
        sents = split_into_sentences(content)
        for s in sents:
            corpus_sentences.append(s)
            provenance.append({"type": "web", "id": i, "title": od.get("title", od.get("url", "Online Source")), "url": od.get("url")})

    if not corpus_sentences:
        corpus_sentences = [""]
        provenance = [{"type": "none"}]

    if progress_callback:
        progress_callback(20, "Computing similarities")
    base_sims = _compute_hf_similarity(query_sentences, corpus_sentences) if use_hf else _compute_tfidf_similarity(query_sentences, corpus_sentences)

    # Precompute best matches per sentence across corpus for additional metrics
    per_sentence = []
    threshold = max(0.0, min(1.0, threshold_percent / 100.0))
    max_scores = []

    # Track per source aggregates
    per_source: Dict[str, Dict[str, Any]] = {}

    total = max(1, len(query_sentences))

    for idx, s in enumerate(query_sentences):
        if progress_callback:
            # Advance progress from 20 to 90 over sentences
            progress = 20 + int(70 * (idx / total))
            progress_callback(progress, f"Scoring sentence {idx+1}/{total}")
        row = base_sims[idx] if base_sims else []
        best_j = max(range(len(row)), key=lambda j: row[j]) if row else 0
        base_score = float(row[best_j]) if row else 0.0
        prov = provenance[best_j] if provenance else None
        ref = corpus_sentences[best_j] if corpus_sentences else ""

        # Additional signals
        uni = _ngram_jaccard(s, ref, 1)
        bi = _ngram_jaccard(s, ref, 2)
        tri = _ngram_jaccard(s, ref, 3)
        rougeL = _rouge_l(s, ref)
        # BERTScore single pair if available
        bert_f1 = _bert_f1([s], [ref])
        bert = bert_f1[0] if bert_f1 else 0.0

        # Length normalization: downweight very short sentences
        tokens = len(_tokenize(s))
        length_factor = tokens / (tokens + 8)  # k=8

        # Weighted composite
        weights = {
            "base": 0.5,
            "ngram": 0.15,  # combined n-grams
            "rouge": 0.2,
            "bert": 0.15,
        }
        ngram_mix = (uni * 0.4) + (bi * 0.35) + (tri * 0.25)
        composite = (
            weights["base"] * base_score +
            weights["ngram"] * ngram_mix +
            weights["rouge"] * rougeL +
            weights["bert"] * bert
        )
        composite = max(0.0, min(1.0, composite)) * length_factor

        match_info = {
            "score": composite,
            "provenance": prov,
            "components": {
                "base": round(base_score * 100, 2),
                "unigram": round(uni * 100, 2),
                "bigram": round(bi * 100, 2),
                "trigram": round(tri * 100, 2),
                "rougeL": round(rougeL * 100, 2),
                "bert": round(bert * 100, 2),
                "length_factor": round(length_factor * 100, 2),
            },
        }

        max_scores.append(composite)
        per_sentence.append({
            "text": s,
            "similar": composite >= threshold,
            "score": round(composite * 100, 2),
            "match": match_info,
        })

        # Aggregate by source
        if prov:
            key = (prov.get("url") or prov.get("title") or str(prov))
            if key not in per_source:
                per_source[key] = {
                    "title": prov.get("title"),
                    "url": prov.get("url"),
                    "type": prov.get("type"),
                    "max_score": 0.0,
                    "sentences": [],
                }
            per_source[key]["max_score"] = max(per_source[key]["max_score"], composite)
            per_source[key]["sentences"].append({"query": s, "score": round(composite * 100, 2)})

    if progress_callback:
        progress_callback(92, "Aggregating results")
    overall = round(sum(max_scores) / len(max_scores) * 100, 2) if max_scores else 0.0

    # Convert per_source to list
    per_source_list = []
    for key, info in per_source.items():
        scores = [s["score"] for s in info["sentences"]]
        mean_score = round(sum(scores) / len(scores), 2) if scores else 0.0
        best = max(info["sentences"], key=lambda x: x["score"]) if info["sentences"] else None
        snippet = best["query"][:240] + ("…" if best and len(best["query"]) > 240 else "") if best else ""
        per_source_list.append({
            "title": info.get("title") or key,
            "url": info.get("url"),
            "type": info.get("type"),
            "mean_score": mean_score,
            "max_score": round(info.get("max_score", 0.0) * 100, 2),
            "snippet": snippet,
            "count": len(info.get("sentences", [])),
        })
    per_source_list.sort(key=lambda x: x["mean_score"], reverse=True)

    result = {
        "overall_similarity": overall,
        "sentences": per_sentence,
        "sources": per_source_list,
        "meta": {
            "method": "hf" if use_hf and _hf_model is not None else "tfidf",
            "threshold": threshold_percent,
            "ignore": ignore_options,
            "model": "all-mpnet-base-v2" if _hf_model is not None else "tfidf",
        },
    }
    if progress_callback:
        progress_callback(100, "Done")
    return result


