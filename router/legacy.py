"""Explainable, query-only routing rules (v2), authored on train/validation only."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re


ROUTER_VERSION = "rules-v2"
ROUTER_RULES = {
    "order": ["hybrid_reranking", "hybrid", "dense"],
    "hybrid_reranking": {
        "rule_1": "multi_hop_signal AND keyword_count >= 4 AND (technical_term_count >= 1 OR word_count >= 8)",
        "rule_2": "question_type in {comparison, relationship} AND keyword_count >= 4",
        "rule_3": "relation_cue_count >= 1 AND keyword_count >= 5 AND word_count >= 10",
        "rationale": "Reserve cross-encoder reranking for explicit multi-step/relational queries with substantive query content.",
    },
    "hybrid": {
        "rule": "technical_term_count >= 2 OR (word_count >= 7 AND technical_term_density >= 0.14) OR keyword_density >= 0.72",
        "rationale": "Use lexical+dense retrieval where terminology or content-word concentration suggests exact-term matching may help.",
    },
    "dense": {
        "rule": "default when neither the complex-query nor hybrid rule matches",
        "rationale": "Use semantic retrieval for direct queries without the specified lexical or relational signals.",
    },
    "feature_definitions": {
        "technical_term": "Acronym, token containing digits, or hyphen/slash/underscore compound detected by regex.",
        "keyword": "Word not in the fixed English stopword list; this is a content-word proxy, not a learned keyword extractor.",
        "multi_concept": "At least one relation cue and at least four non-stopword tokens.",
        "multi_hop": "Why/cause/reason or an explicit relation/comparison/process cue matched by regex.",
    },
    "threshold_status": "Heuristic thresholds; inspected and revised using train/validation questions only, not test questions or their scores.",
}

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-_/][A-Za-z0-9]+)*")
_TECH_RE = re.compile(r"(?:[A-Z]{2,}[A-Z0-9-]*|[A-Za-z]+\d+[A-Za-z0-9-]*|\w+[-_/]\w+)")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "the", "their",
    "this", "to", "what", "when", "which", "who", "why", "with",
}
_TYPE_PATTERNS = {
    "definition": r"\b(what is|what are|define|definition|stands for)\b",
    "comparison": r"\b(compare|comparison|compared|versus|difference|similarit|which .* better)\b",
    "relationship": r"\b(relation|relationship|interact|between|affect|influence|contribute|role of|connect|link|align|correlate)\b",
    "causal": r"\b(why|cause|reason|rationale|effect of)\b",
    "method": r"\b(how does|how is|how are|method|approach|procedure|process|mechanism)\b",
    "result": r"\b(result|finding|performance|outcome|achieve|evaluate|evaluation)\b",
}
_RELATION_CUES = re.compile(
    r"\b(compare|comparison|compared|relationship|relation|interact|versus|"
    r"difference|similarit|across|combine|both|multiple|several|respectively|"
    r"between|affect|influence|contribute|role of|connect|link|align|correlate)\b"
)
_MULTIHOP_CUES = re.compile(
    r"\b(why|cause|reason|rationale|compare|comparison|relationship|interaction|"
    r"how .* (?:affect|contribute|influence|interact|depend|lead to|connect|link|align|correlate)|"
    r"in relation to|across .* and|combined effect|trade-?off)\b"
)


@dataclass(frozen=True)
class QueryFeatures:
    word_count: int
    technical_term_count: int
    technical_term_density: float
    keyword_count: int
    keyword_density: float
    question_type: str
    relation_cue_count: int
    multi_hop_signal: bool
    multi_concept_signal: bool


@dataclass(frozen=True)
class RoutingDecision:
    strategy: str
    explanation: str
    features: QueryFeatures
    router_version: str = ROUTER_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_query(question: str) -> QueryFeatures:
    text = (question or "").strip()
    lower = text.lower()
    words = _WORD_RE.findall(text)
    word_count = len(words)
    technical_count = len(_TECH_RE.findall(text))
    keywords = [word for word in words if word.lower() not in _STOPWORDS]
    keyword_count = len(keywords)
    keyword_density = keyword_count / word_count if word_count else 0.0
    technical_density = technical_count / word_count if word_count else 0.0

    question_type = "other"
    for label, pattern in _TYPE_PATTERNS.items():
        if re.search(pattern, lower):
            question_type = label
            break

    relation_count = len(_RELATION_CUES.findall(lower))
    multi_hop = bool(_MULTIHOP_CUES.search(lower))
    multi_concept = relation_count > 0 and keyword_count >= 4

    return QueryFeatures(
        word_count=word_count,
        technical_term_count=technical_count,
        technical_term_density=round(technical_density, 4),
        keyword_count=keyword_count,
        keyword_density=round(keyword_density, 4),
        question_type=question_type,
        relation_cue_count=relation_count,
        multi_hop_signal=multi_hop,
        multi_concept_signal=multi_concept,
    )


class AdaptiveRouter:
    version = ROUTER_VERSION
    rules = ROUTER_RULES

    def route(self, question: str) -> RoutingDecision:
        features = analyze_query(question)
        complex_reasons = []

        if (
            features.multi_hop_signal
            and features.keyword_count >= 4
            and (features.technical_term_count >= 1 or features.word_count >= 8)
        ):
            complex_reasons.append(
                f"multi-hop cue with {features.keyword_count} content terms and "
                f"{features.technical_term_count} technical term(s)"
            )
        if (
            features.question_type in {"comparison", "relationship"}
            and features.keyword_count >= 4
        ):
            complex_reasons.append(
                f"{features.question_type} type with {features.keyword_count} content terms"
            )
        if (
            features.relation_cue_count >= 1
            and features.keyword_count >= 5
            and features.word_count >= 10
        ):
            complex_reasons.append(
                f"relational query with {features.relation_cue_count} relation cue(s), "
                f"{features.keyword_count} content terms, and {features.word_count} words"
            )

        if complex_reasons:
            strategy = "hybrid_reranking"
            explanation = "Hybrid + Reranking selected: " + "; ".join(complex_reasons) + "."
        elif (
            features.technical_term_count >= 2
            or (features.word_count >= 7 and features.technical_term_density >= 0.14)
            or features.keyword_density >= 0.72
        ):
            strategy = "hybrid"
            matched = []
            if features.technical_term_count >= 2:
                matched.append(f"technical_term_count={features.technical_term_count} >= 2")
            if features.word_count >= 7 and features.technical_term_density >= 0.14:
                matched.append(
                    f"technical_term_density={features.technical_term_density:.4f} >= 0.14"
                )
            if features.keyword_density >= 0.72:
                matched.append(f"keyword_density={features.keyword_density:.4f} >= 0.72")
            strategy = "hybrid"
            explanation = "Hybrid selected: " + "; ".join(matched) + "."
        else:
            strategy = "dense"
            explanation = (
                "Dense selected: no complex-query rule matched and hybrid thresholds "
                f"were not met (technical_terms={features.technical_term_count}, "
                f"technical_density={features.technical_term_density:.4f}, "
                f"keyword_density={features.keyword_density:.4f})."
            )

        return RoutingDecision(strategy, explanation, features, self.version)
