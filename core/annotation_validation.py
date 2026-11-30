"""Structural Validation and crossfield vberification on original text"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict, cast
from collections import Counter
from collections.abc import Iterable

from core.schema_validation import ValidationIssue, validate_schema

class _Article(TypedDict):
    article_id: str
    title: str
    subtitle: str
    body: str

class _Span(TypedDict):
    article_id: str
    field: Literal["title", "subtitle", "body"]
    start: int
    end: int
    quote: str
    
class _Mention(TypedDict):
    id: str
    span: _Span
    entity_id: NotRequired[str]
    
class _Attribution(TypedDict):
    kind: Literal["editorial", "attributed", "unknown"]
    entity_id: NotRequired[str]
    mention_id: NotRequired[str]
    
class _Proposition(TypedDict):
    predicate: str
    subject_id: NotRequired[str]
    object_id: NotRequired[str]
    subject_mention_id: NotRequired[str]
    object_mention_id: NotRequired[str]
    
class _Utterance(TypedDict):
    id: str
    evidence: list[_Mention]
    attribution: NotRequired[_Attribution]
    
class _Claim(TypedDict):
    id: str
    article_id: str
    evidence: list[_Span]
    proposition: NotRequired[_Proposition]
    attribution: NotRequired[_Attribution]
    utterance_ids: NotRequired[list[str]]

class _Viewpoint(TypedDict):
    id: str
    claim_ids: list[str]
    
class _Annotations(TypedDict):
    article_id: str
    mentions: list[_Mention]
    claims: list[_Claim]
    utterances: NotRequired[list[_Utterance]]
    viewpoints: NotRequired[list[_Viewpoint]]
    
def _issue(code: str, path: str, message: str) -> ValidationIssue:
    return ValidationIssue(
        code=f"annotations.{code}",
        path = path,
        severity="error",
        message=message
    )
    
def _validate_span(span: _Span, article: _Article, path: str) -> list[ValidationIssue]:
    if span["article_id"] != article["article_id"]:
        return [
            _issue(
                "span_article_mismatch",
                f"{path}/article_id",
                f"Span article_id '{span['article_id']}' does not match article article_id '{article['article_id']}'"
            )
        ]
        
    field = span["field"]
    text = article.get(field)
    
    if text is None:
        return [
            _issue(
                "missing_text_field",
                f"{path}/field",
                f"Article does not have field '{field!r}'"
            )
        ]
        
    start, end = span["start"], span["end"]
    if not 0 <= start < end <= len(text):
        return [
            _issue(
                "invalid_span_bounds",
                path,
                f"Span [{start}, {end}) is out of bounds for field '{field}' with length {len(text)}"
            )
        ]
        
    if text[start:end] != span["quote"]:
        return [
            _issue(
                "quote_mismatch",
                f"{path}/quote",
                f"Span quote '{span['quote']}' does not match text in field '{field}' at [{start}, {end}): '{text[start:end]}'"
            )
        ]
        
    return []

def _count_ids(
    ids: Iterable[str],
    collection: str,
    issues: list[ValidationIssue]
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for index, record_id in enumerate(ids):
        counts[record_id] +=1
        if counts[record_id] > 1:
            issues.append(
                _issue(
                    "duplicate_id",
                    f"/{collection}/{index}/id",
                    f"Duplicate {collection} id '{record_id!r}'"
                )
            )
            
    return counts

def _check_reference(
    record_id: str,
    counts: Counter[str],
    collection: str,
    path: str,
    issues: list[ValidationIssue]
) -> bool:
    count = counts[record_id]
    if count ==1:
        return True
    
    if count == 0:
        issues.append(
            _issue(
                "unknown_reference",
                path,
                f"Reference to unknown {collection} id '{record_id!r}'"
            )
        )
    else:
        issues.append(
            _issue(
                "ambiguous_reference",
                path,
                f"Reference to ambiguous {collection} id '{record_id!r}'"
            )
        )
        
    return False

def _validate_local_references(
    bundle: _Annotations
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    utterances = bundle.get("utterances", [])
    viewpoints = bundle.get("viewpoints", [])
    
    mention_counts = _count_ids((item["id"] for item in bundle["mentions"]), "mentions", issues)
    claim_counts = _count_ids((item["id"] for item in bundle["claims"]), "claims", issues)
    utterance_counts = _count_ids((item["id"] for item in utterances), "utterances", issues)
    
    _count_ids((item["id"] for item in viewpoints), "viewpoints", issues)
    
    mentions = {
        item["id"]: item for item in bundle["mentions"] if mention_counts[item["id"]] == 1
    }
    
    def check_mention(mention_id: str | None, entity_id: str | None, path: str) -> None:
        if mention_id is None:
            return
        
        if not _check_reference(mention_id, mention_counts, "mentions", path, issues):
            return
        
        mention_entity = mentions[mention_id].get("entity_id")
        
        if entity_id is not None and mention_entity is not None and entity_id != mention_entity:
            issues.append(
                _issue(
                    "mention_entity_mismatch",
                    path,
                    f"Mention '{mention_id}' has entity_id '{mention_entity!r}' which does not match reference entity_id '{entity_id!r}'"
                )
            )
            
    for index, claim in enumerate(bundle["claims"]):
        path = f"/claims/{index}"
        proposition = claim.get("proposition")
        if proposition is not None:
            check_mention(proposition.get("subject_mention_id"), proposition.get("subject_id"), f"{path}/proposition/subject_mention_id")
            check_mention(proposition.get("object_mention_id"), proposition.get("object_id"), f"{path}/proposition/object_mention_id")
            
        attribution = claim.get("attribution")
        if attribution is not None:
            check_mention(attribution.get("mention_id"), attribution.get("entity_id"), f"{path}/attribution/mention_id")
            
        for ref_index , utterance_id in enumerate(claim.get("utterance_ids", [])):
            _check_reference(utterance_id, utterance_counts, "utterances", f"{path}/utterance_ids/{ref_index}", issues)
            
    for index, utterance in enumerate(utterances):
        attribution = utterance.get("attribution")
        if attribution is not None:
            check_mention(attribution.get("mention_id"), attribution.get("entity_id"), f"/utterances/{index}/attribution/mention_id")
            
    for index, viewpoint in enumerate(viewpoints):
        for ref_index, claim_id in enumerate(viewpoint["claim_ids"]):
            _check_reference(claim_id, claim_counts, "claims", f"/viewpoints/{index}/claim_ids/{ref_index}", issues)
            
    return issues
    

def validate_annotations(payload: object, article: object) -> list[ValidationIssue]:
    """Check the srtucture of two inputs and thei correspondance with the text"""
    
    issues = validate_schema("annotations", payload)
    issues.extend(
        ValidationIssue(
            code=issue.code,
            path=f"/article/{issue.path}",
            severity=issue.severity,
            message=issue.message
        ) for issue in validate_schema("article", article)
    )
    
    if issues:
        return sorted(issues, key=lambda issue: (issue.path, issue.code, issue.message))
    
    bundle = cast(_Annotations, payload)
    document = cast(_Article, article)
    article_id = document["article_id"]
    
    if bundle["article_id"] != article_id:
        return [
            _issue(
                "article_mismatch",
                "/article_id",
                f"Annotations article_id '{bundle['article_id']}' does not match article article_id '{article_id}'"
            )
        ]
        
    for index, mention in enumerate(bundle["mentions"]):
        issues.extend(
            _validate_span(mention["span"], document, f"/mentions/{index}/span")
        )
        
    for index, claim in enumerate(bundle["claims"]):
        path = f"/claims/{index}"
        if claim["article_id"] != article_id:
            issues.append(
                _issue(
                    "claim_article_mismatch",
                    f"{path}/article_id",
                    f"Claim article_id '{claim['article_id']}' does not match article article_id '{article_id}'"
                )
            )
            
        for evidence_index, span in enumerate(claim["evidence"]):
            issues.extend(
                _validate_span(span, document, f"{path}/evidence/{evidence_index}")
            )
            
    for index, utterance in enumerate(bundle.get("utterances", [])):
        for evidence_index, span in enumerate(utterance["evidence"]):
            path = f"/utterances/{index}/evidence/{evidence_index}"
            issues.extend(
                _validate_span(span["span"], document, path)
            )
            
    issues.extend(_validate_local_references(bundle))
            
    return sorted(issues, key=lambda issue: (issue.path, issue.code, issue.message))