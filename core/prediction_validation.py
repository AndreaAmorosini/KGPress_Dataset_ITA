"""Validate local references and diagnose predictions"""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal, cast

from core.predicates import PredicateRegistry
from core.schema_validation import ValidationIssue, validate_schema

_Record = dict[str, Any]

def validate_prediction(
    payload: object,
    registry: PredicateRegistry,
) -> list[ValidationIssue]:
    """Validate format and references"""
    
    issues = validate_schema("predicted_graph", payload)
    if issues:
        return issues
    
    graph = cast(_Record, payload)
    
    def add(code: str, path: str, message: str, severity: Literal["error", "warning"] = "error") -> None:
        issues.append(
            ValidationIssue(
                code=f"prediction.{code}", path=path, message=message, severity=severity
            )
        )
        
    records: dict[str, list[_Record]] = {
        collection: graph.get(collection, [])
        for collection in ("nodes", "edges", "mentions", "claims", "utterances", "viewpoints")
    }
    indexes: dict[str, dict[str, _Record]] = {}
    counts: dict[str, Counter[str]] = {}
    
    for collection, items in records.items():
        seen: Counter[str] = Counter()
        for index, item in enumerate(items):
            record_id = item["id"]
            seen[record_id] += 1
            if seen[record_id] > 1:
                add(
                    "duplicate_id",
                    f"/{collection}/{index}/id",
                    f"Duplicate ID '{record_id}' in collection '{collection}'",
                )
                
        counts[collection] = seen
        indexes[collection] = {item["id"]: item for item in items if seen[item["id"]] == 1}
        
    
    def resolve(collection: str,  record_id: str, path: str) -> _Record | None:
        count = counts[collection][record_id]
        if count == 1:
            return indexes[collection][record_id]
        if count == 0:
            add(
                "unknown_reference",
                path,
                f"Reference to unknown ID '{record_id}' in collection '{collection}'",
            )
        else:
            add(
                "ambiguous_reference",
                path,
                f"Reference to ambiguous ID '{record_id}' in collection '{collection}'",
            )
            
        return None
    
    scope = graph["scope"]
    declared_articles = graph.get("article_ids")
    allowed_articles = set(declared_articles) if declared_articles is not None else None
    if scope["kind"] == "article":
        allowed_articles = {scope["id"]}
        if declared_articles is not None and declared_articles != [scope["id"]]:
            add(
                "scope_article_mismatch",
                "/article_ids",
                f"Declared article IDs {declared_articles} do not match scope article ID '{scope['id']}'",
            )
            
    def check_article(article_id: str, path: str) -> None:
        if allowed_articles is not None and article_id not in allowed_articles:
            add(
                "article_out_of_scope",
                path,
                f"Article ID '{article_id}' is out of scope {allowed_articles}",
            )
            
    def check_span(span: _Record, path: str, expected_article: str | None = None) -> None:
        span_article = span["article_id"]
        if expected_article is not None and span_article != expected_article:
            add(
                "document_mismatch",
                f"{path}/article_id",
                f"Span article ID '{span_article}' does not match expected article ID '{expected_article}'",
            )
        else:
            check_article(span_article, f"{path}/article_id")
            
        if span["end"] <= span["start"]:
            add(
                "invalid_span_bounds",
                path,
                f"Span end {span['end']} is before start {span['start']}",
            )
            
    def check_predicate(predicate: str, path: str) -> None:
        if predicate not in registry.predicates and predicate not in registry.input_aliases:
            add(
                "unknown_predicate",
                path,
                f"Predicate '{predicate}' is not defined in the registry",
                severity="warning"
            )
            
    def check_node_and_mention(
        record: _Record,
        node_field: str,
        mention_field: str,
        article_id: str,
        path: str
    ) -> None:
        node_id = record.get(node_field)
        if node_id is not None:
            resolve("nodes", node_id, f"{path}/{node_field}")
            
        mention_id = record.get(mention_field)
        if mention_id is None:
            return
        mention_path = f"{path}/{mention_field}"
        mention = resolve("mentions", mention_id, mention_path)
        if mention is None:
            return
        
        if mention["span"]["article_id"] != article_id:
            add(
                "document_mismatch",
                mention_path,
                f"Mention '{mention_id}' article ID '{mention['span']['article_id']}' does not match expected article ID '{article_id}'",
            )
            
        if node_id is not None and mention["node_id"] != node_id:
            add(
                "mention_node_mismatch",
                mention_path,
                f"Mention '{mention_id}' node ID '{mention['node_id']}' does not match expected node ID '{node_id}'",
            )
            
    for index, edge in enumerate(records["edges"]):
        path = f"/edges/{index}"
        for field in ("subject_id", "object_id"):
            resolve("nodes", edge[field], f"{path}/{field}")
        check_predicate(edge["predicate"], f"{path}/predicate")
        
        provenance = edge.get("provenance", {})
        for ref_index, article_id in enumerate(provenance.get("article_ids", [])):
            check_article(article_id, f"{path}/provenance/article_ids/{ref_index}")
        for span_index, span in enumerate(provenance.get("evidence", [])):
            check_span(span, f"{path}/provenance/evidence/{span_index}")
            
    for index, mention in enumerate(records["mentions"]):
        path = f"/mentions/{index}"
        resolve("nodes", mention["node_id"], f"{path}/node_id")
        check_span(mention["span"], f"{path}/span")
        
    for collection in ("claims", "utterances"):
        for index, record in enumerate(records[collection]):
            path = f"/{collection}/{index}"
            article_id = record["article_id"]
            check_article(article_id, f"{path}/article_id")
            
            for span_index, span in enumerate(record.get("evidence", [])):
                check_span(span, f"{path}/evidence/{span_index}", expected_article=article_id)
                
            if "attribution" in record:
                check_node_and_mention(
                    record["attribution"],
                    "node_id",
                    "mention_id",
                    article_id,
                    f"{path}/attribution"
                )
                
            if collection == "claims":
                check_predicate(record["predicate"], f"{path}/predicate")
                for endpoint in ("subject", "object"):
                    check_node_and_mention(
                        record,
                        f"{endpoint}_id",
                        f"{endpoint}_mention_id",
                        article_id,
                        path
                    )
                    
                for ref_index, utterance_id in enumerate(record.get("utterance_ids", [])):
                    ref_path = f"{path}/utterance_ids/{ref_index}"
                    utterance = resolve("utterances", utterance_id, ref_path)
                    if utterance is not None and utterance["article_id"] != article_id:
                        add(
                            "document_mismatch",
                            ref_path,
                            f"Utterance '{utterance_id}' article ID '{utterance['article_id']}' does not match claim article ID '{article_id}'",
                        )
                        
    for index, viewpoint in enumerate(records["viewpoints"]):
        path = f"/viewpoints/{index}"
        article_id = viewpoint["article_id"]
        check_article(article_id, f"{path}/article_id")
        
        for ref_index, claim_id in enumerate(viewpoint["claim_ids"]):
            ref_path = f"{path}/claim_ids/{ref_index}"
            claim = resolve("claims", claim_id, ref_path)
            if claim is not None and claim["article_id"] != article_id:
                add(
                    "document_mismatch",
                    ref_path,
                    f"Claim '{claim_id}' article ID '{claim['article_id']}' does not match viewpoint article ID '{article_id}'",
                )
                
    return sorted(issues, key=lambda issue: (issue.path, issue.code, issue.message))
