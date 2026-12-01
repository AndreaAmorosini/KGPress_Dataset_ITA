"""Verification of claims supporting golden graph"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Any, cast
import json

from core.schema_validation import ValidationIssue, validate_schema
from core.temporal import validate_temporal_order, TemporalValue

def _issue(code: str, path: str, message: str) -> ValidationIssue:
    return ValidationIssue(
        code=f"gold.{code}",
        path=path,
        severity="error",
        message=message
    )
    
def _claim_key(ref: dict[str, Any]) -> tuple[str, str]:
    return (
        ref["article_id"],
        ref["claim_id"],
    )
    
def _claim_triple(claim: dict[str, Any], mention_entities: dict[str, str]) -> tuple[str, str, str] | None:
    proposition = claim.get("proposition")
    if proposition is None:
        return None
    
    subject_id = proposition.get("subject_id")
    if subject_id is None and "subject_mention_id" in proposition:
        subject_id = mention_entities.get(proposition["subject_mention_id"])
        
    object_id = proposition.get("object_id")
    if object_id is None and "object_mention_id" in proposition:
        object_id = mention_entities.get(proposition["object_mention_id"])
        
    if subject_id is None or object_id is None:
        return None
    
    return subject_id, proposition["predicate"], object_id

def _time_key(value: TemporalValue | None) -> tuple[object, ...]:
    if value is None:
        return ()
    
    if value["kind"] == "date":
        return ("date", value["value"])
    
    if value["kind"] == "instant":
        return ("instant", datetime.fromisoformat(value["value"]))
    
    if value["granularity"] == "day":
        return ("interval", "day", value["start"], value["end"])
    
    return ("interval", "instant", datetime.fromisoformat(value["start"]), datetime.fromisoformat(value["end"]))

def _validate_graph_integrity(
    gold: dict[str, Any],
    mention_entities: dict[str, dict[str, str]],
    documentary_triples: dict[tuple[str, str], tuple[str, str, str]],
) -> list[ValidationIssue]:
    """Check for declared claims, nodes, edges and duplicate arches"""
    issues: list[ValidationIssue] = []
    scope = gold["scope"]
    article_ids = gold["article_ids"]
    scope_articles = set(article_ids)
    
    if scope["kind"] == "article" and article_ids[0] != scope["id"]:
        issues.append(
            _issue(
                "scope_article_mismatch",
                "/scope/id",
                f"Scope article {scope['id']} does not match first article_id {article_ids[0]}"
            )
        )
        
    node_ids: set[str] = set()
    
    for index, node in enumerate(gold["nodes"]):
        path = f"/nodes/{index}"
        node_id = node["id"]
        
        if node_id in node_ids:
            issues.append(
                _issue(
                    "duplicate_node_id",
                    f"{path}/id",
                    f"Duplicate node id {node_id}"
                )
            )
        
        node_ids.add(node_id)
        
        for ref_index, ref in enumerate(node["support"]):
            ref_path = f"{path}/support/{ref_index}"
            article_id = ref["article_id"]
            if article_id not in scope_articles:
                issues.append(
                    _issue(
                        "node_support_out_of_scope",
                        ref_path,
                        f"Node support article {article_id} is out of scope"
                    )
                )
                continue
            
            if "mention_id" in ref:
                entity_id = mention_entities.get(article_id, {}).get(ref["mention_id"])
                matches = entity_id == node_id
            else:
                triple = documentary_triples.get(_claim_key(ref))
                matches = triple is not None and node_id in (triple[0], triple[2])
                
            if not matches:
                issues.append(
                    _issue(
                        "invalid_node_support",
                        ref_path,
                        f"Node support {ref} does not match node id {node_id}"
                    )
                )
                
    edge_ids: set[str] = set()
    first_edge_by_key: dict[tuple[object, ...], int] = {}
    
    for index, edge in enumerate(gold["core_edges"]):
        path = f"core_edges/{index}"
        edge_id = edge["id"]
        
        if edge_id in edge_ids:
            issues.append(
                _issue(
                    "duplicate_edge_id",
                    f"{path}/id",
                    f"Duplicate edge id {edge_id}"
                )
            )
            
        edge_ids.add(edge_id)
        
        for field in ("subject_id", "object_id"):
            endpoint = edge[field]
            if endpoint not in node_ids:
                issues.append(
                    _issue(
                        "unknown_edge_endpoint",
                        f"{path}/{field}",
                        f"Edge {field} {endpoint} is not a declared node id"
                    )
                )
        
        key = (
            edge["subject_id"],
            edge["predicate"],
            edge["object_id"],
            _time_key(edge.get("valid_time")),
            json.dumps(edge.get("qualifiers", {}), sort_keys=True),
        )
        first_index = first_edge_by_key.get(key)
        if first_index is None:
            first_edge_by_key[key] = index
        else:
            issues.append(
                _issue(
                    "duplicate_core_edge",
                    path,
                    f"Duplicate core edge with same subject, predicate, object, valid_time and qualifiers as edge at index {first_index}"
                )
            )

    return issues
        

def validate_gold_support(payload: object, annotation_bundles: Iterable[object]) -> list[ValidationIssue]:
    """Evaluate the document-level support"""
    
    issues = validate_schema("gold_graph", payload)
    if issues:
        return issues
    
    gold = cast(dict[str, Any], payload)
    scope_articles = set(gold["article_ids"])
    claims: dict[tuple[str, str], dict[str, Any]] = {}
    mention_entities: dict[str, dict[str, str]] = {}
    seen_articles: set[str] = set()
    
    for index, raw_bundle in enumerate(annotation_bundles):
        path = f"/annotation_bundles/{index}"
        bundle_issues = validate_schema("annotations", raw_bundle)
        
        if bundle_issues:
            issues.extend(
                ValidationIssue(
                    code=issue.code,
                    path=f"{path}{issue.path}",
                    severity=issue.severity,
                    message=issue.message,
                )
                for issue in bundle_issues
            )
            continue
        
        bundle = cast(dict[str, Any], raw_bundle)
        article_id = bundle["article_id"]
        if article_id not in scope_articles:
            issues.append(
                _issue(
                    "bundle_out_of_scope",
                    f"{path}/article_id",
                    f"Bundle article_id {article_id} is not in the gold graph scope"
                )
            )
            continue
        
        if article_id in seen_articles:
            issues.append(
                _issue(
                    "duplicate_bundle",
                    f"{path}/article_id",
                    f"Bundle article_id {article_id} has already been seen"
                )
            )
            continue
        
        seen_articles.add(article_id)
        
        if bundle["world_id"] != gold["world_id"]:
            issues.append(
                _issue(
                    "bundle_world_mismatch",
                    f"{path}/world_id",
                    f"Bundle world_id {bundle['world_id']} does not match gold world_id {gold['world_id']}"
                )
            )
            continue
        
        mention_entities[article_id] = {
            mention["id"]: mention["entity_id"]
            for mention in bundle["mentions"]
            if "entity_id" in mention
        }
        
        for claim_index, claim in enumerate(bundle["claims"]):
            key = (article_id, claim["id"])
            if key in claims:
                issues.append(
                    _issue(
                        "duplicate_claim",
                        f"{path}/claims/{claim_index}/id",
                        f"Duplicate Claim {key} for article {article_id!r}"
                    )
                )
                continue
            claims[key] = claim
            
        if issues:
            return sorted(issues, key=lambda issue: (issue.path, issue.code, issue.message))
        
    documentary_triples: dict[tuple[str, str], tuple[str, str, str]] = {}
    
    for index, ref in enumerate(gold["documentary_claims"]):
        path = f"/documentary_claims/{index}"
        key = _claim_key(ref)
        article_id, claim_id = key
        
        if article_id not in scope_articles:
            issues.append(
                _issue(
                    "claim_out_of_scope",
                    path,
                    f"Article {article_id} out of scope"
                )
            )
            continue
        
        claim = claims.get(key)
        if claim is None:
            issues.append(
                _issue(
                    "unknown_claim",
                    path,
                    f"Claim not found: {key!r}"
                )
            )
            continue
        
        triple = _claim_triple(claim, mention_entities[article_id])
        if claim["textual_support"] != "verified" or triple is None:
            issues.append(
                _issue(
                    "ineligible_documentary_claim",
                    path,
                    f"Claim {key!r} is not eligible for documentary support"
                )
            )
            continue
        
        documentary_triples[key] = triple
            
        documentary_refs = {_claim_key(ref) for ref in gold["documentary_claims"]}
        
        for index, edge in enumerate(gold["core_edges"]):
            path = f"/core_edges/{index}"
            edge_triple = (edge["subject_id"], edge["predicate"], edge["object_id"])
            edge_time = edge.get("valid_time")
            time_issues = (
                validate_temporal_order(edge_time, path=f"{path}/valid_time")
                if edge_time is not None else []
            )
            issues.extend(time_issues)
            
            for ref_index, ref in enumerate(edge["support"]):
                ref_path = f"{path}/support/{ref_index}"
                key = _claim_key(ref)
                
                if key not in documentary_refs:
                    issues.append(
                        _issue(
                            "support_not_documentary",
                            ref_path,
                            f"Support claim {key!r} is not listed in documentary_claims"
                        )
                    )
                    continue
                
                triple = documentary_triples.get(key)
                if triple is None:
                    continue
                
                claim = claims[key]
                if (
                    claim["modality"] != "asserted" or claim["world_status"] != "entailed"
                    or (claim["origin"] == "emergent" and claim["emergent_status"] != "compatible")
                ):
                    issues.append(
                        _issue(
                            "ineligible_core_claim",
                            ref_path,
                            "Claim not eligible as support for a positive fact"
                        )
                    )
                    continue
                
                if (
                    triple != edge_triple or claim["proposition"].get("qualifiers", {}) != edge.get("qualifiers", {})
                    or (not time_issues and _time_key(claim.get("valid_time")) != _time_key(edge_time))
                ):
                    issues.append(
                        _issue(
                            "support_edge_mismatch",
                            ref_path,
                            f"Claim {key!r} does not match core edge (claim: {triple}, {claim.get('valid_time')}, {claim['proposition'].get('qualifiers', {})}; edge: {edge_triple}, {edge_time}, {edge.get('qualifiers', {})})"
                        )
                    )
                    
    issues.extend(_validate_graph_integrity(gold, mention_entities, documentary_triples))
                    
    return sorted(issues, key=lambda issue: (issue.path, issue.code, issue.message))