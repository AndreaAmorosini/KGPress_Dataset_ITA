"""Verification between annotations, synth world and local registries"""

from __future__ import annotations

from typing import Any, cast

from core.annotation_validation import validate_annotations
from core.ontology import OntologyProfile
from core.predicates import PredicateRegistry
from core.schema_validation import ValidationIssue
from core.temporal import validate_temporal_order
from core.world_validation import validate_world

def validate_annotations_against_world(
    payload: object,
    article: object,
    world: object,
    ontology: OntologyProfile,
    registry: PredicateRegistry
) -> list[ValidationIssue]:
    """check for canonical references of an already anchored bundle"""

    issues = validate_annotations(payload, article)
    if issues:
        return issues

    world_issues = validate_world(world, ontology, registry)
    if world_issues:
        return [
            ValidationIssue(
                code=issue.code,
                path=f"/world{issue.path}",
                severity=issue.severity,
                message=issue.message
            ) 
            for issue in world_issues
        ]
        
    bundle = cast(dict[str, Any], payload)
    world_data = cast(dict[str, Any], world)
    
    def add(code: str, path: str, message: str) -> None:
        issues.append(
            ValidationIssue(
                code=f"annotations.{code}",
                path=path,
                severity="error",
                message=message
            )
        )
        
    if bundle["world_id"] != world_data["world_id"]:
        add(
            "world_mismatch",
            "/world_id",
            f"Bundle world_id {bundle['world_id']} does not match world world_id {world_data['world_id']}"
        )
        return issues
    
    entity_types: dict[str, str] = {
        entity["id"]: entity["type"] for entity in world_data["entities"]
    }
    fact_ids: set[str] = {fact["id"] for fact in world_data["facts"]}
    mention_entities: dict[str, str] = {}
    
    def check_entity(entity_id: str, path: str) -> str | None:
        entity_type = entity_types.get(entity_id)
        if entity_type is None:
            add("unknown_entity", path, f"Entity {entity_id!r} is not defined in the world")
        return entity_type
    
    for index, mention in enumerate(bundle["mentions"]):
        if "entity_id" in mention:
            entity_id = mention["entity_id"]
            mention_entities[mention["id"]] = entity_id
            check_entity(entity_id, f"/mentions/{index}/entity_id")
            
    def check_attribution(record: dict[str, Any], path: str) -> None:
        attribution = record.get("attribution", {})
        if "entity_id" in attribution:
            check_entity(attribution["entity_id"], f"{path}/attribution/entity_id")
            
    def check_proposition(proposition: dict[str, Any], has_valid_time: bool, claim_path: str) -> None:
        path = f"{claim_path}/proposition"
        predicate = proposition.get("predicate")
        definition = registry.predicates.get(predicate)
        
        if definition is None:
            code = (
                "noncanonical_predicate" if predicate in registry.input_aliases else "unknown_predicate"
            )
            add(code, f"{path}/predicate", f"Predicate {predicate!r} is not defined in the registry")
        elif has_valid_time and definition.temporal_policy == "forbidden":
            add(
                "forbidden_valid_time",
                f"{claim_path}/valid_time",
                f"Predicate {predicate!r} does not allow valid_time"
            )
            
        endpoint_types: dict[str, str | None] = {}
        for endpoint in ("subject", "object"):
            id_field = f"{endpoint}_id"
            entity_id = proposition.get(id_field)
            if entity_id is not None:
                endpoint_types[endpoint] = check_entity(entity_id, f"{path}/{id_field}")
            else:
                
                mention_entity = mention_entities.get(proposition.get(f"{endpoint}_mention_id", ""))
                endpoint_types[endpoint] = (
                    entity_types.get(mention_entity) if mention_entity is not None else None
                )
                
            if definition is None:
                return
            
        for endpoint, allowed, code in (
            ("subject", definition.domain, "domain_violation"),
            ("object", definition.range, "range_violation")
        ):
            entity_type = endpoint_types[endpoint]
            if entity_type is not None and entity_type not in allowed:
                field = f"{endpoint}_id"
                if field not in proposition:
                    field = f"{endpoint}_mention_id"
                
                add(
                    code,
                    f"{path}/{field}",
                    f"Entity type {entity_type!r} is not allowed for {endpoint} of predicate {predicate!r} (allowed: {allowed})"
                )
                    
        for name, value in proposition.get("qualifiers", {}).items():
            segment = name.replace("~", "~0").replace("/", "~1")
            qualifier_path = f"{path}/qualifiers/{segment}"
            if name != "participant_role" or definition.participant_role_required is None:
                add("unexpected_qualifier", qualifier_path, f"Qualifier {name!r} is not allowed for predicate {predicate!r}")
                continue
            
            role = ontology.participant_roles.get(value) if isinstance(value, str) else None
            subject_type = endpoint_types["subject"]
            if role is None:
                add("unknown_participant_role", qualifier_path, f"Participant role {value!r} is not defined in the ontology")
            elif subject_type is not None and subject_type not in role.allowed_entity_types:
                add(
                    "invalid_role_subject_type",
                    qualifier_path,
                    f"Participant role {value!r} is not allowed for subject entity type {subject_type!r} (allowed: {role.allowed_entity_types})"
                )
                
    
    for index, claim in enumerate(bundle["claims"]):
        path = f"/claims/{index}"
        check_attribution(claim, path)
        
        world_fact_id = claim.get("world_fact_id")
        if world_fact_id is not None and world_fact_id not in fact_ids:
            add(
                "unknown_world_fact",
                f"{path}/world_fact_id",
                f"World fact {world_fact_id!r} is not found in the list of valid facts"
            )
            
        valid_time = claim.get("valid_time")
        if valid_time is not None:
            issues.extend(validate_temporal_order(valid_time, path=f"{path}/valid_time"))
            
        proposition = claim.get("proposition")
        if proposition is not None:
            check_proposition(proposition, valid_time is not None, path)
            
        for tag_index, tag in enumerate(claim.get("diagnostic_tags", [])):
            if tag not in ontology.diagnostic_tags:
                add(
                    "unknown_diagnostic_tag",
                    f"{path}/diagnostic_tags/{tag_index}",
                    f"Diagnostic tag {tag!r} is not defined in the ontology"
                )
                
    for index, utterance in enumerate(bundle.get("utterances", [])):
        check_attribution(utterance, f"/utterances/{index}")
        
    return sorted(issues, key=lambda issue: (issue.path, issue.code, issue.message))

