from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.annotation_validation import validate_annotations
from core.annotation_world_validation import validate_annotations_against_world
from core.ontology import OntologyProfile, load_ontology
from core.predicates import PredicateRegistry, load_predicate_registry
from core.schema_validation import ValidationIssue

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture
def article() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "article_id": "ART_001",
        "language": "it",
        "title": "Il progetto di Selvaria",
        "body": "A Selvaria, la città smentisce: «Il consorzio non gestisce il progetto».",
        "published_on": "2031-05-14",
        "scenario_id": "SCN_001",
        "thematic_cluster": "institutional",
        "style": "local_daily",
        "generation_run_id": "RUN_FIXTURE_001",
    }


@pytest.fixture
def bundle(article: dict[str, Any]) -> dict[str, Any]:
    body = article["body"]

    def span(quote: str) -> dict[str, Any]:
        start = body.index(quote)
        return {
            "article_id": article["article_id"],
            "field": "body",
            "start": start,
            "end": start + len(quote),
            "quote": quote,
        }

    statement = "Il consorzio non gestisce il progetto"
    return {
        "schema_version": "1.0.0",
        "article_id": article["article_id"],
        "world_id": "WORLD_001",
        "mentions": [
            {
                "id": "MEN_001",
                "entity_id": "ORG_001",
                "span": span("Il consorzio"),
            }
        ],
        "claims": [
            {
                "id": "CLM_001",
                "article_id": article["article_id"],
                "proposition": {
                    "subject_id": "ORG_001",
                    "subject_mention_id": "MEN_001",
                    "predicate": "MANAGES",
                    "object_id": "PRJ_001",
                },
                "modality": "negated",
                "textual_support": "verified",
                "world_status": "contradicted",
                "origin": "assigned",
                "world_fact_id": "FCT_001",
                "evidence": [span(statement)],
                "utterance_ids": ["UTT_001"],
            }
        ],
        "utterances": [
            {"id": "UTT_001", "kind": "direct", "evidence": [span(statement)]}
        ],
        "viewpoints": [{"id": "VPT_001", "claim_ids": ["CLM_001"]}],
    }


@pytest.fixture(scope="module")
def profiles() -> tuple[OntologyProfile, PredicateRegistry]:
    ontology = load_ontology(CONFIG_DIR / "ontology.json")
    registry = load_predicate_registry(CONFIG_DIR / "predicate_registry.json", ontology)
    return ontology, registry


@pytest.fixture
def world(profiles: tuple[OntologyProfile, PredicateRegistry]) -> dict[str, Any]:
    ontology, registry = profiles
    return {
        "schema_version": "1.0.0",
        "world_id": "WORLD_001",
        "ontology_version": ontology.ontology_version,
        "predicate_registry_version": registry.registry_version,
        "seed": 42,
        "entities": [
            {"id": "ORG_001", "type": "Organization", "name": "Consorzio di Selvaria"},
            {"id": "PRJ_001", "type": "Project", "name": "Filo Verde"},
        ],
        "facts": [
            {
                "id": "FCT_001",
                "subject_id": "ORG_001",
                "predicate": "MANAGES",
                "object_id": "PRJ_001",
            }
        ],
    }


def issue_locations(issues: list[ValidationIssue]) -> list[tuple[str, str]]:
    return [(issue.code, issue.path) for issue in issues]


def test_accepts_utterance_evidence_after_accented_text(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    assert validate_annotations(bundle, article) == []


def test_rejects_quote_that_differs_from_article(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    bundle["claims"][0]["evidence"][0]["quote"] = "Il consorzio gestisce il progetto"

    issues = validate_annotations(bundle, article)

    assert issue_locations(issues) == [
        ("annotations.quote_mismatch", "/claims/0/evidence/0/quote")
    ]


def test_rejects_end_beyond_article_even_when_slice_matches(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    body = article["body"]
    span = bundle["mentions"][0]["span"]
    span.update(end=len(body) + 1, quote=body[span["start"]:])

    issues = validate_annotations(bundle, article)

    assert issue_locations(issues) == [
        ("annotations.invalid_span_bounds", "/mentions/0/span")
    ]


def test_rejects_span_in_missing_subtitle(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    bundle["mentions"][0]["span"]["field"] = "subtitle"

    issues = validate_annotations(bundle, article)

    assert issue_locations(issues) == [
        ("annotations.missing_text_field", "/mentions/0/span/field")
    ]


def test_rejects_bundle_for_another_article(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    bundle["article_id"] = "ART_999"

    issues = validate_annotations(bundle, article)

    assert issue_locations(issues) == [
        ("annotations.article_mismatch", "/article_id")
    ]


def test_rejects_duplicate_mention_and_ambiguous_reference(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    bundle["mentions"].append(dict(bundle["mentions"][0]))

    issues = validate_annotations(bundle, article)

    assert issue_locations(issues) == [
        ("annotations.ambiguous_reference", "/claims/0/proposition/subject_mention_id"),
        ("annotations.duplicate_id", "/mentions/1/id"),
    ]


def test_rejects_conflicting_mention_entity(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    bundle["claims"][0]["proposition"]["subject_id"] = "ORG_002"

    issues = validate_annotations(bundle, article)

    assert issue_locations(issues) == [
        ("annotations.mention_entity_mismatch", "/claims/0/proposition/subject_mention_id")
    ]


def test_rejects_dangling_utterance_and_viewpoint_references(
    bundle: dict[str, Any],
    article: dict[str, Any],
) -> None:
    del bundle["utterances"]
    bundle["viewpoints"][0]["claim_ids"] = ["CLM_999"]

    issues = validate_annotations(bundle, article)

    assert issue_locations(issues) == [
        ("annotations.unknown_reference", "/claims/0/utterance_ids/0"),
        ("annotations.unknown_reference", "/viewpoints/0/claim_ids/0"),
    ]


def test_accepts_textually_supported_negation_contradicted_by_world(
    bundle: dict[str, Any],
    article: dict[str, Any],
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    assert validate_annotations_against_world(bundle, article, world, *profiles) == []


def test_rejects_unknown_world_fact(
    bundle: dict[str, Any],
    article: dict[str, Any],
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    bundle["claims"][0]["world_fact_id"] = "FCT_999"

    issues = validate_annotations_against_world(bundle, article, world, *profiles)

    assert issue_locations(issues) == [
        ("annotations.unknown_world_fact", "/claims/0/world_fact_id")
    ]


@pytest.mark.parametrize(
    ("object_id", "code"),
    [
        ("PRJ_999", "annotations.unknown_entity"),
        ("ORG_001", "annotations.range_violation"),
    ],
    ids=["unknown-entity", "wrong-type"],
)
def test_rejects_invalid_canonical_object(
    bundle: dict[str, Any],
    article: dict[str, Any],
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
    object_id: str,
    code: str,
) -> None:
    bundle["claims"][0]["proposition"]["object_id"] = object_id

    issues = validate_annotations_against_world(bundle, article, world, *profiles)

    assert issue_locations(issues) == [(code, "/claims/0/proposition/object_id")]