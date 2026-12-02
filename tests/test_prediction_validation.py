"""Test offline del contratto dei grafi predetti."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from core.ontology import load_ontology
from core.predicates import PredicateRegistry, load_predicate_registry
from core.prediction_validation import validate_prediction
from core.schema_validation import ValidationIssue

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
JsonObject = dict[str, Any]


@pytest.fixture(scope="module")
def registry() -> PredicateRegistry:
    ontology = load_ontology(CONFIG_DIR / "ontology.json")
    return load_predicate_registry(CONFIG_DIR / "predicate_registry.json", ontology)


@pytest.fixture
def prediction() -> JsonObject:
    return {
        "schema_version": "1.0.0",
        "scope": {"kind": "article", "id": "ART_001"},
        "nodes": [
            {"id": "n1", "label": "Consorzio di Selvaria"},
            {"id": "n2", "label": "Progetto Filo Verde"},
        ],
        "edges": [
            {
                "id": "e1",
                "subject_id": "n1",
                "predicate": "MANAGES",
                "object_id": "n2",
            }
        ],
    }


def span(article_id: str = "ART_001") -> JsonObject:
    quote = "Il consorzio"
    return {
        "article_id": article_id,
        "field": "body",
        "start": 0,
        "end": len(quote),
        "quote": quote,
    }


@pytest.fixture
def enriched_prediction(prediction: JsonObject) -> JsonObject:
    prediction.update(
        scope={"kind": "scenario", "id": "SCN_001"},
        article_ids=["ART_001", "ART_002"],
        mentions=[{"id": "m1", "node_id": "n1", "span": span()}],
        claims=[
            {
                "id": "c1",
                "article_id": "ART_001",
                "subject_id": "n1",
                "subject_mention_id": "m1",
                "predicate": "MANAGES",
                "object_id": "n2",
                "utterance_ids": ["u1"],
            }
        ],
        utterances=[{"id": "u1", "article_id": "ART_001"}],
        viewpoints=[{"id": "v1", "article_id": "ART_001", "claim_ids": ["c1"]}],
    )
    return prediction


def diagnostics(issues: list[ValidationIssue]) -> list[tuple[str, str, str]]:
    return [(issue.code, issue.path, issue.severity) for issue in issues]


@pytest.mark.parametrize("include_mentions", [False, True], ids=["absent", "empty"])
def test_accepts_minimal_graph(
    prediction: JsonObject,
    registry: PredicateRegistry,
    include_mentions: bool,
) -> None:
    if include_mentions:
        prediction["mentions"] = []

    assert validate_prediction(prediction, registry) == []


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        (
            "si occupa di",
            [("prediction.unknown_predicate", "/edges/0/predicate", "warning")],
        ),
        ("FOLLOWS", []),
    ],
    ids=["unknown", "registered-inverse"],
)
def test_preserves_predicate_without_rewriting_input(
    prediction: JsonObject,
    registry: PredicateRegistry,
    predicate: str,
    expected: list[tuple[str, str, str]],
) -> None:
    prediction["edges"][0]["predicate"] = predicate
    original = deepcopy(prediction)

    issues = validate_prediction(prediction, registry)

    assert diagnostics(issues) == expected
    assert prediction == original


def test_rejects_dangling_edge_endpoint(
    prediction: JsonObject,
    registry: PredicateRegistry,
) -> None:
    prediction["edges"][0]["object_id"] = "n999"

    issues = validate_prediction(prediction, registry)

    assert diagnostics(issues) == [
        ("prediction.unknown_reference", "/edges/0/object_id", "error"),
    ]


def test_rejects_duplicate_node_and_ambiguous_endpoint(
    prediction: JsonObject,
    registry: PredicateRegistry,
) -> None:
    prediction["nodes"].append({"id": "n2", "label": "Altro progetto"})

    issues = validate_prediction(prediction, registry)

    assert diagnostics(issues) == [
        ("prediction.ambiguous_reference", "/edges/0/object_id", "error"),
        ("prediction.duplicate_id", "/nodes/2/id", "error"),
    ]


def test_rejects_provenance_article_outside_scope(
    prediction: JsonObject,
    registry: PredicateRegistry,
) -> None:
    prediction["edges"][0]["provenance"] = {"article_ids": ["ART_999"]}

    issues = validate_prediction(prediction, registry)

    assert diagnostics(issues) == [
        (
            "prediction.article_out_of_scope",
            "/edges/0/provenance/article_ids/0",
            "error",
        ),
    ]


def test_rejects_zero_width_evidence_span(
    prediction: JsonObject,
    registry: PredicateRegistry,
) -> None:
    # Entrambi gli offset passano lo schema; è il loro rapporto a essere invalido.
    empty_span = {**span(), "start": 1, "end": 1}
    prediction["edges"][0]["provenance"] = {"evidence": [empty_span]}

    issues = validate_prediction(prediction, registry)

    assert diagnostics(issues) == [
        ("prediction.invalid_span_bounds", "/edges/0/provenance/evidence/0", "error"),
    ]


def test_accepts_consistent_document_references(
    enriched_prediction: JsonObject,
    registry: PredicateRegistry,
) -> None:
    assert validate_prediction(enriched_prediction, registry) == []


def test_rejects_mention_linked_to_different_node_than_claim(
    enriched_prediction: JsonObject,
    registry: PredicateRegistry,
) -> None:
    enriched_prediction["mentions"][0]["node_id"] = "n2"

    issues = validate_prediction(enriched_prediction, registry)

    assert diagnostics(issues) == [
        ("prediction.mention_node_mismatch", "/claims/0/subject_mention_id", "error"),
    ]


def test_rejects_utterance_from_another_article_in_same_scope(
    enriched_prediction: JsonObject,
    registry: PredicateRegistry,
) -> None:
    # ART_002 è nello scenario, ma il claim appartiene ad ART_001.
    enriched_prediction["utterances"][0]["article_id"] = "ART_002"

    issues = validate_prediction(enriched_prediction, registry)

    assert diagnostics(issues) == [
        ("prediction.document_mismatch", "/claims/0/utterance_ids/0", "error"),
    ]