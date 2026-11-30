"""Test offline del contratto strutturale e semantico del World Graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.ontology import OntologyProfile, load_ontology
from core.predicates import PredicateRegistry, load_predicate_registry
from core.schema_validation import ValidationIssue, validate_schema
from core.world_validation import validate_world

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="module")
def profiles() -> tuple[OntologyProfile, PredicateRegistry]:
    ontology = load_ontology(CONFIG_DIR / "ontology.json")
    registry = load_predicate_registry(CONFIG_DIR / "predicate_registry.json", ontology)
    return ontology, registry


@pytest.fixture
def world(
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> dict[str, Any]:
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
            {
                "id": "EVT_001",
                "type": "Event",
                "name": "Approvazione del progetto",
                "event_type": "Decision",
            },
            {
                "id": "EVT_002",
                "type": "Event",
                "name": "Annuncio del progetto",
                "event_type": "Announcement",
            },
            {"id": "PER_001", "type": "Person", "name": "Livia Neraldi"},
        ],
        "facts": [
            {
                "id": "FCT_001",
                "subject_id": "ORG_001",
                "predicate": "MANAGES",
                "object_id": "PRJ_001",
            },
            {
                "id": "FCT_002",
                "subject_id": "EVT_001",
                "predicate": "PRECEDES",
                "object_id": "EVT_002",
            },
            {
                "id": "FCT_003",
                "subject_id": "PER_001",
                "predicate": "PARTICIPATES_IN",
                "object_id": "EVT_002",
                "qualifiers": {"participant_role": "speaker"},
            },
        ],
    }


def issue_locations(issues: list[ValidationIssue]) -> list[tuple[str, str]]:
    return [(issue.code, issue.path) for issue in issues]


def test_accepts_valid_world_with_homonyms(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    person = world["entities"][4]
    world["entities"].append({**person, "id": "PER_002"})

    assert validate_world(world, *profiles) == []


def test_rejects_structurally_invalid_world(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    del world["facts"][0]["object_id"]

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [("schema.required", "/facts/0")]


def test_rejects_incompatible_registry_version(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    world["predicate_registry_version"] = "999.0.0"

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [
        ("world.version_mismatch", "/predicate_registry_version")
    ]


def test_rejects_duplicate_entity_and_fact_ids(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    world["entities"].append(dict(world["entities"][0]))
    world["facts"].append(dict(world["facts"][0]))

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [
        ("world.duplicate_entity_id", "/entities/5/id"),
        ("world.duplicate_fact_id", "/facts/3/id"),
    ]


def test_rejects_missing_endpoint(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    world["facts"][0]["object_id"] = "PRJ_999"

    assert validate_schema("world", world) == []
    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [
        ("world.unknown_endpoint", "/facts/0/object_id")
    ]


@pytest.mark.parametrize(
    ("field", "entity_id", "code"),
    [
        ("subject_id", "PRJ_001", "world.domain_violation"),
        ("object_id", "ORG_001", "world.range_violation"),
    ],
    ids=["domain", "range"],
)
def test_rejects_endpoint_of_wrong_type(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
    field: str,
    entity_id: str,
    code: str,
) -> None:
    world["facts"][0][field] = entity_id

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [(code, f"/facts/0/{field}")]


def test_rejects_role_incompatible_with_subject(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    # Una Organization può partecipare all'evento, ma il ruolo speaker
    # è riservato a Person.
    world["facts"][2]["subject_id"] = "ORG_001"

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [
        ("world.invalid_role_subject_type", "/facts/2/qualifiers/participant_role")
    ]


def test_accepts_missing_optional_role(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    del world["facts"][2]["qualifiers"]

    assert validate_world(world, *profiles) == []


def test_rejects_inverse_in_persisted_world(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    world["facts"][1].update(
        subject_id="EVT_002",
        predicate="FOLLOWS",
        object_id="EVT_001",
    )

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [
        ("world.noncanonical_predicate", "/facts/1/predicate")
    ]


def test_rejects_reversed_interval(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    world["facts"][0]["valid_time"] = {
        "kind": "interval",
        "granularity": "day",
        "start": "2031-05-15",
        "end": "2031-05-14",
    }

    assert validate_schema("world", world) == []
    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [
        ("time.invalid_interval_order", "/facts/0/valid_time/end")
    ]


@pytest.mark.parametrize(
    ("second_date", "expected"),
    [
        ("2031-05-15", []),
        ("2031-05-14", [("world.invalid_event_order", "/facts/1/predicate")]),
        ("2031-05-13", [("world.invalid_event_order", "/facts/1/predicate")]),
    ],
    ids=["ordered", "same-day", "reversed"],
)
def test_checks_strict_event_order(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
    second_date: str,
    expected: list[tuple[str, str]],
) -> None:
    world["entities"][2]["occurrence_time"] = {
        "kind": "date",
        "value": "2031-05-14",
    }
    world["entities"][3]["occurrence_time"] = {
        "kind": "date",
        "value": second_date,
    }

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == expected


def test_rejects_precedence_cycle_without_dates(
    world: dict[str, Any],
    profiles: tuple[OntologyProfile, PredicateRegistry],
) -> None:
    world["facts"].append(
        {
            "id": "FCT_004",
            "subject_id": "EVT_002",
            "predicate": "PRECEDES",
            "object_id": "EVT_001",
        }
    )

    issues = validate_world(world, *profiles)

    assert issue_locations(issues) == [("world.predicate_cycle", "/facts")]