"""Test offline delle invarianti e della provenance del Gold Graph."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from core.gold_validation import validate_gold_support

JsonObject = dict[str, Any]
GoldCase = tuple[JsonObject, list[JsonObject]]


@pytest.fixture
def gold_case() -> GoldCase:
    triple = {
        "subject_id": "ORG_001",
        "predicate": "MANAGES",
        "object_id": "PRJ_001",
    }
    article_ids = ["ART_001", "ART_002"]
    refs = [
        {"article_id": article_id, "claim_id": "CLM_001"}
        for article_id in article_ids
    ]
    quote = "Il consorzio gestisce il progetto."
    bundles = [
        {
            "schema_version": "1.0.0",
            "world_id": "WORLD_001",
            "article_id": article_id,
            "mentions": [],
            "claims": [
                {
                    "id": "CLM_001",
                    "article_id": article_id,
                    "proposition": dict(triple),
                    "modality": "asserted",
                    "textual_support": "verified",
                    "world_status": "entailed",
                    "origin": "assigned",
                    "evidence": [
                        {
                            "article_id": article_id,
                            "field": "body",
                            "start": 0,
                            "end": len(quote),
                            "quote": quote,
                        }
                    ],
                }
            ],
        }
        for article_id in article_ids
    ]
    gold = {
        "schema_version": "1.0.0",
        "world_id": "WORLD_001",
        "ontology_version": "1.0.0",
        "predicate_registry_version": "1.0.0",
        "projection_version": "1.0.0",
        "scope": {"kind": "scenario", "id": "SCN_001"},
        "article_ids": article_ids,
        "documentary_claims": list(refs),
        "nodes": [
            {"id": "ORG_001", "type": "Organization", "support": list(refs)},
            {"id": "PRJ_001", "type": "Project", "support": list(refs)},
        ],
        "core_edges": [{"id": "EDGE_001", **triple, "support": list(refs)}],
    }
    return gold, bundles


def locations(
    gold: JsonObject,
    bundles: list[JsonObject],
) -> list[tuple[str, str]]:
    return [
        (issue.code, issue.path)
        for issue in validate_gold_support(gold, bundles)
    ]


def test_accepts_two_articles_reusing_the_same_claim_id(gold_case: GoldCase) -> None:
    gold, bundles = gold_case

    assert locations(gold, bundles) == []
    assert locations(gold, list(reversed(bundles))) == []


@pytest.mark.parametrize("modality", ["negated", "hedged"])
def test_accepts_qualified_claim_in_documentary_view_only(
    gold_case: GoldCase,
    modality: str,
) -> None:
    gold, bundles = gold_case
    claim = bundles[1]["claims"][0]
    quote = {
        "negated": "Il consorzio non gestisce il progetto.",
        "hedged": "Il consorzio potrebbe gestire il progetto.",
    }[modality]
    claim.update(
        modality=modality,
        world_status="contradicted" if modality == "negated" else "unknown",
    )
    claim["evidence"][0].update(quote=quote, end=len(quote))

    # Il risultato non deve dipendere dall'ordine della vista documentale.
    gold["documentary_claims"].reverse()
    assert locations(gold, bundles) == [
        ("gold.ineligible_core_claim", "/core_edges/0/support/1"),
    ]

    gold["core_edges"][0]["support"].pop()
    assert locations(gold, bundles) == []


def test_rejects_core_support_when_documentary_view_is_empty(
    gold_case: GoldCase,
) -> None:
    gold, bundles = gold_case
    gold["documentary_claims"] = []
    for index, node in enumerate(gold["nodes"]):
        mention_id = f"MEN_{index}"
        mention = {
            "id": mention_id,
            "entity_id": node["id"],
            "span": {
                "article_id": "ART_001",
                "field": "body",
                "start": 3 if index == 0 else 24,
                "end": 12 if index == 0 else 32,
                "quote": "consorzio" if index == 0 else "progetto",
            },
        }
        bundles[0]["mentions"].append(mention)
        node["support"] = [{"article_id": "ART_001", "mention_id": mention_id}]

    assert locations(gold, bundles) == [
        ("gold.support_not_documentary", "/core_edges/0/support/0"),
        ("gold.support_not_documentary", "/core_edges/0/support/1"),
    ]


@pytest.mark.parametrize(
    ("edge_time", "expected"),
    [
        ({"kind": "instant", "value": "2031-05-14T09:00:00Z"}, []),
        (
            {"kind": "instant", "value": "2031-05-14T09:30:00Z"},
            [
                ("gold.support_edge_mismatch", "/core_edges/0/support/0"),
                ("gold.support_edge_mismatch", "/core_edges/0/support/1"),
            ],
        ),
        (
            {"kind": "date", "value": "2031-05-14"},
            [
                ("gold.support_edge_mismatch", "/core_edges/0/support/0"),
                ("gold.support_edge_mismatch", "/core_edges/0/support/1"),
            ],
        ),
    ],
    ids=["same-instant", "different-instant", "different-granularity"],
)
def test_compares_claim_and_edge_time(
    gold_case: GoldCase,
    edge_time: JsonObject,
    expected: list[tuple[str, str]],
) -> None:
    gold, bundles = gold_case
    for bundle in bundles:
        bundle["claims"][0]["valid_time"] = {
            "kind": "instant",
            "value": "2031-05-14T11:00:00+02:00",
        }
    gold["core_edges"][0]["valid_time"] = edge_time

    assert locations(gold, bundles) == expected


def test_rejects_duplicate_core_edges_with_equivalent_timestamps(
    gold_case: GoldCase,
) -> None:
    gold, bundles = gold_case
    first_time = {"kind": "instant", "value": "2031-05-14T11:00:00+02:00"}
    for bundle in bundles:
        bundle["claims"][0]["valid_time"] = dict(first_time)

    first = gold["core_edges"][0]
    first["valid_time"] = first_time
    second = deepcopy(first)
    second.update(
        id="EDGE_002",
        valid_time={"kind": "instant", "value": "2031-05-14T09:00:00Z"},
        support=[first["support"][1]],
    )
    first["support"].pop()
    gold["core_edges"].append(second)

    assert locations(gold, bundles) == [
        ("gold.duplicate_core_edge", "/core_edges/1"),
    ]


def test_rejects_missing_edge_endpoint(gold_case: GoldCase) -> None:
    gold, bundles = gold_case
    gold["nodes"].pop()

    assert locations(gold, bundles) == [
        ("gold.unknown_edge_endpoint", "/core_edges/0/object_id"),
    ]


def test_rejects_node_support_from_article_outside_scope(gold_case: GoldCase) -> None:
    gold, bundles = gold_case
    gold["nodes"][0]["support"].append(
        {"article_id": "ART_999", "claim_id": "CLM_001"}
    )

    assert locations(gold, bundles) == [
        ("gold.node_support_out_of_scope", "/nodes/0/support/2"),
    ]


def test_reports_invalid_bundle_before_resolving_its_claims(gold_case: GoldCase) -> None:
    gold, bundles = gold_case
    del bundles[1]["claims"]

    assert locations(gold, bundles) == [
        ("schema.required", "/annotation_bundles/1"),
    ]