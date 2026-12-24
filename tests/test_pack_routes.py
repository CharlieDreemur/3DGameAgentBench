"""Only explicit declarations can make evidence channels interchangeable."""
import pytest

from scripts import pack_reader as prepare


def test_a_serialised_key_name_is_not_an_authorial_sentence():
    note = '{"evidence_any_of": [["image"], ["geometry"]]}'
    assert prepare.ALTERNATIVE_EVIDENCE_MARKER.search(note) is None


@pytest.mark.parametrize("sentence", [
    "either channel is enough",
    "Either source is enough for this check",
    "任一通道即可",
    "任一证据即可",
])
def test_an_author_sentence_is_recognised(sentence):
    assert prepare.ALTERNATIVE_EVIDENCE_MARKER.search(sentence)


def test_a_structured_declaration_is_expanded_with_requirements():
    routes = prepare._declared_alternative_routes(
        {"atom_id": "A1", "evidence_any_of": [["image"], ["geometry"]]})
    assert [route[0]["kind"] for route in routes] == ["image", "geometry"]
    assert all(route[0]["requirement"] for route in routes)


def test_no_declaration_means_no_alternative_routes():
    assert prepare._declared_alternative_routes({"atom_id": "A1"}) == []


@pytest.mark.parametrize("declared", ["image", {}, [], [[]], ["image"], [["nosuchkind"]]])
def test_a_malformed_declaration_is_refused_loudly_not_coerced(declared):
    """A silent truthiness read is exactly what let a key name act as a sentence."""
    with pytest.raises(ValueError):
        prepare._declared_alternative_routes({"atom_id": "A1", "evidence_any_of": declared})
