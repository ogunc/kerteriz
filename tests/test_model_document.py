"""The model as a document for the web app's form: model_to_document, model_from_document."""

from pathlib import Path

import pytest
import yaml

from kerteriz import Model, commands

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "examples" / "project_cost"


def to_document(content, **kwargs):
    return commands.execute("model_to_document", content=content, **kwargs)


def from_document(document, **kwargs):
    return commands.execute("model_from_document", document=document, **kwargs)


def validate_answer(content, base_dir=None):
    """What validate gives for ``content``, as the form's validation status holds it."""
    try:
        document = commands.execute("validate", content=content, base_dir=base_dir)
    except Exception as exc:
        _, kind, message = commands.classify(exc)
        return {"valid": False, "error": {"type": kind, "message": message}}
    return {"valid": True, **{k: document[k] for k in ("kind", "name", "counts")}}


def test_round_trip_of_an_example():
    text = (PROJECT / "model.yaml").read_text(encoding="utf-8")
    document = to_document(text, base_dir=str(PROJECT))
    assert document["command"] == "model_to_document"
    assert document["has_comments"] is True
    assert document["document"] == yaml.safe_load(text)
    assert document["validation"] == validate_answer(text, str(PROJECT))
    assert document["validation"]["valid"] is True

    back = from_document(document["document"], base_dir=str(PROJECT))
    assert yaml.safe_load(back["content"]) == document["document"]
    assert "#" not in back["content"]
    assert back["validation"] == document["validation"]
    written = Model.from_dict(yaml.safe_load(back["content"]), base_dir=PROJECT)
    assert written.to_dict() == Model.from_yaml(PROJECT / "model.yaml").to_dict()


def test_text_is_written_as_the_model_writes_it():
    document = {
        "name": "sum",
        "inputs": {"a": {"type": "pert", "low": 1, "mode": 2, "high": 4}, "b": 3},
        "outputs": {"total": "a + b"},
    }
    content = from_document(document)["content"]
    assert content == Model.from_dict(document).to_yaml()
    assert list(yaml.safe_load(content)) == ["name", "inputs", "outputs"]


def test_invalid_model_keeps_its_document_and_gets_validates_error():
    text = "name: m\ninputs:\n  a: 1\noutputs:\n  y: a + nope\n"
    document = to_document(text)
    assert document["document"]["outputs"] == {"y": "a + nope"}
    assert document["validation"]["valid"] is False
    assert document["validation"] == validate_answer(text)
    assert "nope" in document["validation"]["error"]["message"]

    back = from_document(document["document"])
    assert yaml.safe_load(back["content"]) == document["document"]
    assert back["validation"] == validate_answer(back["content"])
    assert back["validation"]["error"]["type"] == "ModelError"


def test_unknown_distribution_type_is_a_validation_error_not_a_failure():
    back = from_document({"name": "m", "inputs": {"a": {"type": "nope"}}, "outputs": {"y": "a"}})
    assert back["validation"]["valid"] is False
    assert "nope" in back["validation"]["error"]["message"]


def test_empty_text_is_an_empty_model():
    document = to_document("")
    assert document["document"] == {}
    assert document["has_comments"] is False
    assert document["validation"]["valid"] is False
    assert from_document({})["content"] == "{}\n"


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("name: m\ninputs: [1\n", "YAMLError"),
        ("name: m\nname: n\n", "ModelError"),
        ("- 1\n- 2\n", "UnknownKind"),
        ("tree: {}\n", "WrongKind"),
    ],
)
def test_text_the_form_cannot_show_is_an_error(text, kind):
    with pytest.raises(commands.CommandError) as caught:
        to_document(text)
    assert caught.value.type == kind
    assert caught.value.code == commands.EXIT_INVALID


def test_parse_error_names_the_line_like_validate():
    text = "name: m\ninputs:\n  a: [1\n"
    with pytest.raises(commands.CommandError) as form:
        to_document(text)
    with pytest.raises(commands.CommandError) as check:
        commands.execute("validate", content=text)
    assert commands.classify(form.value) == commands.classify(check.value)


def test_document_must_be_a_mapping():
    with pytest.raises(commands.CommandError):
        from_document(["name", "m"])


@pytest.mark.parametrize(
    ("text", "comments"),
    [
        ("a: 1\n", False),
        ("a: 1  # note\n", True),
        ("# top\na: 1\n", True),
        ("a: 'x # not a comment'\n", False),
        ('a: "#hash"\n', False),
        ("a: x#y\n", False),
        ("a: |\n  # inside a block\n", False),
    ],
)
def test_has_comments(text, comments):
    assert commands.has_comments(text) is comments
    assert to_document(text)["has_comments"] is comments


def test_sections_the_form_does_not_cover_are_kept():
    text = (PROJECT / "model.yaml").read_text(encoding="utf-8")
    document = to_document(text, base_dir=str(PROJECT))["document"]
    document["inputs"]["rate"] = 13
    back = yaml.safe_load(from_document(document)["content"])
    original = yaml.safe_load(text)
    for key in ("data", "correlations"):
        assert back[key] == original[key]
    assert back["inputs"]["delay"] == original["inputs"]["delay"]


def test_commands_are_not_on_the_command_line():
    from kerteriz import cli

    help_text = cli.build_parser().format_help()
    for name in ("model_to_document", "model-to-document", "distribution_catalog"):
        assert name not in help_text
