"""HTML reports: content per kind, escaping and the offline guarantee."""

from html.parser import HTMLParser

from kerteriz import DecisionTree, Model, simulate
from kerteriz.report import build_report, chart_count

HOSTILE = '<script>alert("x")</script>&<b onload="y">'


class _Collect(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.attrs: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.extend(attrs)


def parse(text: str) -> _Collect:
    parser = _Collect()
    parser.feed(text)
    parser.close()
    return parser


def offline_problems(text: str) -> list[str]:
    """Everything that would make a report load or run something."""
    rest = text.replace('xmlns="http://www.w3.org/2000/svg"', "")
    found = [w for w in ("http", "//", "<script", "javascript:") if w in rest.lower()]
    found += [name for name, _ in parse(text).attrs if name.lower().startswith("on")]
    found += [v for _, v in parse(text).attrs if v and "javascript:" in v.lower()]
    return found


def test_markup_in_names_is_escaped():
    model = Model.from_dict(
        {
            "name": HOSTILE,
            "inputs": {"a": {"type": "normal", "mean": 10, "std": 2}},
            "outputs": {"total": "a * 2"},
        }
    )
    text = build_report(simulate(model, 500, seed=1), title=HOSTILE)
    assert "<script" not in text
    assert "&lt;script&gt;" in text
    assert offline_problems(text) == []
    assert "script" not in parse(text).tags


def test_tree_with_markup_in_branch_names():
    tree = DecisionTree.from_dict(
        {
            "name": "t<i>",
            "objective": "maximize",
            "tree": {
                "type": "decision",
                "name": "choose <b>",
                "branches": [
                    {"name": HOSTILE, "value": 5},
                    {"name": "b&c", "value": 3},
                ],
            },
        }
    )
    text = build_report(tree)
    assert "<b onload" not in text and "<script" not in text
    assert offline_problems(text) == []
    assert chart_count(text) == 2
