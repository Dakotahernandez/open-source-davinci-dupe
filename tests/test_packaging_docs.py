import re
from pathlib import Path

from parity import check_parity
from splicewell.effects import registry

ROOT = Path(__file__).resolve().parents[1]


def test_the_effect_in_the_guide_works():
    """docs/CONTRIBUTING.md shows a whole effect. Run it as written, on both renderers."""
    code = re.search(r"```python\n(.*?)```", (ROOT / "docs" / "CONTRIBUTING.md").read_text(encoding="utf-8"), re.S)[1]
    assert registry.get("stylize.wash") is None, "the example needs a name that is not taken"
    try:
        exec(compile(code, "docs/CONTRIBUTING.md", "exec"), {"__name__": "splicewell.effects.wash", "__package__": "splicewell.effects"})
        check_parity("stylize.wash", {"amount": 0.6})
    finally:
        registry._effects.pop("stylize.wash", None)


def test_links_in_the_docs_lead_somewhere():
    missing = []
    for page in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf-8")):
            if "://" not in link and not (page.parent / link).exists():
                missing.append(f"{page.name}: {link}")
    assert not missing
