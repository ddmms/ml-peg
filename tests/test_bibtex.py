"""Check bibliography selection, deduplication, coverage and download contents."""

from __future__ import annotations

from base64 import b64decode
from pathlib import Path

from dash import dcc, html
from pybtex.database import parse_string
import pytest

from ml_peg.app.utils.build_bibtex import build_bibtex_controls
from ml_peg.app.utils.build_credits import build_benchmark_credit_components
from ml_peg.app.utils.build_test_suites import build_test_suite_views
from ml_peg.citations import bibliography
from ml_peg.utils import bibtex
from ml_peg.utils.bibtex import collect_bibtex, combine_bibtex
from ml_peg.utils.citations import BenchmarkCredits, Citation, load_benchmark_credits


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Use a small real bibliography containing a DOI duplicate."""
    path = tmp_path / "references.bib"
    path.write_text(
        "@article{paper, title={Original}, author={García, Ana}, year={2025}, "
        "doi={10.1234/example}, url={https://example.org/paper}}\n"
        "@article{duplicate, title={Original}, author={García, Ana}, year={2025}, "
        "doi={10.1234/example}}\n"
        "@misc{other, title={Other}, author={Smith, Jo}, year={2026}}\n"
    )
    registry = tmp_path / "test_suites.yml"
    registry.write_text(
        "mlip_audit:\n  label: Source\n  type: test_suite\n"
        "  paper_url: https://example.org/paper\n"
    )
    monkeypatch.setattr(bibliography, "BIBTEX_FILE", path)
    monkeypatch.setattr(bibtex, "TEST_SUITES_FILE", registry)
    monkeypatch.setattr("ml_peg.utils.citations.TEST_SUITES_FILE", registry)
    bibtex._library.cache_clear()
    yield
    bibtex._library.cache_clear()


def credits(key, title="Original"):
    """Build credits selecting a supplied record."""
    return BenchmarkCredits(
        contributors=(),
        citations=(
            Citation(
                key="display-key", title=title, authors=("Ana García",), bibtex_key=key
            ),
        ),
    )


def walk(component):
    """Walk Dash components without depending on generated clipboard IDs."""
    yield component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None:
            yield from walk(child)


def test_download_round_trip_and_clipboard(library):
    """The download and clipboard contain the same parseable, deduplicated records."""
    export = combine_bibtex(
        [collect_bibtex(credits("paper")), collect_bibtex(credits("duplicate"))]
    )
    controls = build_bibtex_controls(export, "My benchmark", preview=True)
    nodes = list(walk(controls))
    link = next(n for n in nodes if isinstance(n, html.A))
    copied = next(n.content for n in nodes if isinstance(n, dcc.Clipboard))
    downloaded = b64decode(link.href.split(",", 1)[1]).decode("utf-8")
    assert downloaded == copied == export.text
    assert len(parse_string(downloaded, "bibtex").entries) == 1
    assert "García" in downloaded
    assert link.download == "mlpeg-My-benchmark.bib"


def test_missing_bibtex_is_visible_and_never_fabricated(library):
    """Missing references are named and cannot be downloaded as invented records."""
    export = combine_bibtex(
        [
            collect_bibtex(credits("paper")),
            collect_bibtex(credits("missing", "Unprovided paper")),
        ]
    )
    controls = build_bibtex_controls(export)
    text = str(controls)
    assert "Download is incomplete" in text
    assert "Unprovided paper" in text
    assert "Unprovided paper" not in export.text
    empty = build_bibtex_controls(collect_bibtex(None, label="Empty benchmark"))
    assert not any(isinstance(n, html.A) for n in walk(empty))
    assert "Empty benchmark" in str(empty)


def test_suite_includes_source_once_and_only_its_benchmarks(library):
    """Test suite exports exclude unrelated benchmarks and retain the source paper."""
    first = collect_bibtex(credits("paper"), ["mlip_audit", "ml_peg"])
    assert len(first.entries) == 1
    assert not first.missing
    assert collect_bibtex(None, ["mlip_audit"]).entries == first.entries
    views = build_test_suite_views(
        {
            "Category": {
                "tests": [
                    {
                        "name": "A",
                        "key": "A",
                        "speed": None,
                        "test_suite_ids": ["mlip_audit"],
                        "layout": html.Div(),
                        "bibtex": first,
                    },
                    {
                        "name": "B",
                        "key": "B",
                        "speed": None,
                        "test_suite_ids": [],
                        "layout": html.Div(),
                        "bibtex": collect_bibtex(credits("other")),
                    },
                ]
            }
        },
        {"mlip_audit"},
    )
    assert views["mlip_audit"]["bibtex"].entries == first.entries
    assert len(views["mlip_audit"]["benchmarks_by_category"]["Category"]) == 1


def test_benchmark_credit_ui_uses_metadata_key(library, tmp_path):
    """A YAML BibTeX key survives loading and reaches the benchmark controls."""
    p = tmp_path / "citations.yml"
    p.write_text(
        "implementers: []\ncontributors: []\ncitations:\n"
        "  - key: display-key\n    bibtex_key: paper\n    title: Original\n"
        "    authors: [Ana García]\n    role: reference_data\n"
    )
    loaded = load_benchmark_credits(p)
    assert loaded.citations[0].bibtex_key == "paper"
    ui = build_benchmark_credit_components(loaded, name="Example")
    references = next(n for n in walk(ui) if isinstance(n, html.Details))
    preview = next(
        n
        for n in walk(references)
        if isinstance(n, html.Details) and n is not references
    )
    assert preview.className == "mlpeg-bibtex-preview"
    assert any(isinstance(n, dcc.Clipboard) for n in walk(preview))
    assert any(
        isinstance(n, html.A) and getattr(n, "download", None) for n in walk(preview)
    )
    assert not getattr(references, "open", False)
    assert not getattr(preview, "open", False)


def test_repository_bibtex_links_resolve():
    """Every explicit imported key points to a parseable record."""
    records, _ = bibtex._library()
    assert records
    for path in Path("ml_peg/calcs").glob("*/*/citations.yml"):
        for citation in load_benchmark_credits(path).citations:
            if citation.bibtex_key:
                assert citation.bibtex_key in records, path


def test_source_key_works_without_matching_url(library):
    """Explicit source keys include the paper without a false missing warning."""
    bibtex.TEST_SUITES_FILE.write_text(
        "mlip_audit:\n  label: Source\n  type: test_suite\n  bibtex_key: other\n"
        "  paper_url: https://example.org/a-different-url\n"
        "  citation:\n    title: Other\n"
    )
    bibtex._test_suites.cache_clear()
    source_credits = BenchmarkCredits(
        contributors=(),
        citations=(
            Citation(
                key="mlip_audit",
                title="Other",
                authors=("Jo Smith",),
                role="upstream_test_suite",
            ),
        ),
    )
    export = collect_bibtex(source_credits, ["mlip_audit"])
    assert set(export.entries) == {"other"}
    assert not export.missing


def test_minimal_metadata_uses_bibtex_and_renders_latex(library, tmp_path):
    """A key-only citation supplies readable names, title, year and links."""
    bibliography.BIBTEX_FILE.write_text(
        r"@article{paper, title={{MACE}: $\alpha$ interactions}, "
        r"author={Kov{\'a}cs, D{\'a}vid P. and van der Waals, Jr., Jo}, "
        r"year={2025}, doi={https://doi.org/10.1234/example}, "
        r"url={https://example.org/paper}}"
    )
    path = tmp_path / "citations.yml"
    path.write_text("citations:\n  - bibtex_key: paper\n    role: reference_data\n")
    citation = load_benchmark_credits(path).citations[0]
    assert citation.key == citation.bibtex_key == "paper"
    assert citation.title == "MACE: α interactions"
    assert citation.authors == ("Dávid P. Kovács", "Jo van der Waals, Jr.")
    assert citation.year == 2025
    assert citation.doi == "10.1234/example"
    assert citation.url == "https://example.org/paper"
    assert "MACE: α interactions" in str(
        build_benchmark_credit_components(load_benchmark_credits(path))
    )
    assert collect_bibtex(load_benchmark_credits(path)).entries


def test_yaml_overrides_bibtex_including_null(library, tmp_path):
    """Explicit fields override defaults without altering the downloadable record."""
    path = tmp_path / "citations.yml"
    path.write_text(
        "citations:\n  - bibtex_key: paper\n    key: custom\n"
        "    role: inspired_by\n    title: Display title\n"
        "    authors: [Custom Author]\n"
        "    year: 2024\n    doi: null\n    url: https://example.org/override\n"
    )
    credits = load_benchmark_credits(path)
    citation = credits.citations[0]
    assert citation.key == "custom"
    assert citation.title == "Display title"
    assert citation.authors == ("Custom Author",)
    assert citation.year == 2024
    assert citation.doi is None
    assert citation.link == "https://example.org/override"
    downloaded = parse_string(collect_bibtex(credits).text, "bibtex")
    assert next(iter(downloaded.entries.values())).fields["title"] == "Original"


@pytest.mark.parametrize(
    "metadata", ["", "    title: Override\n    authors: [Author]\n"]
)
def test_unknown_bibtex_key_reports_location(library, tmp_path, metadata):
    """A broken link is reported even when YAML supplies display fields."""
    from ml_peg.utils.citations import CitationMetadataError

    path = tmp_path / "citations.yml"
    path.write_text(
        "citations:\n  - bibtex_key: absent\n    role: benchmark_method\n" + metadata
    )
    with pytest.raises(
        CitationMetadataError, match=r"citations\[0\].bibtex_key.*absent"
    ):
        load_benchmark_credits(path)


def test_missing_bibliography_reports_metadata_error(library, tmp_path):
    """A missing shared file raises the app's existing recoverable metadata error."""
    from ml_peg.utils.citations import CitationMetadataError

    bibliography.BIBTEX_FILE.unlink()
    path = tmp_path / "citations.yml"
    path.write_text("citations:\n  - bibtex_key: paper\n    role: benchmark_method\n")
    with pytest.raises(CitationMetadataError, match="cannot read bibliography"):
        load_benchmark_credits(path)


def test_minimal_and_legacy_citations_can_coexist(library, tmp_path):
    """A benchmark can mix bibliography links with references still held in YAML."""
    path = tmp_path / "citations.yml"
    path.write_text(
        "citations:\n  - bibtex_key: paper\n    role: reference_data\n"
        "  - key: legacy\n    title: Manual reference\n    authors: [An Author]\n"
        "    role: benchmark_method\n"
    )
    credits = load_benchmark_credits(path)
    assert [c.key for c in credits.citations] == ["paper", "legacy"]
    assert collect_bibtex(credits).missing == {"Manual reference"}


@pytest.mark.parametrize(
    "record, message",
    [
        ("@article{paper, title={Missing authors}, year={2025}}", "authors"),
        ("@article{paper, author={Smith, Jo}, year={2025}}", "title"),
        (
            "@article{paper, title={Bad year}, author={Smith, Jo}, year={unknown}}",
            "invalid year",
        ),
        ("@article{paper, title={Unclosed}", "cannot read bibliography"),
    ],
)
def test_invalid_bibtex_metadata_is_rejected(library, tmp_path, record, message):
    """Missing required fields and malformed records fail with useful errors."""
    from ml_peg.utils.citations import CitationMetadataError

    bibliography.BIBTEX_FILE.write_text(record)
    path = tmp_path / "citations.yml"
    path.write_text("citations:\n  - bibtex_key: paper\n    role: benchmark_method\n")
    with pytest.raises(CitationMetadataError, match=message):
        load_benchmark_credits(path)


def test_paper_tags_require_explicit_citations(library):
    """Tags alone must not add papers that the benchmark does not cite."""
    with bibtex.TEST_SUITES_FILE.open("a") as stream:
        stream.write(
            "tagged_paper:\n  type: paper\n  bibtex_key: other\n"
            "  paper_url: https://example.org/other\n"
        )
    bibtex._test_suites.cache_clear()
    tagged = collect_bibtex(credits("paper"), ["tagged_paper"])
    assert len(tagged.entries) == 1
    assert "other" not in tagged.entries
    assert not tagged.missing
    explicit = collect_bibtex(credits("other", "Other"), ["tagged_paper"])
    assert set(explicit.entries) == {"other"}
    assert not explicit.missing


@pytest.mark.parametrize("metadata_present", [False, True])
def test_suite_only_metadata_status_matches_benchmark_and_groups(
    library, metadata_present
):
    """A test suite cannot hide a missing file, but can be the only cited source."""
    from dash.dash_table import DataTable

    from ml_peg.app.utils.build_components import build_test_layout

    bibtex.TEST_SUITES_FILE.write_text(
        "mlip_audit:\n  label: Source\n  type: test_suite\n  bibtex_key: other\n"
        "  paper_url: https://example.org/other\n"
        "  citation:\n    title: Other\n    authors: [Jo Smith]\n    year: 2026\n"
    )
    bibtex._test_suites.cache_clear()
    raw = BenchmarkCredits(contributors=(), citations=()) if metadata_present else None
    export = collect_bibtex(raw, ["mlip_audit"], label="Example")
    assert set(export.entries) == {"other"}
    assert bool(export.missing) is not metadata_present
    grouped = combine_bibtex([export])
    assert grouped.missing == export.missing
    ui = build_test_layout(
        name="Example",
        description="",
        test_suite_ids=["mlip_audit"],
        table=DataTable(id="example-table", columns=[], data=[]),
        thresholds={},
        credits=raw,
    )
    assert ("Example: references to be added" in str(ui)) is not metadata_present
    assert ("Download is incomplete" in str(ui)) is not metadata_present
    copied = next(n.content for n in walk(ui) if isinstance(n, dcc.Clipboard))
    assert copied == export.text
    assert "Other" in str(ui)


def test_imported_html_is_removed_from_display_and_exports():
    """Publisher markup must not leak into rendered titles or downloaded records."""
    from pylatexenc.latex2text import LatexNodes2Text

    expected = {
        "wahl-2020-tautobase": "Tautobase: An Open Tautomer Database",
        "vinogradova-2023-pdau": (
            "Trends of Pd3Au(111) Alloy Surface Segregation in Oxygen, Carbon, "
            "and Nitrogen Environments"
        ),
    }
    records, _ = bibtex._library()
    for key, title in expected.items():
        assert bibliography.citation_fields(key)["title"] == title
        exported = records[key][1]
        assert "<i>" not in exported and "<sub>" not in exported
        entry = next(iter(parse_string(exported, "bibtex").entries.values()))
        assert LatexNodes2Text().latex_to_text(entry.fields["title"]) == title
    exported = records["yang-2017-volumetric"][1]
    assert "&amp;" not in exported
    entry = next(iter(parse_string(exported, "bibtex").entries.values()))
    assert LatexNodes2Text().latex_to_text(entry.fields["journal"]) == (
        "Journal of Chemical & Engineering Data"
    )


@pytest.mark.parametrize("author", [None, "Writer, Alice"])
def test_edited_book_credits_and_export(library, tmp_path, author):
    """Use editors for authorless books and retain their roles in BibTeX exports."""
    record = (
        "@book{handbook, title={Handbook}, editor={Green, Don W. and Southard, "
        "Marylee Z.}, year={2018}"
    )
    if author:
        record += f", author={{{author}}}"
    bibliography.BIBTEX_FILE.write_text(record + "}\n")
    metadata = tmp_path / "citations.yml"
    metadata.write_text(
        "citations:\n  - bibtex_key: handbook\n    role: reference_data\n"
    )
    loaded = load_benchmark_credits(metadata)
    expected = ("Alice Writer",) if author else ("Don W. Green", "Marylee Z. Southard")
    assert loaded.citations[0].authors == expected
    export = collect_bibtex(loaded)
    assert not export.missing
    entry = parse_string(export.text, "bibtex").entries["handbook"]
    assert len(entry.persons["editor"]) == 2
    assert bool(entry.persons.get("author")) is bool(author)
