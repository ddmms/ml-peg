"""Build the contributors page from benchmark credits."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

from ml_peg.calcs import CALCS_ROOT
from ml_peg.utils.citations import Contributor, load_benchmark_credits

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from sphinx.application import Sphinx


def collect_contributors(paths: Iterable[Path]) -> list[Contributor]:
    """List implementers and contributors once across benchmarks, sorted by surname."""
    groups = defaultdict(list)
    for path in paths:
        credits = load_benchmark_credits(path)
        for person in (*credits.implementers, *credits.contributors):
            key = (
                ("github", person.github.casefold())
                if person.github
                else ("name", person.name.casefold())
            )
            groups[key].append(person)

    # Prefer fuller names, with a stable tie-break for spelling variants.
    people = [
        max(group, key=lambda p: (len(p.name), p.name)) for group in groups.values()
    ]
    return sorted(
        people,
        key=lambda p: (p.name.split()[-1].casefold(), p.name.casefold()),
    )


class BenchmarkContributors(SphinxDirective):
    """Render the benchmark credits as a list with optional GitHub links."""

    def run(self) -> list[nodes.Node]:
        """Build the list, including new benchmarks on incremental builds."""
        self.env.note_reread()
        items = nodes.bullet_list(classes=["benchmark-contributors"])
        for person in collect_contributors(CALCS_ROOT.glob("*/*/citations.yml")):
            name = nodes.Text(person.name)
            if person.github:
                name = nodes.reference(
                    "", person.name, refuri=f"https://github.com/{person.github}"
                )
            items += nodes.list_item("", nodes.paragraph("", "", name))
        return [items]


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the contributors directive with Sphinx."""
    app.add_directive("benchmark-contributors", BenchmarkContributors)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
