"""Pin the session-state resync behaviour of dynamically injected tables.

Benchmark tables are baked at build time with the default view and their score
callbacks use ``prevent_initial_call="initial_duplicate"``. That only suppresses
the app-load initial batch: a table *inserted* later (router navigation, lazy card
expand) fires its callbacks on insertion and re-reads the session stores. These
tests pin that load-bearing behaviour — a table injected after the user changed
the colour scheme, model filter, thresholds or normalise toggle must render the
session's state, not the baked defaults — and that a value flip does not revert
after the paint (the store write-back must not chain a stale re-render).
"""

from __future__ import annotations

from conftest import set_ionpi19_order, set_model_visible
from playwright.sync_api import Page, expect
import pytest

TIMEOUT = 60_000

# Find a coloured (non-placeholder) cell: [row, col, bg] of the first cell whose
# background is neither the missing-data grey nor transparent/white, so colour
# assertions never land on a greyed placeholder-model row.
_FIND_COLOURED = """(sel) => {
    const rows = document.querySelectorAll(sel + ' tbody tr');
    for (let r = 0; r < rows.length; r++) {
        const cells = rows[r].querySelectorAll('td');
        for (let c = 0; c < cells.length; c++) {
            const bg = getComputedStyle(cells[c]).backgroundColor;
            if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'rgb(219, 219, 219)'
                && bg !== 'rgb(255, 255, 255)') {
                return [r, c, bg];
            }
        }
    }
    return null;
}"""

_CELL_BG = """([sel, r, c]) => {
    const row = document.querySelectorAll(sel + ' tbody tr')[r];
    if (!row) return null;
    const cell = row.querySelectorAll('td')[c];
    return cell ? getComputedStyle(cell).backgroundColor : null;
}"""


def _goto_ionpi19(page: Page) -> None:
    """Open the non-covalent-interactions category and wait for the table."""
    # Target the benchmark's own category by href: several categories are
    # built now, so the first link in the nav is not this one.
    page.locator('#sidebar-nav a[href="/category/non-covalent-interactions"]').click()
    expect(page.locator("#IONPI19-table")).to_be_visible(timeout=TIMEOUT)


def _bench_labels(model: str, bench_models: list[str]) -> list[str]:
    """
    Find a model's rows in a benchmark table.

    Benchmark tables label dispersion-corrected models with a ``-D3``/``-D4``
    suffix, while the summary table and the model filter use the bare name.

    Parameters
    ----------
    model
        Model name, as the filter spells it.
    bench_models
        Row labels in the benchmark table's first column.

    Returns
    -------
    list[str]
        Labels of the model's rows, empty if it has none.
    """
    return [
        label
        for label in bench_models
        if label == model or label.startswith(f"{model}-D")
    ]


def _expand_scoring(page: Page) -> None:
    """Wait for the 'Adjust scoring' controls (open by default, no click needed)."""
    # Weights & thresholds are shown by default (review feedback), so no click.
    expect(page.locator("#IONPI19-table-normalized-toggle")).to_be_visible(
        timeout=TIMEOUT
    )


def test_normalised_values_stable_after_settle(ready_page: Page) -> None:
    """The normalise flip's values must survive the chained store round-trip.

    ``expect(...).not_to_have_text`` alone passes on the transient paint; this
    also asserts the value has not reverted to raw after callbacks settle.
    """
    _goto_ionpi19(ready_page)
    _expand_scoring(ready_page)
    mae = ready_page.locator('#IONPI19-table td[data-dash-column="MAE"]').first
    expect(mae).to_be_visible(timeout=TIMEOUT)
    raw_text = mae.inner_text()

    ready_page.locator("#IONPI19-table-normalized-toggle input").first.check()
    expect(mae).not_to_have_text(raw_text, timeout=TIMEOUT)

    ready_page.wait_for_timeout(2000)
    assert mae.inner_text() != raw_text, "normalised value reverted to raw"


def test_injected_table_uses_current_cmap(ready_page: Page) -> None:
    """A benchmark table injected after a colour-scheme change must use it."""
    _goto_ionpi19(ready_page)
    before = ready_page.evaluate(_FIND_COLOURED, "#IONPI19-table")
    assert before, "no coloured cell found in benchmark table"

    ready_page.locator('#sidebar-nav a[href="/"]').first.click()
    expect(ready_page.locator("#summary-table tbody tr").first).to_be_visible(
        timeout=TIMEOUT
    )
    ready_page.locator(".mlpeg-settings-summary").click()
    ready_page.locator("#cmap-dropdown").click()
    ready_page.locator('[role="option"]', has_text="Green-Red").first.click()
    ready_page.keyboard.press("Escape")
    ready_page.wait_for_timeout(1000)

    _goto_ionpi19(ready_page)
    ready_page.wait_for_timeout(1000)
    after = ready_page.evaluate(_CELL_BG, ["#IONPI19-table", before[0], before[1]])
    assert after != before[2], "injected benchmark table ignored the colour scheme"


def test_injected_table_uses_current_model_filter(ready_page: Page) -> None:
    """A benchmark table injected after filtering must drop the filtered model."""
    _goto_ionpi19(ready_page)
    bench_models = ready_page.locator(
        '#IONPI19-table tbody tr td[data-dash-column="MLIP"]'
    ).all_inner_texts()
    assert len(bench_models) > 1

    ready_page.locator('#sidebar-nav a[href="/"]').first.click()
    rows = ready_page.locator("#summary-table tbody tr")
    expect(rows.first).to_be_visible(timeout=TIMEOUT)
    # Navigation first paints the baked rows, then the summary callback removes
    # models with no category scores. Record the baseline after that resync.
    ready_page.wait_for_timeout(1000)
    initial_home = rows.count()
    # Deselect a model that has a summary row: models without results are listed
    # in the filter but have no row, so deselecting them changes nothing.
    target = (
        ready_page.locator('#summary-table td[data-dash-column="MLIP"]')
        .first.inner_text()
        .strip()
    )

    set_model_visible(ready_page, target, False)
    expect(rows).to_have_count(initial_home - 1, timeout=30_000)

    _goto_ionpi19(ready_page)
    ready_page.wait_for_timeout(1000)
    final_models = ready_page.locator(
        '#IONPI19-table tbody tr td[data-dash-column="MLIP"]'
    ).all_inner_texts()
    # Only the hidden rows should go: a shorter table alone would also pass if
    # the wrong row went, or none rendered. Unordered, as renormalising resorts.
    hidden = _bench_labels(target, bench_models)
    expected = [label for label in bench_models if label not in hidden]
    assert hidden, f"{target} has no benchmark row, so nothing should change"
    assert expected, "target swallowed the table, so an empty one would pass"
    assert sorted(final_models) == sorted(expected), (
        f"injected table did not drop exactly the hidden model {target}: "
        f"expected={expected} actual={final_models}"
    )


@pytest.mark.parametrize("order", ["alphabetical", "random"])
def test_reexpanded_card_keeps_session_edits(ready_page: Page, order: str) -> None:
    """A collapsed-then-expanded card must show the session's edited scores."""
    _goto_ionpi19(ready_page)
    _expand_scoring(ready_page)
    expected_order = set_ionpi19_order(ready_page, order)
    # This fixture model has MAE 10.341384, so good=15 raises its score to 1.
    # The alphabetically first model is clipped at zero before and after the edit.
    score = (
        ready_page.locator("#IONPI19-table tbody tr")
        .filter(has=ready_page.get_by_text("mace-mp-0a-D3", exact=True))
        .locator('td[data-dash-column="Score"]')
    )
    expect(score).to_be_visible(timeout=TIMEOUT)
    expect(score).to_have_text("0.483", timeout=TIMEOUT)

    good = ready_page.locator("#IONPI19-table-MAE-good-threshold")
    good.fill("15")
    good.press("Enter")
    expect(score).to_have_text("1.000", timeout=TIMEOUT)
    expect(
        ready_page.locator('#IONPI19-table td[data-dash-column="MLIP"]')
    ).to_have_text(expected_order, timeout=TIMEOUT)

    header = ready_page.locator(".mlpeg-bench-header").first
    header.click()  # collapse -> body unmounts
    expect(ready_page.locator("#IONPI19-table")).to_have_count(0, timeout=TIMEOUT)
    header.click()  # expand -> lazy remount fires the sync on insertion
    expect(ready_page.locator("#IONPI19-table")).to_be_visible(timeout=TIMEOUT)
    expect(score).to_have_text("1.000", timeout=TIMEOUT)
    expect(
        ready_page.locator('#IONPI19-table td[data-dash-column="MLIP"]')
    ).to_have_text(expected_order, timeout=TIMEOUT)

    # The regression this guards against is a *late* stale re-render chained off
    # the store write-back, so the correct paint arriving is not enough: let the
    # callback graph settle, then confirm nothing overwrote it.
    ready_page.wait_for_timeout(1000)
    expect(score).to_have_text("1.000", timeout=TIMEOUT)
    expect(
        ready_page.locator('#IONPI19-table td[data-dash-column="MLIP"]')
    ).to_have_text(expected_order, timeout=TIMEOUT)
