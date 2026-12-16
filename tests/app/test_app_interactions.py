"""Deeper interactivity characterization for the ML-PEG app.

These pin the click-driven behaviours a user relies on — normalised toggle,
threshold edits, colour scheme, CSV export and cross-page navigation — so the
frontend overhaul cannot quietly break them.
"""

from __future__ import annotations

import re

from conftest import set_ionpi19_order
from playwright.sync_api import Locator, Page, expect
import pytest

TIMEOUT = 60_000


def _settle(locator: Locator, timeout: int = TIMEOUT) -> None:
    """Wait until a locator's bounding box stops moving.

    The benchmark page keeps reflowing for a moment after load while its Plotly
    figures autosize and re-theme; on a slow CI runner that shift can outlast
    Playwright's own actionability wait, so hovers/clicks time out with "element
    is not stable". Poll the box until it is unchanged across two ~120ms samples
    before interacting.

    Parameters
    ----------
    locator
        Element to wait on.
    timeout
        Maximum time to wait, in milliseconds.
    """
    page = locator.page
    locator.wait_for(state="visible", timeout=timeout)
    deadline = timeout
    prev = locator.bounding_box()
    while deadline > 0:
        page.wait_for_timeout(120)
        deadline -= 120
        curr = locator.bounding_box()
        if prev is not None and curr == prev:
            return
        prev = curr


def _goto_ionpi19(page: Page) -> None:
    """Open the non-covalent-interactions category and wait for the benchmark table."""
    # Target the benchmark's own category by href: several categories are
    # built now, so the first link in the nav is not this one.
    page.locator('#sidebar-nav a[href="/category/non-covalent-interactions"]').click()
    expect(page.locator("#IONPI19-table")).to_be_visible(timeout=TIMEOUT)


def _expand_scoring(page: Page) -> None:
    """Wait for the 'Adjust scoring' controls (open by default, no click needed)."""
    # Weights & thresholds are shown by default (review feedback), so no click is
    # needed — just wait for the controls to be present.
    expect(page.locator("#IONPI19-table-normalized-toggle")).to_be_visible(
        timeout=TIMEOUT
    )


def test_normalized_toggle_changes_values(ready_page: Page) -> None:
    """Toggling normalised scores changes the displayed metric values."""
    _goto_ionpi19(ready_page)
    _expand_scoring(ready_page)
    mae = ready_page.locator('#IONPI19-table td[data-dash-column="MAE"]').first
    expect(mae).to_be_visible(timeout=TIMEOUT)
    before = mae.inner_text()

    ready_page.locator("#IONPI19-table-normalized-toggle input").first.check()

    expect(mae).not_to_have_text(before, timeout=TIMEOUT)


@pytest.mark.parametrize("order", ["alphabetical", "random"])
def test_threshold_edit_updates_score(ready_page: Page, order: str) -> None:
    """Editing a metric threshold rescores the benchmark table."""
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


def test_csv_download(ready_page: Page) -> None:
    """The CSV export control downloads a .csv file for the benchmark table."""
    _goto_ionpi19(ready_page)
    ready_page.locator("#IONPI19-table-download-format").click()
    csv_option = ready_page.locator('[role="option"]', has_text="CSV").first
    _settle(csv_option)
    # force past the sticky topbar (z-index 1600), which can overlap the option
    # once Playwright scrolls it up under the header.
    csv_option.click(force=True)

    with ready_page.expect_download(timeout=TIMEOUT) as download_info:
        ready_page.locator("#IONPI19-table-download-button").click()

    assert download_info.value.suggested_filename.endswith(".csv")


def test_colormap_change_keeps_table(ready_page: Page) -> None:
    """Switching the colour scheme recolours cells without dropping any rows."""
    rows = ready_page.locator("#summary-table tbody tr")
    expect(rows.first).to_be_visible(timeout=TIMEOUT)
    count = rows.count()

    # The colour-scheme control lives in the header settings popover; open it.
    ready_page.locator(".mlpeg-settings-summary").click()
    ready_page.locator("#cmap-dropdown").click()
    ready_page.locator('[role="option"]', has_text="Green-Red").first.click()

    expect(rows).to_have_count(count, timeout=TIMEOUT)
    expect(rows.first).to_be_visible()


def test_navigation_roundtrip(ready_page: Page) -> None:
    """Summary → category → summary navigation restores each page."""
    _goto_ionpi19(ready_page)
    ready_page.locator('#sidebar-nav a[href="/"]').first.click()
    expect(ready_page.locator("#summary-table")).to_be_visible(timeout=TIMEOUT)


def test_scoring_panel_open_by_default(ready_page: Page) -> None:
    """The weight/threshold controls are shown by default (review feedback 4a)."""
    _goto_ionpi19(ready_page)
    # Open by default now: the controls are visible without expanding anything.
    expect(ready_page.locator("#IONPI19-table-normalized-toggle")).to_be_visible(
        timeout=TIMEOUT
    )


def test_threshold_boxes_are_not_clipped(ready_page: Page) -> None:
    """Each coloured good/bad threshold field draws its full rounded box.

    Regression guard for the review report that "the coloured threshold box seems
    to be cropped to the RHS of it": the scoring grid paints the good/bad colour
    on the inner ``<input>``, but Dash 4 wraps that input in a
    ``.dash-input-container`` which takes the component's ``style`` (our width)
    and hides its overflow — so the input's own, wider intrinsic width had its
    right-hand edge sliced off. The field must fit the wrapper that clips it.
    """
    _goto_ionpi19(ready_page)
    field = ready_page.locator(
        "input[id^='IONPI19-table-'][id$='-good-threshold']"
    ).first
    expect(field).to_be_visible(timeout=TIMEOUT)
    overflow = field.evaluate(
        """(input) => {
            const wrapper = input.closest('.dash-input-container');
            const i = input.getBoundingClientRect();
            const w = wrapper.getBoundingClientRect();
            return {right: i.right - w.right, left: w.left - i.left};
        }"""
    )
    assert overflow["right"] <= 1 and overflow["left"] <= 1, (
        "threshold field is clipped by its wrapper: overflows "
        f"{overflow['right']:.0f}px right, {overflow['left']:.0f}px left"
    )


def test_table_outline_spans_scrolled_table(ready_page: Page) -> None:
    """A table wider than its card keeps its outline at the real last column.

    Dash pins ``.dash-spreadsheet-inner`` (which carries the outline) to the
    visible width, so on a scrolled table its right border was left as a stray
    vertical line part-way across the columns.
    """
    ready_page.set_viewport_size({"width": 1100, "height": 1000})
    ready_page.locator('#sidebar-nav a[href="/category/bulk-crystals"]').click()
    expect(ready_page.locator(".mlpeg-bench-body table").first).to_be_visible(
        timeout=TIMEOUT
    )

    result = ready_page.evaluate(
        """() => {
            const sc = document.querySelector('.mlpeg-bench-body .mlpeg-table-scroll');
            return {
                scroll: sc.scrollWidth,
                client: sc.clientWidth,
                outline: sc.querySelector('.dash-spreadsheet-inner')
                    .getBoundingClientRect().width,
                table: sc.querySelector('table').getBoundingClientRect().width,
            };
        }"""
    )
    # Guard: the fixture's 12-column table must actually overflow at this width.
    assert result["scroll"] > result["client"], f"table does not scroll: {result}"
    assert result["outline"] >= result["table"], (
        f"outline stops short of the table: {result}"
    )


def test_scoring_panel_matches_table_width(ready_page: Page) -> None:
    """A stretching benchmark table fills its wrapper, so the panel matches it.

    Overriding Dash's inline ``min-width: 100%`` on ``.dash-spreadsheet-inner``
    let fill-width tables shrink to their natural width while the scoring panel
    below kept the full wrapper width, leaving the panel visibly too long.
    """
    _goto_ionpi19(ready_page)
    _expand_scoring(ready_page)
    result = ready_page.evaluate(
        """() => {
            const sc = document.getElementById('IONPI19-table')
                .closest('.mlpeg-table-scroll');
            const w = (s) => sc.querySelector(s).getBoundingClientRect().width;
            return {table: w('table'), panel: w('.mlpeg-controls-panel')};
        }"""
    )
    # The panel also spans the 1px outline on each side of the table.
    assert abs(result["panel"] - result["table"]) <= 3, (
        f"scoring panel and table widths differ: {result}"
    )


def test_no_horizontal_page_overflow(ready_page: Page) -> None:
    """A heavy category page must not overflow horizontally (tables scroll)."""
    _goto_ionpi19(ready_page)
    overflow = ready_page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    assert overflow <= 1, f"page overflows horizontally by {overflow}px"


def test_benchmark_card_collapse_expand(ready_page: Page) -> None:
    """Collapsing a benchmark card unmounts its table; expanding remounts it."""
    _goto_ionpi19(ready_page)
    expect(ready_page.locator("#IONPI19-table")).to_be_visible(timeout=TIMEOUT)

    header = ready_page.locator(".mlpeg-bench-header").first
    header.click()  # collapse -> body unmounts
    expect(ready_page.locator("#IONPI19-table")).to_have_count(0, timeout=TIMEOUT)

    header.click()  # expand -> body remounts (lazy)
    expect(ready_page.locator("#IONPI19-table")).to_be_visible(timeout=TIMEOUT)


def test_summary_weights_align_with_columns(ready_page: Page) -> None:
    """Weight boxes stay centred under their table columns on a category page.

    Regression guard for the fixed-width summary table vs stretching weight-grid
    misalignment: on a few-column page with a wide viewport the ``width:100%``
    weight grid used to stretch past the (non-stretching) table and drift the
    boxes to the right (reported on Molecular Crystals).
    """
    # A wide viewport maximises the surplus width the bug fed on.
    ready_page.set_viewport_size({"width": 1600, "height": 1000})
    _goto_ionpi19(ready_page)
    card = ready_page.locator(".mlpeg-summary-card")
    expect(card.locator(".mlpeg-scoring-grid input").first).to_be_visible(
        timeout=TIMEOUT
    )

    # Compare the centre-x of every weight input to its metric column header. The
    # grid tracks and the table columns share a template, so the Nth metric input
    # must sit under the Nth metric header (skip hide / MLIP / link / Score — no
    # weights).
    result = ready_page.evaluate(
        """() => {
            const card = document.querySelector('.mlpeg-summary-card');
            const grid = card && card.querySelector('.mlpeg-scoring-grid');
            const table = card && card.querySelector('table');
            if (!grid || !table) return {error: 'grid or table not found'};
            const headers = [];
            table.querySelectorAll('th[data-dash-column]').forEach((th) => {
                const col = th.getAttribute('data-dash-column');
                if (col === 'hide' || col === 'MLIP' || col === 'link'
                        || col === 'Score') return;
                const r = th.getBoundingClientRect();
                if (r.width > 0) headers.push(r.left + r.width / 2);
            });
            const inputs = [];
            grid.querySelectorAll('input').forEach((inp) => {
                const r = inp.getBoundingClientRect();
                if (r.width > 0) inputs.push(r.left + r.width / 2);
            });
            if (!inputs.length) return {error: 'no weight inputs found'};
            if (headers.length !== inputs.length) {
                return {error: 'header/input count mismatch: '
                        + headers.length + ' vs ' + inputs.length};
            }
            let max = 0;
            for (let i = 0; i < inputs.length; i++) {
                max = Math.max(max, Math.abs(inputs[i] - headers[i]));
            }
            return {max: max, count: inputs.length};
        }"""
    )
    assert "error" not in result, result.get("error")
    # A few px covers sub-pixel rounding and borders; the bug drifts tens of px.
    assert result["max"] <= 6, (
        f"weight inputs misaligned with columns by up to {result['max']}px"
    )


def test_cell_click_detail_not_clipped(ready_page: Page) -> None:
    """Clicking a cell shows detail that the benchmark card no longer clips.

    Regression guard for ``.mlpeg-bench-card { overflow: hidden }`` clipping the
    injected detail plot / structure viewer at the card edge.
    """
    _goto_ionpi19(ready_page)
    # IONPI19 plots the scatter into its figure placeholder on a MAE-cell click.
    cell = ready_page.locator('#IONPI19-table td[data-dash-column="MAE"]').first
    expect(cell).to_be_visible(timeout=TIMEOUT)
    cell.click()

    ready_page.wait_for_function(
        "document.getElementById('IONPI19-figure-placeholder')"
        "?.querySelector('.js-plotly-plot') !== null",
        timeout=TIMEOUT,
    )

    result = ready_page.evaluate(
        """() => {
            const ph = document.getElementById('IONPI19-figure-placeholder');
            const card = ph && ph.closest('.mlpeg-bench-card');
            if (!ph || !card) return {error: 'placeholder or card not found'};
            return {
                height: ph.offsetHeight,
                cardOverflow: getComputedStyle(card).overflow,
            };
        }"""
    )
    assert "error" not in result, result.get("error")
    assert result["height"] > 0, "detail plot rendered with zero height"
    assert result["cardOverflow"] != "hidden", (
        "benchmark card still clips detail (overflow: hidden)"
    )


def test_point_click_keeps_plot_above_structure(ready_page: Page) -> None:
    """Clicking a scatter point never collapses the plot over the structure viewer.

    A responsive ``dcc.Graph`` sizes itself to ``height: 100%`` of its container
    when the click-highlight callback re-renders it. With no height on that
    container the graph box collapsed to 0, so the 450px figure overflowed and
    covered (cropped) the WEAS viewer injected below it.
    """
    ready_page.set_viewport_size({"width": 1400, "height": 1000})
    _goto_ionpi19(ready_page)
    cell = ready_page.locator('#IONPI19-table td[data-dash-column="MAE"]').first
    expect(cell).to_be_visible(timeout=TIMEOUT)
    cell.click()
    point = ready_page.locator("#IONPI19-figure-placeholder .scatterlayer .point").first
    expect(point).to_be_attached(timeout=TIMEOUT)
    point.click(force=True)
    expect(ready_page.locator("#IONPI19-struct-placeholder iframe")).to_be_attached(
        timeout=TIMEOUT
    )
    # The highlight ring is added by a clientside callback; give it a frame.
    ready_page.wait_for_timeout(500)

    result = ready_page.evaluate(
        """() => {
            const graph = document.querySelector(
                '#IONPI19-figure-placeholder .dash-graph');
            const svg = graph.querySelector('.main-svg');
            const viewer = document.querySelector('#IONPI19-struct-placeholder');
            return {
                graph: graph.getBoundingClientRect().height,
                svgBottom: svg.getBoundingClientRect().bottom,
                viewerTop: viewer.getBoundingClientRect().top,
            };
        }"""
    )
    assert result["graph"] > 0, "plot box collapsed to zero height"
    assert result["svgBottom"] <= result["viewerTop"] + 1, (
        f"plot overlaps the structure viewer: {result}"
    )


def test_hover_tooltip_shows_fully_in_viewport(ready_page: Page) -> None:
    """DataTable hover tooltips are re-presented at body level, unclipped.

    The native Dash tooltip is trapped inside the horizontally-scrolling table
    wrapper (and hidden outright near cell edges); tooltip_portal.js mirrors it
    into a viewport-fixed card. Every table's Score header carries a description
    tooltip, so hovering it must surface that card fully within the viewport.
    """
    _goto_ionpi19(ready_page)
    # The asset marks <html> once it has wired up.
    ready_page.wait_for_function(
        "document.documentElement.classList.contains('mlpeg-tooltip-js')",
        timeout=TIMEOUT,
    )
    header = ready_page.locator('#IONPI19-table th[data-dash-column="Score"]')
    expect(header).to_be_visible(timeout=TIMEOUT)
    header.hover()

    portal = ready_page.locator(".mlpeg-tooltip-portal.is-visible")
    expect(portal).to_be_visible(timeout=TIMEOUT)
    assert (portal.inner_text() or "").strip(), "tooltip portal rendered empty"

    # Fully inside the viewport (1px tolerance for sub-pixel rounding).
    box = portal.bounding_box()
    assert box is not None, "tooltip portal has no bounding box"
    viewport = ready_page.evaluate(
        "() => ({ w: window.innerWidth, h: window.innerHeight })"
    )
    assert box["x"] >= -1, f"tooltip clipped at left edge: {box}"
    assert box["y"] >= -1, f"tooltip clipped at top edge: {box}"
    assert box["x"] + box["width"] <= viewport["w"] + 1, (
        f"tooltip overflows right edge: {box} vw={viewport['w']}"
    )
    assert box["y"] + box["height"] <= viewport["h"] + 1, (
        f"tooltip overflows bottom edge: {box} vh={viewport['h']}"
    )


def test_hover_tooltip_adds_no_vertical_scroll(ready_page: Page) -> None:
    """Hovering a model never gives the table wrapper a vertical scrollbar.

    The wrapper's overflow-x:auto forces overflow-y to auto too, so Dash's native
    tooltip must be removed from layout (not just made invisible) or a tall one,
    on the last row, extends the wrapper's scroll area below the table.
    """
    # Tall enough that Dash drops the last row's tooltip below the cell (at the
    # default 720px it flips above, staying inside the table, and hides the bug).
    ready_page.set_viewport_size({"width": 1400, "height": 1000})
    _goto_ionpi19(ready_page)
    ready_page.wait_for_function(
        "document.documentElement.classList.contains('mlpeg-tooltip-js')",
        timeout=TIMEOUT,
    )
    cell = ready_page.locator('#IONPI19-table td[data-dash-column="MLIP"]').last
    expect(cell).to_be_visible(timeout=TIMEOUT)
    cell.hover()
    expect(ready_page.locator(".mlpeg-tooltip-portal.is-visible")).to_be_visible(
        timeout=TIMEOUT
    )

    overflow = cell.evaluate(
        """(td) => {
            const wrap = td.closest('.mlpeg-table-scroll');
            return wrap.scrollHeight - wrap.clientHeight;
        }"""
    )
    assert overflow <= 0, f"table wrapper scrolls vertically by {overflow}px"


def test_click_pins_info_card(ready_page: Page) -> None:
    """Clicking a body cell pins its info card so it persists and stays interactive.

    A transient hover card vanishes on mouse-out; a pinned one must stay open (so
    its text can be moused over, selected and copied) until dismissed.
    """
    _goto_ionpi19(ready_page)
    ready_page.wait_for_function(
        "document.documentElement.classList.contains('mlpeg-tooltip-js')",
        timeout=TIMEOUT,
    )
    # Every model row carries a level-of-theory tooltip on its MLIP cell.
    cell = ready_page.locator('#IONPI19-table td[data-dash-column="MLIP"]').first
    expect(cell).to_be_visible(timeout=TIMEOUT)
    _settle(cell)  # wait out the post-load reflow so the cell stops moving

    # Pin, retrying the hover/click pair rather than sleeping between them.
    #
    # Dash can re-render between hover and click. Retry the pair if neither
    # its native tooltip nor the portal's same-cell content is available yet.
    #
    # The click itself is dispatched directly rather than via a real pointer
    # click: once the card is on screen it can land over its own anchor (a tall
    # card near the foot of a short viewport is clamped upwards), and
    # Playwright's hit-target check then waits for a cell that can never receive
    # the pointer. The hover is a genuine one, so Dash's tooltip really is
    # rendered; only the click bypasses hit-testing.
    pinned = ready_page.locator(".mlpeg-tooltip-portal.is-pinned")
    for _attempt in range(5):
        cell.hover()
        ready_page.wait_for_selector(
            ".mlpeg-tooltip-portal.is-visible", timeout=TIMEOUT
        )
        # A visible portal can cover its anchor and make Dash clear the native
        # tooltip. Pin the displayed content without waiting on that hidden node.
        cell.evaluate("cell => cell.click()")
        if pinned.count() and pinned.is_visible():
            break
        ready_page.wait_for_timeout(250)
    else:
        raise AssertionError(
            "clicking the cell never pinned the info card (5 attempts); "
            "tooltip_portal.pin() found no Dash tooltip content to pin"
        )

    expect(pinned).to_be_visible(timeout=TIMEOUT)

    # Move the pointer well away: a transient card would vanish; a pinned one stays.
    ready_page.mouse.move(20, 820)
    ready_page.wait_for_timeout(400)
    expect(pinned).to_be_visible()

    # The × dismisses it.
    ready_page.locator(".mlpeg-tooltip-close").click()
    expect(ready_page.locator(".mlpeg-tooltip-portal.is-visible")).to_have_count(
        0, timeout=TIMEOUT
    )


def test_card_toggle_updates_aria_expanded(ready_page: Page) -> None:
    """Collapsing and expanding a card must keep ``aria-expanded`` truthful.

    The attribute is baked in when the card is built, so a toggle that only
    swapped the className left assistive tech announcing the opposite state.
    """
    _goto_ionpi19(ready_page)
    header = ready_page.locator(".mlpeg-bench-header").first
    _settle(header)
    expect(header).to_have_attribute("aria-expanded", "true", timeout=TIMEOUT)

    header.click()  # collapse
    expect(ready_page.locator("#IONPI19-table")).to_have_count(0, timeout=TIMEOUT)
    expect(header).to_have_attribute("aria-expanded", "false", timeout=TIMEOUT)

    header.click()  # expand again
    expect(ready_page.locator("#IONPI19-table")).to_be_visible(timeout=TIMEOUT)
    expect(header).to_have_attribute("aria-expanded", "true", timeout=TIMEOUT)


def test_reference_free_selection(ready_page):
    """Older extensivity results can be selected independently of reference data."""
    page = ready_page
    page.locator("#reference-summary").click()
    page.locator("#reference-picker").click()
    page.get_by_role("button", name="Deselect All", exact=True).click()
    page.get_by_role("option", name=re.compile(r"^Reference-free \(")).get_by_role(
        "checkbox"
    ).press("Space")
    page.keyboard.press("Escape")
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 1 metric across 1 benchmark",
            "Nonzero weight: 1 metric across 1 benchmark",
        ]
    )
    page.locator("#reference-apply").click()
    expect(page.locator("#reference-summary")).to_contain_text("Reference-free")
