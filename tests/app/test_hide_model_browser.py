"""Browser tests for the per-row "hide model" control.

The unit tests in ``test_hide_model`` cover the selection arithmetic; what can
only be checked in a real browser is what the control looks like (the glyph is
drawn in CSS, not in the row data) and how Dash's own keyboard handling reaches
it (``active_cell`` is written by arrow keys as well as by clicks).
"""

from __future__ import annotations

from playwright.sync_api import Page, expect

TIMEOUT = 60_000

HIDE_CELL = '#summary-table td[data-dash-column="hide"]'
MLIP_CELL = '#summary-table td[data-dash-column="MLIP"]'


def _selected_models(page: Page) -> list[str]:
    """
    Read the global model selection the hide control writes.

    Parameters
    ----------
    page
        Playwright page with the app loaded.

    Returns
    -------
    list[str]
        Models currently selected, as stored in ``selected-models-store``.
    """
    page.wait_for_function(
        "() => sessionStorage.getItem('selected-models-store') !== null"
    )
    return page.evaluate("JSON.parse(sessionStorage.getItem('selected-models-store'))")


def test_hide_control_draws_a_glyph(ready_page: Page) -> None:
    """Each hide cell shows the ✕; the column carries no row data to show it."""
    cell = ready_page.locator(HIDE_CELL).first
    expect(cell).to_be_visible(timeout=TIMEOUT)
    glyph = ready_page.evaluate(
        """() => {
            const cell = document.querySelector(
                '#summary-table td[data-dash-column="hide"] .dash-cell-value');
            const after = window.getComputedStyle(cell, '::after').content;
            return {text: cell.textContent.trim(), after: after};
        }"""
    )
    assert glyph["text"] == "", "the hide column should hold no row data"
    assert glyph["after"] not in ("none", "normal", '""'), (
        f"no glyph drawn in the hide column (::after content is {glyph['after']})"
    )


def test_clicking_the_control_hides_that_model(ready_page: Page) -> None:
    """The baseline the keyboard tests below rely on: a click still hides."""
    expect(ready_page.locator(MLIP_CELL).first).to_be_visible(timeout=TIMEOUT)
    before = _selected_models(ready_page)
    hidden = ready_page.locator(MLIP_CELL).first.inner_text().strip()
    ready_page.locator(HIDE_CELL).first.click()
    ready_page.wait_for_function(
        "model => !JSON.parse(sessionStorage.getItem('selected-models-store'))"
        ".includes(model)",
        arg=hidden,
    )
    assert sorted(_selected_models(ready_page)) == sorted(set(before) - {hidden})


def test_arrow_key_into_the_hide_column_hides_nothing(ready_page: Page) -> None:
    """Arrow keys move focus; only a click on the control may hide a model."""
    cell = ready_page.locator(MLIP_CELL).first
    expect(cell).to_be_visible(timeout=TIMEOUT)
    before = _selected_models(ready_page)
    cell.click()
    ready_page.keyboard.press("ArrowLeft")
    ready_page.wait_for_timeout(500)
    assert _selected_models(ready_page) == before


def test_arrow_key_after_a_hide_does_not_error(ready_page: Page) -> None:
    """The ``active_cell`` left behind by a hide must survive keyboard nav.

    Hiding writes a consumed-event marker back to ``active_cell``; Dash reads
    that marker on the next arrow key and must not be handed coordinates it
    cannot resolve to a cell.
    """
    errors: list[str] = []
    ready_page.on("pageerror", lambda exc: errors.append(str(exc)))
    expect(ready_page.locator(MLIP_CELL).first).to_be_visible(timeout=TIMEOUT)
    hidden = ready_page.locator(MLIP_CELL).first.inner_text().strip()
    ready_page.locator(HIDE_CELL).first.click()
    ready_page.wait_for_function(
        "model => !JSON.parse(sessionStorage.getItem('selected-models-store'))"
        ".includes(model)",
        arg=hidden,
    )
    after_hide = _selected_models(ready_page)
    for key in ("ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight"):
        ready_page.keyboard.press(key)
        ready_page.wait_for_timeout(100)
    assert not errors, f"keyboard navigation raised: {errors}"
    assert _selected_models(ready_page) == after_hide
