"""Browser tests for the per-row "hide model" control.

The unit tests in ``test_hide_model`` cover the selection arithmetic. What only
a real browser can show is everything the control is made of outside Python:
the glyph (CSS, not row data), the button that makes it focusable and operable
(hide_column_button.js), and the keys Dash would otherwise turn into a hide of
its own, since ``active_cell`` is written by navigation as well as by clicks.
"""

from __future__ import annotations

from playwright.sync_api import Page, expect
import pytest

TIMEOUT = 60_000

HIDE_CELL = '#summary-table td[data-dash-column="hide"]'
MLIP_CELL = '#summary-table td[data-dash-column="MLIP"]'
HIDE_BUTTON = f"{HIDE_CELL} button.mlpeg-hide"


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


def test_control_is_a_named_focusable_button(ready_page: Page) -> None:
    """The cell Dash renders is nameless and `tabindex="-1"`; the overlay is not."""
    expect(ready_page.locator(MLIP_CELL).first).to_be_visible(timeout=TIMEOUT)
    model = ready_page.locator(MLIP_CELL).first.inner_text().strip()
    button = ready_page.locator(f"{HIDE_CELL} button.mlpeg-hide").first
    expect(button).to_have_attribute("aria-label", f"Hide {model}", timeout=TIMEOUT)
    tab_index = ready_page.evaluate(
        """() => document.querySelector(
            '#summary-table td[data-dash-column="hide"] button.mlpeg-hide').tabIndex"""
    )
    assert tab_index >= 0, "the control must be reachable in the tab order"


@pytest.mark.parametrize("key", ["Enter", "Space"])
def test_keyboard_activation_hides_that_model(ready_page: Page, key: str) -> None:
    """Both activation keys hide the focused control's model, as a click does."""
    expect(ready_page.locator(MLIP_CELL).first).to_be_visible(timeout=TIMEOUT)
    before = _selected_models(ready_page)
    hidden = ready_page.locator(MLIP_CELL).first.inner_text().strip()
    button = ready_page.locator(HIDE_BUTTON).first
    expect(button).to_have_attribute("aria-label", f"Hide {hidden}", timeout=TIMEOUT)
    button.focus()
    ready_page.keyboard.press(key)
    ready_page.wait_for_function(
        "model => !JSON.parse(sessionStorage.getItem('selected-models-store'))"
        ".includes(model)",
        arg=hidden,
    )
    assert sorted(_selected_models(ready_page)) == sorted(set(before) - {hidden})


def test_control_refuses_the_last_visible_model(ready_page: Page) -> None:
    """Hiding the last model would blank every table, so the control goes off."""
    cell = ready_page.locator(MLIP_CELL).first
    expect(cell).to_be_visible(timeout=TIMEOUT)
    only = cell.inner_text().strip()
    # Writing the store the model filter writes: the fixture carries 60 models,
    # and driving the dropdown down to one would test the dropdown, not this.
    ready_page.evaluate(
        "model => window.dash_clientside.set_props("
        "'selected-models-store', {data: [model]})",
        only,
    )
    expect(ready_page.locator(HIDE_BUTTON).first).to_be_disabled(timeout=TIMEOUT)


def test_control_renames_itself_when_rows_change(ready_page: Page) -> None:
    """React reuses the cell nodes, so a stale name would outlive its row."""
    expect(ready_page.locator(MLIP_CELL).first).to_be_visible(timeout=TIMEOUT)
    hidden = ready_page.locator(MLIP_CELL).first.inner_text().strip()
    ready_page.locator(HIDE_CELL).first.click()
    ready_page.wait_for_function(
        "model => !JSON.parse(sessionStorage.getItem('selected-models-store'))"
        ".includes(model)",
        arg=hidden,
    )
    # The store drops the model before the tables redraw.
    ready_page.wait_for_function(
        """model => {
            const first = document.querySelector(
                '#summary-table td[data-dash-column="MLIP"]');
            return first && first.textContent.trim() !== model;
        }""",
        arg=hidden,
    )
    promoted = ready_page.locator(MLIP_CELL).first.inner_text().strip()
    expect(ready_page.locator(HIDE_BUTTON).first).to_have_attribute(
        "aria-label", f"Hide {promoted}", timeout=TIMEOUT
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


def test_tab_cycling_a_selection_hides_nothing(ready_page: Page) -> None:
    """Shift-click spans a selection; Tab cycles within it, back to column 0.

    Dash cycles an Enter/Tab inside a multi-cell selection rather than moving
    one cell, so a selection reaching the hide column wraps onto the control
    without the user ever navigating there.
    """
    mlip = ready_page.locator(MLIP_CELL).first
    expect(mlip).to_be_visible(timeout=TIMEOUT)
    before = _selected_models(ready_page)
    mlip.click()
    ready_page.locator(HIDE_CELL).first.click(modifiers=["Shift"])
    for key in ("Tab", "Enter"):
        ready_page.keyboard.press(key)
        ready_page.wait_for_timeout(400)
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
