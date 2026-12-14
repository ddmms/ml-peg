/* Keep Dash's keyboard cell navigation out of the "hide model" column.
 *
 * DataTable writes `active_cell` for arrow/Tab/Enter navigation exactly as it
 * does for a click, and the hide callback (register_callbacks.py) cannot tell
 * the two apart: an ArrowLeft out of the model-name column would land on the
 * control and silently hide that model. Dash offers no per-column opt-out, so
 * the keys are intercepted here, before React's handler on the table.
 *
 * Enter and Tab need a second rule. Inside a multi-cell selection they cycle
 * through it rather than stepping one cell, so a selection shift-clicked
 * across the control wraps onto it from a cell that is nowhere near it.
 *
 * The same handler covers the marker a consumed hide click leaves behind
 * (HIDE_CELL_CONSUMED): it is deliberately not a rendered cell, and Dash's
 * `switchCell` would dereference its coordinates and throw instead of moving
 * focus. No cell carrying the "focused" class means there is nothing to
 * navigate from, which is what Dash itself assumes when `active_cell` is unset.
 *
 * Two ways to intercept, and the difference matters. `suppress` keeps the key
 * from Dash but leaves the browser's own handling alone, so Tab still moves
 * focus and Enter still follows a link. `block` additionally cancels the
 * default, and is only for keys whose default would do nothing useful anyway.
 * Dash reaches for the second everywhere — `switchCell` cancels the event
 * before it checks whether any cell is active — which is what strands focus
 * on the first control it lands on inside a table.
 */
(function () {
    // The data tarball can ship an older flat copy, registering this twice.
    if (window.__mlpegHideColumnKeys) {
        return;
    }
    window.__mlpegHideColumnKeys = true;

    var NAV_KEYS = {
        ArrowLeft: true,
        ArrowRight: true,
        ArrowUp: true,
        ArrowDown: true,
        Enter: true,
        Tab: true
    };
    var INTERACTIVE = "a[href], button, input, select, textarea";
    var HIDE = "hide";

    function suppress(e) {
        e.stopPropagation();
    }

    function block(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    document.addEventListener(
        "keydown",
        function (e) {
            if (!NAV_KEYS[e.key]) {
                return;
            }
            var target = e.target;
            if (!target || !target.closest) {
                return;
            }
            var container = target.closest(".dash-table-container");
            if (!container) {
                return;
            }
            // Anything in a cell that handles its own keys — the docs link,
            // the hide control itself (hide_column_button.js) — owns them.
            if (target.closest(INTERACTIVE)) {
                suppress(e);
                return;
            }
            // Only cell focus navigates; leave any input in the table alone.
            if (!target.closest("td.dash-cell") && target !== container) {
                return;
            }

            var active = container.querySelector("td.dash-cell.focused");
            if (!active) {
                // Nothing to navigate from, so nothing to cancel either.
                suppress(e);
                return;
            }
            // Cycling keys, in a selection the control is part of: the wrap
            // lands on it whatever cell is active.
            if (
                (e.key === "Enter" || e.key === "Tab") &&
                container.querySelectorAll("td.dash-cell.cell--selected").length >
                    1 &&
                container.querySelector(
                    'td.dash-cell.cell--selected[data-dash-column="hide"]'
                )
            ) {
                if (e.key === "Tab") {
                    suppress(e);
                } else {
                    block(e);
                }
                return;
            }
            if (active.getAttribute("data-dash-column") === HIDE) {
                // Moving off the control is fine; moving within it would hide
                // the next row's model.
                if (e.key !== "ArrowRight" && e.key !== "Tab") {
                    block(e);
                }
                return;
            }
            if (e.key === "ArrowLeft") {
                var prev = active.previousElementSibling;
                if (prev && prev.getAttribute("data-dash-column") === HIDE) {
                    block(e);
                }
            }
        },
        true
    );
})();
