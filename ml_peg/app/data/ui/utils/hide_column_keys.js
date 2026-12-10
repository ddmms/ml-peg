/* Keep Dash's keyboard cell navigation out of the "hide model" column.
 *
 * DataTable writes `active_cell` for arrow/Tab/Enter navigation exactly as it
 * does for a click, and the hide callback (register_callbacks.py) cannot tell
 * the two apart: an ArrowLeft out of the model-name column would land on the
 * control and silently hide that model. Dash offers no per-column opt-out, so
 * the keys are intercepted here, before React's handler on the table.
 *
 * The same handler covers the marker a consumed hide click leaves behind
 * (HIDE_CELL_CONSUMED): it is deliberately not a rendered cell, and Dash's
 * `switchCell` would dereference its coordinates and throw instead of moving
 * focus. No cell carrying the "focused" class means there is nothing to
 * navigate from, which is what Dash itself assumes when `active_cell` is unset.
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
    var HIDE = "hide";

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
            // Only cell focus navigates; leave any input in the table alone.
            if (!target.closest("td.dash-cell") && target !== container) {
                return;
            }

            var active = container.querySelector("td.dash-cell.focused");
            if (!active) {
                block(e);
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
