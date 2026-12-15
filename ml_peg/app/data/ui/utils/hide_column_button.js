/* Make the per-row "hide model" control a real button.
 *
 * DataTable renders the column as an ordinary cell: `tabindex="-1"`, no name,
 * and a glyph drawn in CSS (hide_column.css), so the control is unreachable
 * and unannounced for anyone not using a mouse. Hiding a model stays possible
 * from the "Visible models" dropdown, but the ✕ a sighted keyboard user can
 * see should be usable too.
 *
 * A transparent <button> is laid over each cell rather than the cell being
 * given a role: the button is focusable and Enter/Space activate it natively,
 * and the click that follows bubbles to the cell, where Dash turns it into the
 * `active_cell` the hide callback already reads. No Python, and no row data —
 * a "hide" key in a row dict would be scored as a metric.
 *
 * Dash owns this DOM, so the buttons are (re)applied from a MutationObserver:
 * React reuses cell nodes when rows are reordered or filtered, which would
 * otherwise leave a button naming a model that has moved elsewhere.
 */
(function () {
    // The data tarball can ship an older flat copy, registering this twice.
    if (window.__mlpegHideColumnButton) {
        return;
    }
    window.__mlpegHideColumnButton = true;

    var CELL = '.dash-table-container td[data-dash-column="hide"]';
    var pending = false;

    function modelFor(cell) {
        var row = cell.parentElement;
        var name = row && row.querySelector('td[data-dash-column="MLIP"]');
        return name ? name.textContent.trim() : "";
    }

    function sync(cell) {
        var holder = cell.querySelector(".dash-cell-value");
        if (!holder) {
            return;
        }
        var button = holder.querySelector("button.mlpeg-hide");
        if (!button) {
            button = document.createElement("button");
            button.type = "button";
            button.className = "mlpeg-hide";
            holder.appendChild(button);
        }
        var model = modelFor(cell);
        var label = model ? "Hide " + model : "Hide this model";
        if (button.getAttribute("aria-label") !== label) {
            button.setAttribute("aria-label", label);
        }
        // hide_disabled_style dims the cell inline when one model is left; the
        // callback refuses the click, so the button should refuse the focus.
        var refused = parseFloat(cell.style.opacity || "1") < 1;
        if (button.disabled !== refused) {
            button.disabled = refused;
        }
    }

    function pass() {
        pending = false;
        var cells = document.querySelectorAll(CELL);
        for (var i = 0; i < cells.length; i++) {
            sync(cells[i]);
        }
    }

    function schedule() {
        if (pending) {
            return;
        }
        pending = true;
        window.requestAnimationFrame(pass);
    }

    function touchesTable(record) {
        var target =
            record.target.nodeType === 1
                ? record.target
                : record.target.parentElement;
        if (!target || !target.closest) {
            return false;
        }
        if (target.closest(".dash-table-container")) {
            return true;
        }
        // A redrawing figure churns through SVG that can hold no table; a few
        // parent hops to find that out beat scanning everything it added.
        if (target.closest(".js-plotly-plot")) {
            return false;
        }
        // A whole page (and its tables) arriving, rather than rows changing.
        for (var i = 0; i < record.addedNodes.length; i++) {
            var node = record.addedNodes[i];
            if (
                node.nodeType === 1 &&
                (node.matches(".dash-table-container") ||
                    node.querySelector(".dash-table-container"))
            ) {
                return true;
            }
        }
        return false;
    }

    new MutationObserver(function (records) {
        for (var i = 0; i < records.length; i++) {
            if (touchesTable(records[i])) {
                schedule();
                return;
            }
        }
    }).observe(document.body, {
        childList: true,
        subtree: true,
        // Reordered rows are a text change in place, not a new node.
        characterData: true
    });

    schedule();
})();
