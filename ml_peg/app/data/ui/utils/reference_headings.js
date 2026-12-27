/* Dash renders a flat list of checkbox labels. Insert family headings beside
 * those labels, inside the measured row so the virtual list includes their height. */
(function () {
    function attach() {
        const picker = document.getElementById("reference-picker");
        if (!picker) return false;
        const wrapper = picker.closest(".dash-dropdown-wrapper");
        if (!wrapper) return false;

        function updateHeadings() {
            // Dash can remove trailing options while keeping their headings.
            for (const heading of wrapper.querySelectorAll(".mlpeg-reference-heading")) {
                if (!heading.nextElementSibling?.matches(".dash-dropdown-option")) {
                    heading.remove();
                }
            }
            let previousFamily;
            for (const option of wrapper.querySelectorAll(".dash-dropdown-option")) {
                const family = option.querySelector("[data-reference-family]")
                    ?.dataset.referenceFamily;
                const previous = option.previousElementSibling;
                const heading = previous?.classList.contains("mlpeg-reference-heading")
                    ? previous : null;
                if (family && family !== previousFamily) {
                    if (!heading) {
                        const title = document.createElement("h3");
                        title.className = "mlpeg-reference-heading";
                        title.textContent = family;
                        option.before(title);
                    } else if (heading.textContent !== family) {
                        heading.textContent = family;
                    }
                } else {
                    heading?.remove();
                }
                previousFamily = family;
            }
        }

        // Opening, searching and scrolling can each replace the mounted rows.
        new MutationObserver(updateHeadings).observe(wrapper, {
            subtree: true, childList: true, attributes: true,
            attributeFilter: ["data-reference-family"]
        });
        updateHeadings();
        return true;
    }

    if (!attach()) {
        const mount = new MutationObserver(() => {
            if (attach()) mount.disconnect();
        });
        mount.observe(document.documentElement, {subtree: true, childList: true});
    }
})();
