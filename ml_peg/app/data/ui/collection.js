// Stage edits locally. Only Apply sends a new suite through the scoring callbacks.
window.dash_clientside = window.dash_clientside || {};
window.dash_clientside.suite = {
  closePicker() {
    document.querySelector(".mlpeg-suite-dialog[open]")?.close();
  },

  browse(clicks, catalog, selection) {
    const unchanged = window.dash_clientside.no_update;
    if (!clicks) return unchanged;

    const picked = new Set(selection);
    const names = catalog.flatMap((group) => group.names);
    const element = (tag, text = "", className = "") => {
      const node = document.createElement(tag);
      node.textContent = text;
      node.className = className;
      return node;
    };
    const button = (text, action, className = "mlpeg-collection-btn") => {
      const node = element("button", text, className);
      node.type = "button";
      node.onclick = action;
      return node;
    };
    const dialog = element("dialog", "", "mlpeg-suite-dialog");
    const header = element("header");
    const title = element("h2");
    title.id = "suite-dialog-title";
    dialog.setAttribute("aria-labelledby", title.id);
    const close = button("×", () => dialog.close(), "suite-close");
    close.setAttribute("aria-label", "Cancel");
    const search = element("input", "", "mlpeg-search-input suite-search");
    search.type = "search";
    search.placeholder = "Search categories and benchmarks…";
    search.setAttribute("aria-label", "Search categories and benchmarks");
    search.oninput = filterCatalog;
    const body = element("div", "", "suite-body");
    const footer = element("footer");
    const count = element("strong");
    count.setAttribute("aria-live", "polite");
    const clear = button("Clear all", () => {
      picked.clear();
      refresh();
    }, "suite-text");
    const apply = button("Apply selection", () => dialog.close("apply"),
      "mlpeg-collection-btn mlpeg-collection-btn--primary");
    footer.append(count, clear, apply);
    dialog.append(header, body, footer);
    document.body.append(dialog);

    let refresh;
    const updateCount = () => {
      count.textContent = picked.size + " selected";
      clear.disabled = !picked.size;
    };

    function overview(previous) {
      title.textContent = "Browse by category";
      if (!search.isConnected) header.replaceChildren(title, search, close);
      body.className = "suite-body suite-grid";
      const cards = catalog.map((group) => {
        const card = button("", () => detail(group), "suite-category");
        if (group.icon) {
          const image = element("img");
          image.src = group.icon;
          image.alt = "";
          card.append(image);
        }
        const badge = element("span", group.names.length, "suite-count");
        card.append(element("strong", group.title), badge);
        return { card, group };
      });
      refresh = () => {
        updateCount();
        for (const {card, group} of cards) {
          const n = group.names.filter((name) => picked.has(name)).length;
          card.classList.toggle("has-selection", n > 0);
          card.setAttribute("aria-label",
            group.title + ", " + group.names.length + (group.names.length === 1 ? " benchmark, " : " benchmarks, ") + n + " selected");
        }
      };
      body.replaceChildren(...cards.map(({card}) => card));
      refresh();
      if (previous) cards.find(({group}) => group === previous).card.focus();
    }

    function options(names) {
      const list = element("div", "", "suite-options");
      names.forEach((name) => {
        const label = element("label");
        const input = element("input");
        input.type = "checkbox";
        input.value = name;
        input.onchange = () => {
          if (input.checked) picked.add(name);
          else picked.delete(name);
          refresh();
        };
        label.append(input, name);
        list.append(label);

      });
      return list;
    }

    function filterCatalog() {
      const terms = search.value.trim().toLowerCase().split(/\s+/);
      if (!terms[0]) {
        dialog.style.height = "";
        overview();
        search.focus();
        return;
      }
      // Keep the field in place as the result list shrinks.
      dialog.style.height ||= dialog.offsetHeight + "px";
      body.className = "suite-body suite-results";
      body.replaceChildren();
      body.scrollTop = 0;
      for (const group of catalog) {
        const matches = group.names.filter((name) => {
          const text = (group.title + " " + name).toLowerCase();
          return terms.every((term) => text.includes(term));
        });
        if (matches.length) {
          body.append(element("h3", group.title), options(matches));
        }
      }
      if (!body.childElementCount) {
        body.append(element("p", "No matching categories or benchmarks."));
      }
      refresh = () => {
        updateCount();
        for (const input of body.querySelectorAll("input")) {
          input.checked = picked.has(input.value);
        }
      };
      refresh();
    }

    function detail(group) {
      const back = button("← Categories", () => overview(group), "suite-text");
      title.textContent = group.title;
      header.replaceChildren(back, title, close);
      body.className = "suite-body";
      const all = button("", () => {
        const remove = group.names.every((name) => picked.has(name));
        for (const name of group.names) {
          if (remove) picked.delete(name);
          else picked.add(name);
        }
        refresh();
      });
      const list = options(group.names);
      const inputs = [...list.querySelectorAll("input")];
      refresh = () => {
        updateCount();
        for (const input of inputs) input.checked = picked.has(input.value);
        all.textContent = inputs.every((input) => input.checked)
          ? "Clear category" : "Select all in category";
      };
      body.replaceChildren(all, list);
      body.scrollTop = 0;
      refresh();
      back.focus();
    }

    overview();
    dialog.showModal();
    return new Promise((resolve) => {
      dialog.onclose = () => {
        dialog.remove();
        resolve(dialog.returnValue === "apply"
          ? names.filter((name) => picked.has(name)) : unchanged);
      };
    });
  },
};

// Dash replaces the chip list asynchronously. Only restore focus when the
// activated chip was removed and the user hasn't focused another control.
document.addEventListener("click", (event) => {
  const chip = event.target.closest?.(".mlpeg-suite-chip");
  if (!chip || document.activeElement !== chip) return;

  const picker = chip.parentElement;
  const position = Array.from(picker.children).indexOf(chip);
  const observer = new MutationObserver(() => {
    observer.disconnect();
    if (chip.isConnected || !picker.isConnected) return;
    if (document.activeElement !== document.body) return;
    const next = picker.children[position] || picker.lastElementChild;
    (next || document.getElementById("collection-browse"))?.focus();
  });
  observer.observe(picker, { childList: true });
});
