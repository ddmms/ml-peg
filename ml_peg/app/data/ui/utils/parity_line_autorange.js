/* Keep a parity plot's y=x guide inside the visible data.

The guide is written into the figure at analysis time spanning every model, and
both axes are clipped to the span it covers, so on their own they hold the axes
at the full range and hiding a model with the legend changes nothing. Moving the
guide and the clip together lets Plotly autorange to the current selection. */
(function () {
  "use strict";

  // Matches the padding applied when the guide is first built.
  const PAD_FRACTION = 0.05;
  const PARITY_LINE_NAME = "__parity_line__";

  // Prefer the explicit tag used by the shared parity-plot builders. The
  // geometric fallback keeps older, already-generated figure JSON working.
  function parityLineIndex(traces) {
    const taggedIndex = traces.findIndex(
      (trace) => trace.name === PARITY_LINE_NAME
    );
    if (taggedIndex >= 0) return taggedIndex;

    for (let i = 0; i < traces.length; i++) {
      const trace = traces[i];
      if (trace.mode !== "lines" || !trace.x || !trace.y) continue;
      // The guide is always hidden from the legend; requiring that keeps a
      // genuine two-point data series from being rescaled away.
      if (trace.showlegend !== false) continue;
      if (trace.x.length !== 2 || trace.y.length !== 2) continue;
      if (trace.x[0] === trace.y[0] && trace.x[1] === trace.y[1]) return i;
    }
    return -1;
  }

  function isFiniteNumber(value) {
    return typeof value === "number" && isFinite(value);
  }

  // Half-widths of a trace's error bars on one axis, or null if there are none
  // to include. Matches _trace_extent_values in plot_helpers.py: only symmetric
  // error bars given as data arrays, which is what the plotting decorators write.
  function errorHalfWidths(error) {
    if (!error || error.visible === false) return null;
    if (error.type !== undefined && error.type !== null && error.type !== "data") {
      return null;
    }
    const halfWidths = error.array;
    return Array.isArray(halfWidths) || ArrayBuffer.isView(halfWidths)
      ? halfWidths
      : null;
  }

  // Extent of every visible trace, including its error bars, ignoring the guide
  // itself and the click highlight, which stays out of the legend and would
  // otherwise hold the range open at a point belonging to a hidden model.
  function visibleExtent(traces, guideIndex, positiveOnly) {
    let low = Infinity;
    let high = -Infinity;
    function include(value) {
      if (positiveOnly && value <= 0) return;
      if (value < low) low = value;
      if (value > high) high = value;
    }
    traces.forEach((trace, index) => {
      if (index === guideIndex || trace.name === "__clicked_point__") return;
      if (trace.visible === false || trace.visible === "legendonly") return;
      [
        [trace.x, trace.error_x],
        [trace.y, trace.error_y],
      ].forEach(([values, error]) => {
        values = values || [];
        for (let i = 0; i < values.length; i++) {
          if (isFiniteNumber(values[i])) include(values[i]);
        }
        const halfWidths = errorHalfWidths(error);
        if (!halfWidths) return;
        const count = Math.min(values.length, halfWidths.length);
        for (let i = 0; i < count; i++) {
          if (!isFiniteNumber(values[i]) || !isFiniteNumber(halfWidths[i])) continue;
          include(values[i] - halfWidths[i]);
          include(values[i] + halfWidths[i]);
        }
      });
    });
    return [low, high];
  }

  function usesLogScale(plotNode) {
    const layout = plotNode.layout || {};
    return (
      (layout.xaxis && layout.xaxis.type === "log") ||
      (layout.yaxis && layout.yaxis.type === "log")
    );
  }

  // A single distinct value has no span to scale the padding by. Matches the
  // fallback in parity_limits, so the ends do not move on the first toggle.
  function paddedEnds(low, high, logarithmic) {
    if (logarithmic) {
      const lowDecade = Math.log10(low);
      const highDecade = Math.log10(high);
      const decades =
        high > low ? highDecade - lowDecade : Math.max(Math.abs(highDecade), 1);
      const factor = Math.pow(10, PAD_FRACTION * decades);
      return [low / factor, high * factor];
    }
    const pad = PAD_FRACTION * (high > low ? high - low : Math.max(Math.abs(high), 1));
    return [low - pad, high + pad];
  }

  function rescaleParityLine(plotNode) {
    const traces = plotNode.data;
    if (!traces || !traces.length) return;
    const guideIndex = parityLineIndex(traces);
    if (guideIndex < 0) return;
    const logarithmic = usesLogScale(plotNode);
    const [low, high] = visibleExtent(traces, guideIndex, logarithmic);
    if (!isFinite(low) || !isFinite(high)) return;
    const ends = paddedEnds(low, high, logarithmic);
    const guide = traces[guideIndex];
    if (guide.x[0] === ends[0] && guide.x[1] === ends[1]) return;
    window.Plotly.restyle(plotNode, {x: [ends], y: [ends]}, [guideIndex]);
    // Plotly sizes its autorange padding in pixels, so the clip, rather than the
    // guide, is what keeps the guide reaching the corners of the plot. The clip
    // only bounds autoranging, so a zoomed axis keeps the range it was given.
    window.Plotly.relayout(plotNode, {
      "xaxis.autorangeoptions.clipmin": ends[0],
      "xaxis.autorangeoptions.clipmax": ends[1],
      "yaxis.autorangeoptions.clipmin": ends[0],
      "yaxis.autorangeoptions.clipmax": ends[1],
    });
  }

  // Pages are rebuilt as the user navigates, so plots are bound on first
  // pointer contact rather than up front. plotly_restyle fires after the new
  // visibility is applied, so the extent read below is already current.
  function bind(plotNode) {
    if (plotNode.__mlPegParityBound || typeof plotNode.on !== "function") return;
    plotNode.__mlPegParityBound = true;
    plotNode.on("plotly_restyle", (eventData) => {
      const update = Array.isArray(eventData) ? eventData[0] : eventData;
      if (!update || !Object.prototype.hasOwnProperty.call(update, "visible")) {
        return;
      }
      rescaleParityLine(plotNode);
    });
    plotNode.on("plotly_relayout", (update) => {
      if (!update) return;
      if (!("xaxis.type" in update) && !("yaxis.type" in update)) return;
      rescaleParityLine(plotNode);
    });
  }

  document.addEventListener(
    "pointerover",
    (event) => {
      const target = event.target;
      if (!target || !target.closest) return;
      const plotNode = target.closest(".js-plotly-plot");
      if (plotNode) bind(plotNode);
    },
    true
  );
})();
