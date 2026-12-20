/* Results page controller: loads CSV-backed evaluation JSON and draws inline SVG bar charts */
(() => {
  const statusBanner = document.getElementById("results-status");
  const errorBanner = document.getElementById("results-error");
  const retryBtn = document.getElementById("retry-results-btn");
  const loadingEl = document.getElementById("results-loading");
  const tablesContainer = document.getElementById("tables-container");

  const summaryTbody = document.getElementById("summary-tbody");
  const robustnessHeadRow = document.getElementById("robustness-thead-row");
  const robustnessTbody = document.getElementById("robustness-tbody");

  const summaryChartWrap = document.getElementById("summary-chart-wrap");
  const summaryChartLegend = document.getElementById("summary-chart-legend");
  const robustnessChartWrap = document.getElementById("robustness-chart-wrap");
  const robustnessChartLegend = document.getElementById("robustness-chart-legend");

  const SVG_NS = "http://www.w3.org/2000/svg";

  function tbdSpan(label = "[TBD]") {
    const span = document.createElement("span");
    span.className = "tbd";
    span.textContent = label;
    return span;
  }

  function cellNode(val, { suffix = "", digits = null, empty = "[TBD]" } = {}) {
    if (val === null || val === undefined || Number.isNaN(val)) {
      return tbdSpan(empty);
    }
    const text = digits !== null ? Number(val).toFixed(digits) : String(val);
    return document.createTextNode(`${text}${suffix}`);
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function renderLegend(container, series) {
    container.innerHTML = "";
    for (const item of series) {
      const wrap = document.createElement("span");
      wrap.className = "legend-item";
      const swatch = document.createElement("span");
      swatch.className = "legend-swatch";
      swatch.style.backgroundColor = item.color;
      wrap.append(swatch, document.createTextNode(item.label));
      container.appendChild(wrap);
    }
  }

  function renderEmptyChart(container, caption) {
    container.innerHTML = "";
    const svg = svgEl("svg", {
      viewBox: "0 0 760 210",
      role: "img",
      "aria-label": caption,
    });
    svg.appendChild(
      svgEl("rect", {
        x: 2,
        y: 2,
        width: 756,
        height: 206,
        rx: 10,
        fill: "#FAF9F6",
        stroke: "#D5D1C8",
        "stroke-width": 1.5,
        "stroke-dasharray": "6 6",
      })
    );
    const barX = [250, 326, 402, 478];
    const barH = [38, 58, 76, 98];
    const barC = ["#E5E2DC", "#D5D1C8", "#C5D4C9", "#89A290"];
    barX.forEach((x, i) => {
      svg.appendChild(
        svgEl("rect", {
          x,
          y: 138 - barH[i],
          width: 44,
          height: barH[i],
          rx: 4,
          fill: barC[i],
          opacity: 0.7,
        })
      );
    });
    svg.appendChild(
      svgEl("line", { x1: 220, y1: 138, x2: 552, y2: 138, stroke: "#89A290", "stroke-width": 1.4 })
    );
    const title = svgEl("text", {
      x: 380,
      y: 168,
      "text-anchor": "middle",
      "font-family": "Inter, system-ui, sans-serif",
      "font-size": 13,
      "font-weight": 600,
      fill: "#464E49",
    });
    title.textContent = "Chart waiting for CSV evaluation data ([TBD])";
    svg.appendChild(title);

    const sub = svgEl("text", {
      x: 380,
      y: 188,
      "text-anchor": "middle",
      "font-family": "Inter, system-ui, sans-serif",
      "font-size": 11.5,
      fill: "#5D6660",
    });
    sub.textContent = caption;
    svg.appendChild(sub);
    container.appendChild(svg);
  }

  function renderGroupedBarChart(container, groups, series, ariaLabel) {
    const hasAnyValue = groups.some((g) => series.some((s) => typeof g.values[s.key] === "number"));
    if (!hasAnyValue) {
      renderEmptyChart(container, "Place your completed benchmark.csv file in results/ to populate these bars automatically.");
      return;
    }

    container.innerHTML = "";
    const width = 760;
    const height = 260;
    const pad = { top: 20, right: 20, bottom: 52, left: 48 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": ariaLabel });

    // Horizontal gridlines (0, 25, 50, 75, 100%)
    for (const tick of [0, 25, 50, 75, 100]) {
      const y = pad.top + plotH - (tick / 100) * plotH;
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          y1: y,
          x2: width - pad.right,
          y2: y,
          stroke: tick === 0 ? "#89A290" : "#E5E2DC",
          "stroke-width": tick === 0 ? 1.4 : 1,
        })
      );
      const lbl = svgEl("text", {
        x: pad.left - 8,
        y: y + 4,
        "text-anchor": "end",
        "font-family": "Inter, system-ui, sans-serif",
        "font-size": 11,
        fill: "#5D6660",
      });
      lbl.textContent = `${tick}%`;
      svg.appendChild(lbl);
    }

    const groupW = plotW / Math.max(1, groups.length);
    const barGap = 6;
    const usableW = Math.min(groupW * 0.72, series.length * 36);
    const barW = Math.max(10, (usableW - barGap * (series.length - 1)) / series.length);

    groups.forEach((g, gi) => {
      const groupCenter = pad.left + gi * groupW + groupW / 2;
      const startX = groupCenter - usableW / 2;

      series.forEach((s, si) => {
        const val = g.values[s.key];
        if (typeof val !== "number") return;
        const clamped = Math.max(0, Math.min(100, val));
        const h = (clamped / 100) * plotH;
        const x = startX + si * (barW + barGap);
        const y = pad.top + plotH - h;

        svg.appendChild(
          svgEl("rect", {
            x,
            y,
            width: barW,
            height: Math.max(1, h),
            rx: 3,
            fill: s.color,
          })
        );

        const valTxt = svgEl("text", {
          x: x + barW / 2,
          y: Math.max(pad.top + 10, y - 5),
          "text-anchor": "middle",
          "font-family": "JetBrains Mono, monospace",
          "font-size": 10,
          fill: "#1F2421",
        });
        valTxt.textContent = `${clamped.toFixed(0)}%`;
        svg.appendChild(valTxt);
      });

      const xLbl = svgEl("text", {
        x: groupCenter,
        y: height - 20,
        "text-anchor": "middle",
        "font-family": "Inter, system-ui, sans-serif",
        "font-size": 11.5,
        "font-weight": 500,
        fill: "#1F2421",
      });
      xLbl.textContent = g.label;
      svg.appendChild(xLbl);
    });

    container.appendChild(svg);
  }

  function renderTables(data) {
    // Table 1: Method summary
    summaryTbody.innerHTML = "";
    for (const row of data.summary_rows || []) {
      const tr = document.createElement("tr");
      if (row.method === "APIPS (Mid)") tr.className = "row-highlight";

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = row.method;
      tr.appendChild(th);

      const cols = [
        ["PSNR (dB)", row.psnr, { digits: 2 }],
        ["SSIM", row.ssim, { digits: 4 }],
        ["LPIPS", row.lpips, { digits: 4 }],
        ["ID Similarity", row.id_similarity, { digits: 3 }],
        ["PSR: inswapper", row.psr_whitebox, { digits: 1, suffix: "%", empty: "[TBD %]" }],
        ["PSR: SimSwap", row.psr_blackbox, { digits: 1, suffix: "%", empty: "[TBD %]" }],
        ["Runtime (s)", row.runtime_s, { digits: 2 }],
      ];

      for (const [label, val, opts] of cols) {
        const td = document.createElement("td");
        td.dataset.label = label;
        td.appendChild(cellNode(val, opts));
        tr.appendChild(td);
      }
      summaryTbody.appendChild(tr);
    }

    // Table 2: Robustness across conditions
    const conditions = data.conditions || [];
    robustnessHeadRow.innerHTML = '<th scope="col">Method</th>';
    for (const c of conditions) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = c.label;
      robustnessHeadRow.appendChild(th);
    }

    robustnessTbody.innerHTML = "";
    for (const row of data.robustness_rows || []) {
      const tr = document.createElement("tr");
      if (row.method === "APIPS (Mid)") tr.className = "row-highlight";

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = row.method;
      tr.appendChild(th);

      for (const c of conditions) {
        const td = document.createElement("td");
        td.dataset.label = c.label;
        const val = row.conditions ? row.conditions[c.key] : null;
        td.appendChild(cellNode(val, { digits: 1, suffix: "%", empty: "[TBD %]" }));
        tr.appendChild(td);
      }
      robustnessTbody.appendChild(tr);
    }

    // Chart 1: White-box vs Black-box PSR per method
    const summarySeries = [
      { key: "wb", label: "White-box (inswapper_128)", color: "#4E6E58" },
      { key: "bb", label: "Black-box (SimSwap)", color: "#89A290" },
    ];
    renderLegend(summaryChartLegend, summarySeries);
    const summaryGroups = (data.summary_rows || [])
      .filter((r) => r.method !== "Unprotected Original")
      .map((r) => ({
        label: r.method,
        values: { wb: r.psr_whitebox, bb: r.psr_blackbox },
      }));
    renderGroupedBarChart(
      summaryChartWrap,
      summaryGroups,
      summarySeries,
      "Bar chart comparing white-box and black-box protection rate across methods"
    );

    // Chart 2: Robustness across conditions (Fawkes vs Standard PGD vs APIPS Mid)
    const palette = ["#B7B4AC", "#8B958E", "#4E6E58", "#2F4A38"];
    const robRows = (data.robustness_rows || []).slice(0, 4);
    const robSeries = robRows.map((r, i) => ({
      key: r.method,
      label: r.method,
      color: palette[i % palette.length],
    }));
    renderLegend(robustnessChartLegend, robSeries);
    const robGroups = conditions.map((c) => {
      const values = {};
      for (const r of robRows) {
        values[r.method] = r.conditions ? r.conditions[c.key] : null;
      }
      return { label: c.label.replace("Face Restoration (GFPGAN)", "GFPGAN").replace("Social Media (FB / Zalo)", "FB / Zalo"), values };
    });
    renderGroupedBarChart(
      robustnessChartWrap,
      robGroups,
      robSeries,
      "Bar chart comparing protection rate across clean, JPEG, resizing, GFPGAN, and social media conditions"
    );
  }

  async function loadResults() {
    errorBanner.hidden = true;
    loadingEl.hidden = false;
    tablesContainer.hidden = true;
    statusBanner.className = "banner banner--notice";
    statusBanner.textContent = "Loading evaluation records…";

    try {
      const res = await fetch("/api/results", { cache: "no-store" });
      if (!res.ok) throw new Error("Server returned an error");
      const data = await res.json();

      statusBanner.className = data.available ? "banner banner--calm" : "banner banner--notice";
      statusBanner.textContent = data.status_note;
      renderTables(data);

      loadingEl.hidden = true;
      tablesContainer.hidden = false;
    } catch {
      loadingEl.hidden = true;
      statusBanner.hidden = true;
      errorBanner.hidden = false;
    }
  }

  retryBtn.addEventListener("click", () => {
    statusBanner.hidden = false;
    loadResults();
  });

  loadResults();
})();
