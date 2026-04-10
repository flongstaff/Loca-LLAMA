const CHART_FONT_XS = "9px 'Anybody', 'Inter', -apple-system, sans-serif";
const CHART_FONT_SM = "10px 'Anybody', 'Inter', -apple-system, sans-serif";
const CHART_FONT_MD = "11px 'Anybody', 'Inter', -apple-system, sans-serif";
const CHART_FONT_LG = "12px 'Anybody', 'Inter', -apple-system, sans-serif";

// ── Resize Observer System ────────────────────────────────────────────
// Tracks canvas → drawFn pairs so charts auto-redraw on container resize.

const _resizeRegistry = new WeakMap();
let _resizeObserver = null;

function getResizeObserver() {
  if (!_resizeObserver) {
    let debounceTimer = null;
    _resizeObserver = new ResizeObserver((entries) => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => {
        for (const entry of entries) {
          const canvases = entry.target.querySelectorAll("canvas");
          canvases.forEach((c) => {
            const info = _resizeRegistry.get(c);
            if (info) info.drawFn();
          });
        }
      }, 150);
    });
  }
  return _resizeObserver;
}

/**
 * Register a canvas to auto-redraw when its container resizes.
 * Call this after drawing a chart. Pass the same draw function used to render.
 * @param {HTMLCanvasElement} canvas
 * @param {() => void} drawFn
 */
export function observeResize(canvas, drawFn) {
  if (!canvas) return;
  const container = canvas.parentElement;
  if (!container) return;
  // Clean up previous registration
  const prev = _resizeRegistry.get(canvas);
  if (prev && prev.container !== container) {
    getResizeObserver().unobserve(prev.container);
  }
  _resizeRegistry.set(canvas, { drawFn, container });
  getResizeObserver().observe(container);
}

export function setupCanvas(canvas, displayHeight = 200) {
  const container = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const displayWidth = container.clientWidth;

  canvas.width = displayWidth * dpr;
  canvas.height = displayHeight * dpr;
  canvas.style.width = `${displayWidth}px`;
  canvas.style.height = `${displayHeight}px`;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  return { ctx, displayWidth, displayHeight };
}

export function getThemeColors() {
  const style = getComputedStyle(document.documentElement);
  return {
    border: style.getPropertyValue("--border").trim() || "#3c3935",
    textMuted: style.getPropertyValue("--text-muted").trim() || "#8b8fa8",
    accent: style.getPropertyValue("--accent").trim() || "#6c8cff",
  };
}

export function drawGuideLines(ctx, pad, w, h, maxY, unit = "G") {
  const colors = getThemeColors();
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.font = CHART_FONT_MD;
  ctx.fillStyle = colors.textMuted;
  ctx.textAlign = "right";

  for (const frac of [0.25, 0.5, 0.75, 1.0]) {
    const y = pad.top + h - frac * h;
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(`${(maxY * frac).toFixed(0)}${unit}`, pad.left - 6, y + 4);
  }

  ctx.fillText(`0${unit}`, pad.left - 6, pad.top + h + 4);
}

export function drawAreaLine(ctx, pad, w, h, maxY, values, maxSlots, color) {
  if (values.length < 2) return;

  const stepX = w / (maxSlots - 1);
  const offset = maxSlots - values.length;

  ctx.beginPath();
  values.forEach((val, i) => {
    const x = pad.left + (i + offset) * stepX;
    const y = pad.top + h - (val / maxY) * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash([]);
  ctx.stroke();

  const lastIdx = values.length - 1;
  const lastX = pad.left + (lastIdx + offset) * stepX;
  const firstX = pad.left + offset * stepX;
  ctx.lineTo(lastX, pad.top + h);
  ctx.lineTo(firstX, pad.top + h);
  ctx.closePath();
  ctx.save();
  ctx.globalAlpha = 0.15;
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}

export function drawTimeLabels(ctx, pad, w, h, timestamps, maxSlots, formatFn) {
  if (timestamps.length < 2) return;

  const colors = getThemeColors();
  const stepX = w / (maxSlots - 1);
  const offset = maxSlots - timestamps.length;
  const lastIdx = timestamps.length - 1;

  ctx.fillStyle = colors.textMuted;
  ctx.textAlign = "center";
  ctx.font = CHART_FONT_SM;

  const firstX = pad.left + offset * stepX;
  const lastX = pad.left + (lastIdx + offset) * stepX;

  ctx.fillText(formatFn(timestamps[0]), firstX, pad.top + h + 16);
  ctx.fillText(formatFn(timestamps[lastIdx]), lastX, pad.top + h + 16);

  if (timestamps.length > 4) {
    const midIdx = Math.floor(lastIdx / 2);
    const midX = pad.left + (midIdx + offset) * stepX;
    ctx.fillText(formatFn(timestamps[midIdx]), midX, pad.top + h + 16);
  }
}

// ── Chart color palette ──────────────────────────────────────────────

const FALLBACK_PALETTE = [
  "#e07040", "#5ca85c", "#d0a040", "#c44848", "#6a9ec0", "#a07cc0", "#c08050", "#5cb0a0",
];

/** Read chart palette from CSS custom properties (theme-aware). */
export function getChartPalette(count = 8) {
  const style = getComputedStyle(document.documentElement);
  return Array.from({ length: count }, (_, i) =>
    style.getPropertyValue(`--chart-${i + 1}`).trim() || FALLBACK_PALETTE[i] || FALLBACK_PALETTE[i % FALLBACK_PALETTE.length]
  );
}

function getBarColor(index, customColors) {
  if (customColors && customColors[index]) return customColors[index];
  const palette = getChartPalette();
  return palette[index % palette.length];
}

// ── Bar Chart ────────────────────────────────────────────────────────

/**
 * Draw a vertical bar chart on a canvas.
 * @param {HTMLCanvasElement} canvas
 * @param {Array<{label: string, value?: number, color?: string, segments?: Array<{label: string, value: number, color?: string}>}>} data
 * @param {{title?: string, unit?: string, height?: number, barColors?: string[]}} options
 */
export function drawBarChart(canvas, data, options = {}) {
  if (!canvas || !data || data.length === 0) return;

  const height = options.height || 220;
  const { ctx, displayWidth, displayHeight } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, displayWidth, displayHeight);

  const colors = getThemeColors();
  const pad = { top: 30, right: 20, bottom: 44, left: 55 };
  const w = displayWidth - pad.left - pad.right;
  const h = displayHeight - pad.top - pad.bottom;

  // Title
  if (options.title) {
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_LG;
    ctx.textAlign = "left";
    ctx.fillText(options.title, pad.left, 16);
  }

  // Determine max Y from data (supports stacked segments)
  let maxY = 0;
  for (const item of data) {
    if (item.segments) {
      const total = item.segments.reduce((sum, s) => sum + s.value, 0);
      if (total > maxY) maxY = total;
    } else {
      if (item.value > maxY) maxY = item.value;
    }
  }
  if (maxY === 0) maxY = 1;
  // Add 15% headroom
  maxY = maxY * 1.15;

  // Y-axis guide lines
  const unit = options.unit || "";
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.font = CHART_FONT_MD;
  ctx.fillStyle = colors.textMuted;
  ctx.textAlign = "right";

  for (const frac of [0.25, 0.5, 0.75, 1.0]) {
    const y = pad.top + h - frac * h;
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(`${(maxY * frac).toFixed(1)}${unit}`, pad.left - 6, y + 4);
  }
  ctx.fillText(`0${unit}`, pad.left - 6, pad.top + h + 4);

  // Bar dimensions
  const barCount = data.length;
  const gap = Math.max(6, Math.min(20, w / barCount * 0.25));
  const barWidth = (w - gap * (barCount + 1)) / barCount;
  const clampedBarWidth = Math.min(barWidth, 60);
  const totalBarsWidth = clampedBarWidth * barCount + gap * (barCount + 1);
  const offsetX = pad.left + (w - totalBarsWidth) / 2 + gap;

  // Draw bars
  for (let i = 0; i < barCount; i++) {
    const item = data[i];
    const x = offsetX + i * (clampedBarWidth + gap);

    if (item.segments) {
      // Stacked bar
      let yOffset = 0;
      for (let s = 0; s < item.segments.length; s++) {
        const seg = item.segments[s];
        const segHeight = (seg.value / maxY) * h;
        const y = pad.top + h - yOffset - segHeight;

        ctx.fillStyle = seg.color || getBarColor(s, options.barColors);
        ctx.beginPath();
        // Rounded top only on the topmost segment
        if (s === item.segments.length - 1) {
          roundedRect(ctx, x, y, clampedBarWidth, segHeight, 3, true, false);
        } else if (s === 0) {
          roundedRect(ctx, x, y, clampedBarWidth, segHeight, 3, false, true);
        } else {
          ctx.rect(x, y, clampedBarWidth, segHeight);
        }
        ctx.fill();
        yOffset += segHeight;
      }

      // Value label above stacked bar
      const total = item.segments.reduce((sum, s) => sum + s.value, 0);
      const topY = pad.top + h - yOffset;
      ctx.fillStyle = colors.textMuted;
      ctx.font = CHART_FONT_SM;
      ctx.textAlign = "center";
      ctx.fillText(total.toFixed(1) + unit, x + clampedBarWidth / 2, topY - 4);
    } else {
      // Simple bar
      const barHeight = (item.value / maxY) * h;
      const y = pad.top + h - barHeight;
      ctx.fillStyle = item.color || getBarColor(i, options.barColors);
      ctx.beginPath();
      roundedRect(ctx, x, y, clampedBarWidth, barHeight, 3, true, false);
      ctx.fill();

      // Value label above bar
      ctx.fillStyle = colors.textMuted;
      ctx.font = CHART_FONT_SM;
      ctx.textAlign = "center";
      ctx.fillText(item.value.toFixed(1) + unit, x + clampedBarWidth / 2, y - 4);
    }

    // X-axis label below bar
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_SM;
    ctx.textAlign = "center";
    ctx.save();
    const labelX = x + clampedBarWidth / 2;
    const labelY = pad.top + h + 14;
    // Truncate long labels
    const maxLabelWidth = clampedBarWidth + gap - 4;
    let label = item.label;
    ctx.font = CHART_FONT_SM;
    if (ctx.measureText(label).width > maxLabelWidth) {
      while (label.length > 3 && ctx.measureText(label + "...").width > maxLabelWidth) {
        label = label.slice(0, -1);
      }
      label += "...";
    }
    ctx.fillText(label, labelX, labelY);
    ctx.restore();
  }
}

// ── Line Chart ───────────────────────────────────────────────────────

/**
 * Draw a line chart with optional dot markers.
 * @param {HTMLCanvasElement} canvas
 * @param {Array<{label: string, value: number}>} data
 * @param {{title?: string, unit?: string, height?: number, color?: string, showDots?: boolean}} options
 */
export function drawLineChart(canvas, data, options = {}) {
  if (!canvas || !data || data.length < 2) return;

  const height = options.height || 180;
  const { ctx, displayWidth, displayHeight } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, displayWidth, displayHeight);

  const colors = getThemeColors();
  const lineColor = options.color || colors.accent;
  const showDots = options.showDots !== false;
  const pad = { top: 30, right: 20, bottom: 34, left: 55 };
  const w = displayWidth - pad.left - pad.right;
  const h = displayHeight - pad.top - pad.bottom;

  // Title
  if (options.title) {
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_LG;
    ctx.textAlign = "left";
    ctx.fillText(options.title, pad.left, 16);
  }

  // Determine Y range
  let maxY = Math.max(...data.map((d) => d.value));
  let minY = Math.min(...data.map((d) => d.value));
  // Add headroom
  const range = maxY - minY || 1;
  maxY = maxY + range * 0.1;
  minY = Math.max(0, minY - range * 0.1);
  const yRange = maxY - minY;

  // Y-axis guide lines
  const unit = options.unit || "";
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.font = CHART_FONT_MD;
  ctx.fillStyle = colors.textMuted;
  ctx.textAlign = "right";

  for (const frac of [0, 0.5, 1.0]) {
    const val = minY + frac * yRange;
    const y = pad.top + h - frac * h;
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(`${val.toFixed(1)}${unit}`, pad.left - 6, y + 4);
  }

  // Draw line
  const stepX = w / (data.length - 1);
  ctx.beginPath();
  data.forEach((d, i) => {
    const x = pad.left + i * stepX;
    const y = pad.top + h - ((d.value - minY) / yRange) * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 2;
  ctx.setLineDash([]);
  ctx.stroke();

  // Fill area under line
  const lastX = pad.left + (data.length - 1) * stepX;
  ctx.lineTo(lastX, pad.top + h);
  ctx.lineTo(pad.left, pad.top + h);
  ctx.closePath();
  ctx.save();
  ctx.globalAlpha = 0.1;
  ctx.fillStyle = lineColor;
  ctx.fill();
  ctx.restore();

  // Dots
  if (showDots) {
    data.forEach((d, i) => {
      const x = pad.left + i * stepX;
      const y = pad.top + h - ((d.value - minY) / yRange) * h;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fillStyle = lineColor;
      ctx.fill();
    });
  }

  // X-axis labels
  ctx.fillStyle = colors.textMuted;
  ctx.textAlign = "center";
  ctx.font = CHART_FONT_SM;

  // Show first, last, and middle labels
  const drawLabel = (idx) => {
    const x = pad.left + idx * stepX;
    ctx.fillText(data[idx].label, x, pad.top + h + 16);
  };

  drawLabel(0);
  drawLabel(data.length - 1);
  if (data.length > 4) {
    drawLabel(Math.floor(data.length / 2));
  }
}

// ── Grouped Bar Chart ───────────────────────────────────────────────

/**
 * Draw a grouped bar chart with multiple datasets per label.
 * @param {HTMLCanvasElement} canvas
 * @param {{labels: string[], datasets: Array<{label: string, values: number[], color: string}>}} data
 * @param {{title?: string, unit?: string, height?: number, maxValue?: number}} options
 */
export function drawGroupedBarChart(canvas, data, options = {}) {
  if (!canvas || !data || !data.labels || data.labels.length === 0) return;
  if (!data.datasets || data.datasets.length === 0) return;

  const height = options.height || 220;
  const { ctx, displayWidth, displayHeight } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, displayWidth, displayHeight);

  const colors = getThemeColors();
  const pad = { top: 30, right: 20, bottom: 50, left: 55 };
  const w = displayWidth - pad.left - pad.right;
  const h = displayHeight - pad.top - pad.bottom;

  if (options.title) {
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_LG;
    ctx.textAlign = "left";
    ctx.fillText(options.title, pad.left, 16);
  }

  let maxY = options.maxValue || 0;
  if (!maxY) {
    for (const ds of data.datasets) {
      for (const v of ds.values) { if (v > maxY) maxY = v; }
    }
    maxY = maxY * 1.15 || 1;
  }

  const unit = options.unit || "";
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.font = CHART_FONT_MD;
  ctx.fillStyle = colors.textMuted;
  ctx.textAlign = "right";

  for (const frac of [0.25, 0.5, 0.75, 1.0]) {
    const y = pad.top + h - frac * h;
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(`${(maxY * frac).toFixed(1)}${unit}`, pad.left - 6, y + 4);
  }
  ctx.fillText(`0${unit}`, pad.left - 6, pad.top + h + 4);

  const groupCount = data.labels.length;
  const dsCount = data.datasets.length;
  const groupGap = Math.max(8, w / groupCount * 0.2);
  const groupWidth = (w - groupGap * (groupCount + 1)) / groupCount;
  const barWidth = Math.min(groupWidth / dsCount - 2, 40);
  const totalGroupWidth = barWidth * dsCount + 2 * (dsCount - 1);
  const groupOffset = (groupWidth - totalGroupWidth) / 2;

  for (let g = 0; g < groupCount; g++) {
    const gx = pad.left + groupGap + g * (groupWidth + groupGap);
    for (let d = 0; d < dsCount; d++) {
      const ds = data.datasets[d];
      const val = ds.values[g] || 0;
      const barH = (val / maxY) * h;
      const x = gx + groupOffset + d * (barWidth + 2);
      const y = pad.top + h - barH;
      ctx.fillStyle = ds.color || getBarColor(d);
      ctx.beginPath();
      roundedRect(ctx, x, y, barWidth, barH, 2, true, false);
      ctx.fill();
    }
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_SM;
    ctx.textAlign = "center";
    const lx = gx + groupWidth / 2;
    let label = data.labels[g];
    if (ctx.measureText(label).width > groupWidth) {
      while (label.length > 3 && ctx.measureText(label + "\u2026").width > groupWidth) {
        label = label.slice(0, -1);
      }
      label += "\u2026";
    }
    ctx.fillText(label, lx, pad.top + h + 14);
  }

  const legendY = pad.top + h + 30;
  let lx = pad.left;
  ctx.font = CHART_FONT_SM;
  for (const ds of data.datasets) {
    ctx.fillStyle = ds.color || colors.accent;
    ctx.fillRect(lx, legendY - 6, 8, 8);
    ctx.fillStyle = colors.textMuted;
    ctx.textAlign = "left";
    ctx.fillText(ds.label, lx + 12, legendY);
    lx += ctx.measureText(ds.label).width + 24;
  }
}

// ── Helper: rounded rectangle ────────────────────────────────────────

function roundedRect(ctx, x, y, w, h, r, roundTop, roundBottom) {
  if (h < 1) { ctx.rect(x, y, w, h); return; }
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.moveTo(x + (roundTop ? r : 0), y);
  ctx.lineTo(x + w - (roundTop ? r : 0), y);
  if (roundTop) ctx.arcTo(x + w, y, x + w, y + r, r);
  else ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + h - (roundBottom ? r : 0));
  if (roundBottom) ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
  else ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + (roundBottom ? r : 0), y + h);
  if (roundBottom) ctx.arcTo(x, y + h, x, y + h - r, r);
  else ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + (roundTop ? r : 0));
  if (roundTop) ctx.arcTo(x, y, x + r, y, r);
  else ctx.lineTo(x, y);
}

// ── Radar Chart ──────────────────────────────────────────────────────

/**
 * Draw a radar/spider chart.
 * @param {HTMLCanvasElement} canvas
 * @param {{labels: string[], datasets: Array<{label: string, values: number[], color: string}>}} data
 * @param {{title?: string, height?: number, maxValue?: number}} options
 */
export function drawRadarChart(canvas, data, options = {}) {
  if (!canvas || !data || !data.labels || data.labels.length < 3) return;

  const height = options.height || 350;
  const { ctx, displayWidth, displayHeight } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, displayWidth, displayHeight);

  const colors = getThemeColors();
  const labels = data.labels;
  const n = labels.length;
  const cx = displayWidth / 2;
  const cy = displayHeight / 2 + 10;
  const radius = Math.min(displayWidth, displayHeight) / 2 - 50;
  const maxVal = options.maxValue || 1;
  const angleStep = (2 * Math.PI) / n;
  const startAngle = -Math.PI / 2;

  // Title
  if (options.title) {
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_LG;
    ctx.textAlign = "left";
    ctx.fillText(options.title, 10, 16);
  }

  // Draw grid rings with labels
  for (const frac of [0.25, 0.5, 0.75, 1.0]) {
    ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const angle = startAngle + i * angleStep;
      const x = cx + Math.cos(angle) * radius * frac;
      const y = cy + Math.sin(angle) * radius * frac;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.strokeStyle = colors.border;
    ctx.lineWidth = 1;
    ctx.stroke();
    // Ring label
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_XS;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${(frac * maxVal * 100).toFixed(0)}%`, cx + 4, cy - radius * frac - 2);
  }

  // Draw axis lines and labels
  for (let i = 0; i < n; i++) {
    const angle = startAngle + i * angleStep;
    const x = cx + Math.cos(angle) * radius;
    const y = cy + Math.sin(angle) * radius;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(x, y);
    ctx.strokeStyle = colors.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Label
    const labelX = cx + Math.cos(angle) * (radius + 18);
    const labelY = cy + Math.sin(angle) * (radius + 18);
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_SM;
    ctx.textAlign = Math.abs(angle) < 0.1 || Math.abs(angle - Math.PI) < 0.1 ? "center" :
                    angle > -Math.PI / 2 && angle < Math.PI / 2 ? "left" : "right";
    ctx.textBaseline = "middle";
    ctx.fillText(labels[i], labelX, labelY);
  }

  // Draw datasets
  for (const ds of data.datasets) {
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const val = Math.min(ds.values[i] || 0, maxVal);
      const angle = startAngle + i * angleStep;
      const x = cx + Math.cos(angle) * radius * (val / maxVal);
      const y = cy + Math.sin(angle) * radius * (val / maxVal);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();

    // Fill
    ctx.save();
    ctx.globalAlpha = 0.15;
    ctx.fillStyle = ds.color;
    ctx.fill();
    ctx.restore();

    // Stroke
    ctx.strokeStyle = ds.color;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Dots
    for (let i = 0; i < n; i++) {
      const val = Math.min(ds.values[i] || 0, maxVal);
      const angle = startAngle + i * angleStep;
      const x = cx + Math.cos(angle) * radius * (val / maxVal);
      const y = cy + Math.sin(angle) * radius * (val / maxVal);
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fillStyle = ds.color;
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  // Legend below chart
  if (data.datasets.length > 1) {
    const legendY = displayHeight - 12;
    let legendX = cx - (data.datasets.length * 80) / 2;
    ctx.font = CHART_FONT_XS;
    ctx.textBaseline = "middle";
    for (const ds of data.datasets) {
      ctx.fillStyle = ds.color;
      ctx.beginPath();
      ctx.arc(legendX, legendY, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = colors.textMuted;
      ctx.textAlign = "left";
      ctx.fillText(ds.label, legendX + 8, legendY);
      legendX += ctx.measureText(ds.label).width + 24;
    }
  }
}

// ── Scatter Plot ─────────────────────────────────────────────────────

/**
 * Draw a scatter plot.
 * @param {HTMLCanvasElement} canvas
 * @param {Array<{label: string, x: number, y: number, color?: string, size?: number}>} data
 * @param {{title?: string, xLabel?: string, yLabel?: string, height?: number, xUnit?: string, yUnit?: string}} options
 */
export function drawScatterPlot(canvas, data, options = {}) {
  if (!canvas || !data || data.length === 0) return;

  const height = options.height || 350;
  const { ctx, displayWidth, displayHeight } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, displayWidth, displayHeight);

  const colors = getThemeColors();
  const pad = { top: 35, right: 30, bottom: 50, left: 60 };
  const w = displayWidth - pad.left - pad.right;
  const h = displayHeight - pad.top - pad.bottom;

  // Title
  if (options.title) {
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_LG;
    ctx.textAlign = "left";
    ctx.fillText(options.title, pad.left, 16);
  }

  // Determine ranges
  const xVals = data.map(d => d.x);
  const yVals = data.map(d => d.y);
  let xMin = Math.min(...xVals) * 0.9;
  let xMax = Math.max(...xVals) * 1.1;
  let yMin = Math.min(...yVals) * 0.9;
  let yMax = Math.max(...yVals) * 1.1;
  if (xMin === xMax) { xMin -= 1; xMax += 1; }
  if (yMin === yMax) { yMin -= 0.1; yMax += 0.1; }
  xMin = Math.max(0, xMin);
  yMin = Math.max(0, yMin);

  // Grid lines
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);

  for (const frac of [0, 0.25, 0.5, 0.75, 1.0]) {
    const y = pad.top + h - frac * h;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();

    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_SM;
    ctx.textAlign = "right";
    const yVal = yMin + frac * (yMax - yMin);
    ctx.fillText(`${(yVal * 100).toFixed(0)}%`, pad.left - 6, y + 4);
  }
  ctx.setLineDash([]);

  // Axes labels
  ctx.fillStyle = colors.textMuted;
  ctx.font = CHART_FONT_MD;
  ctx.textAlign = "center";
  if (options.xLabel) ctx.fillText(options.xLabel, pad.left + w / 2, displayHeight - 8);
  if (options.yLabel) {
    ctx.save();
    ctx.translate(12, pad.top + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(options.yLabel, 0, 0);
    ctx.restore();
  }

  // X axis labels
  for (const frac of [0, 0.5, 1.0]) {
    const x = pad.left + frac * w;
    const xVal = xMin + frac * (xMax - xMin);
    ctx.fillStyle = colors.textMuted;
    ctx.font = CHART_FONT_SM;
    ctx.textAlign = "center";
    ctx.fillText(`${xVal.toFixed(0)}${options.xUnit || ""}`, x, pad.top + h + 18);
  }

  // Plot points
  const palette = getChartPalette();
  data.forEach((d, i) => {
    const x = pad.left + ((d.x - xMin) / (xMax - xMin)) * w;
    const y = pad.top + h - ((d.y - yMin) / (yMax - yMin)) * h;
    const r = d.size || 6;
    const color = d.color || palette[i % palette.length];

    // Glow
    ctx.beginPath();
    ctx.arc(x, y, r + 3, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.2;
    ctx.fill();
    ctx.globalAlpha = 1;

    // Dot
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Rotated label (alternating above/below to reduce overlap)
    ctx.save();
    const above = i % 2 === 0;
    const yOff = above ? -r - 10 : r + 14;
    ctx.translate(x, y + yOff);
    ctx.rotate(-0.3); // ~17 degrees
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.85;
    ctx.font = "500 " + CHART_FONT_SM;
    ctx.textAlign = "center";
    const labelText = d.label.length > 18 ? d.label.slice(0, 16) + "\u2026" : d.label;
    ctx.fillText(labelText, 0, 0);
    ctx.globalAlpha = 1;
    ctx.restore();
  });
}
