// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

// Interpolate the painted curve's samples, not another GP prediction.
export function interpolateCurveAtTime(time, times, means, stds) {
  let hi = times.findIndex((sample) => sample >= time);
  if (hi < 0) hi = times.length - 1;
  const lo = hi > 0 && time < times[hi] ? hi - 1 : hi;
  const t = lo === hi ? 0 : (time - times[lo]) / (times[hi] - times[lo]);
  return {
    mean: means[lo] + t * (means[hi] - means[lo]),
    std: stds[lo] + t * (stds[hi] - stds[lo]),
  };
}

function strengthText(psi, units) {
  const value = Math.max(0, psi * units.strengthFactor);
  return units.strength === "MPa" ? value.toFixed(1) : Math.round(value).toLocaleString();
}

export function setupStrengthCurveTooltip(canvas, { getUnits, setHoveredObservation }) {
  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  tooltip.id = "strength-curve-tooltip";
  tooltip.hidden = true;
  document.body.appendChild(tooltip);

  const guide = document.createElement("div");
  guide.className = "curve-hover-guide";
  guide.hidden = true;
  guide.setAttribute("aria-hidden", "true");
  const dot = document.createElement("span");
  guide.appendChild(dot);
  canvas.after(guide);

  let pointer = null;
  let frame = null;

  function hideReading() {
    tooltip.hidden = true;
    guide.hidden = true;
    canvas.style.cursor = "";
    setHoveredObservation(null);
  }

  function dismiss() {
    if (!pointer) return;
    pointer = null;
    hideReading();
  }

  function refresh() {
    if (!pointer || !frame) return;
    const { plot, times, means, stds, yScale, sf, observations } = frame;
    const rect = canvas.getBoundingClientRect();
    const { clientX, clientY } = pointer;
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    if (x < 0 || x > rect.width || y < 0 || y > rect.height) {
      dismiss();
      return;
    }
    const hit = observations.find(({ px, py }) => (x - px) ** 2 + (y - py) ** 2 < 100);
    const units = getUnits();
    let text;
    if (hit) {
      text = `Day ${hit.time}: ${strengthText(hit.strength, units)} ${units.strength}`;
      tooltip.dataset.kind = "observation";
      canvas.style.cursor = "pointer";
      guide.hidden = true;
    } else if (plot.width > 0 && plot.height > 0 &&
      x >= plot.left && x <= plot.right && y >= plot.top && y <= plot.bottom) {
      const day = (x - plot.left) / plot.width * times[times.length - 1];
      const { mean, std } = interpolateCurveAtTime(day, times, means, stds);
      text = `Day ${day.toFixed(1)} · ${strengthText(mean, units)} ${units.strength} (±${strengthText(std, units)})`;
      tooltip.dataset.kind = "prediction";
      canvas.style.cursor = "crosshair";
      guide.style.left = `${canvas.offsetLeft + x}px`;
      guide.style.top = `${canvas.offsetTop + plot.top}px`;
      guide.style.height = `${plot.height}px`;
      dot.style.top = `${yScale(Math.max(0, mean * sf)) - plot.top}px`;
      guide.hidden = false;
    } else {
      hideReading();
      return;
    }

    setHoveredObservation(hit?.idx ?? null);
    if (tooltip.textContent !== text) tooltip.textContent = text;
    tooltip.hidden = false;
    const edge = 8;
    const viewportWidth = document.documentElement.clientWidth;
    const viewportHeight = document.documentElement.clientHeight;
    const preferredTop = clientY - tooltip.offsetHeight - edge;
    tooltip.style.left = `${Math.max(edge, Math.min(clientX + 12, viewportWidth - tooltip.offsetWidth - edge))}px`;
    tooltip.style.top = `${Math.max(edge, Math.min(preferredTop < edge ? clientY + edge : preferredTop,
      viewportHeight - tooltip.offsetHeight - edge))}px`;
  }

  function readPointer(event) {
    if (!event.isPrimary) return;
    const { clientX, clientY } = event;
    pointer = { clientX, clientY };
    refresh();
  }

  canvas.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "touch") readPointer(event);
  });
  canvas.addEventListener("pointerdown", readPointer);
  canvas.addEventListener("pointerleave", (event) => {
    if (event.pointerType !== "touch") dismiss();
  });
  canvas.addEventListener("pointercancel", dismiss);
  document.addEventListener("pointerdown", (event) => {
    if (event.target !== canvas) dismiss();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") dismiss();
  });
  window.addEventListener("scroll", dismiss, { capture: true, passive: true });
  window.addEventListener("resize", dismiss);

  return {
    updateFrame(next) {
      frame = next;
      refresh();
    },
  };
}
