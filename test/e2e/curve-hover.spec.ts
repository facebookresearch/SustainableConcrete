// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

import { expect, test, type Page } from "@playwright/test";
import {
  hoverRenderedCurveObservation,
  waitForCanvasAppReady,
  waitForCanvasLoopToPark,
} from "./canvas-frame-probe";

const predicted = /^Day (\d+\.\d) · [\d,.]+ (MPa|psi) \(±[\d,.]+\)$/;
const observed = /^Day \d+(?:\.\d+)?: [\d,.]+ (MPa|psi)$/;

async function plotPoint(page: Page, fraction: number) {
  return page.locator("#curve-canvas").evaluate((element, xFraction) => {
    const canvas = element as HTMLCanvasElement & {
      _plotRect: { left: number; top: number; width: number; height: number };
    };
    const box = canvas.getBoundingClientRect();
    const plot = canvas._plotRect;
    const x = plot.left + xFraction * plot.width;
    // Avoid the measurement hit radii so these tests exercise predictions.
    const observations = window.__test.curveObservationPositions as { x: number; y: number }[];
    const y = [0.25, 0.5, 0.75].map((f) => plot.top + f * plot.height)
      .find((candidate) => observations.every((p) => Math.hypot(x - p.x, candidate - p.y) > 12));
    if (y === undefined) throw new Error("no prediction-only point at this curing age");
    return { x: box.left + x, y: box.top + y };
  }, fraction);
}

test.describe("strength curve tooltip", () => {
  test.beforeEach(async ({ page }) => {
    await waitForCanvasAppReady(page);
    await page.locator("#curve-canvas").scrollIntoViewIfNeeded();
    await waitForCanvasLoopToPark(page);
  });

  test("desktop: follows curing age and units without redrawing the curve on hover", async ({ page }, testInfo) => {
    test.skip(!testInfo.project.name.startsWith("desktop"), "mouse hover");
    const tooltip = page.locator("#strength-curve-tooltip");
    const guide = page.locator(".curve-hover-guide");
    const before = await page.evaluate(() => window.__test.curveDrawSequence);
    const left = await plotPoint(page, 0.25);
    await page.mouse.move(left.x, left.y);
    await expect(tooltip).toHaveText(predicted);
    await expect(guide).toBeVisible();
    const leftMatch = (await tooltip.innerText()).match(predicted)!;

    const right = await plotPoint(page, 0.9);
    await page.mouse.move(right.x, right.y);
    await expect(tooltip).toHaveText(predicted);
    const rightMatch = (await tooltip.innerText()).match(predicted)!;
    expect(Number(rightMatch[1])).toBeGreaterThan(Number(leftMatch[1]));
    await waitForCanvasLoopToPark(page);
    expect(await page.evaluate(() => window.__test.curveDrawSequence)).toBe(before);

    const nextUnit = rightMatch[2] === "psi" ? "MPa" : "psi";
    await page.evaluate(() => document.dispatchEvent(new CustomEvent("toggle-units")));
    await expect(tooltip).toHaveText(new RegExp(` ${nextUnit} \\(±`));
    await page.mouse.move(0, 0);
    await expect(tooltip).toBeHidden();
    await expect(guide).toBeHidden();
  });

  test("desktop: measured observations take priority over the prediction", async ({ page }, testInfo) => {
    test.skip(!testInfo.project.name.startsWith("desktop"), "mouse hover");
    await hoverRenderedCurveObservation(page);
    await expect(page.locator("#strength-curve-tooltip")).toHaveText(observed);
    await expect(page.locator(".curve-hover-guide")).toBeHidden();
  });

  test("mobile: tap shows a visible reading until the next outside tap", async ({ page }, testInfo) => {
    test.skip(!testInfo.project.name.startsWith("mobile"), "touch input");
    const tooltip = page.locator("#strength-curve-tooltip");
    const guide = page.locator(".curve-hover-guide");
    const target = await plotPoint(page, 0.92);
    await page.touchscreen.tap(target.x, target.y);
    await expect(tooltip).toHaveText(predicted);
    await expect(guide).toBeVisible();
    const bounds = await tooltip.boundingBox();
    expect(bounds).not.toBeNull();
    const viewportWidth = await page.evaluate(() => document.documentElement.clientWidth);
    expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(viewportWidth);

    const heading = await page.locator("#strength-title").boundingBox();
    if (!heading) throw new Error("no strength heading for outside tap");
    await page.touchscreen.tap(heading.x + heading.width / 2, heading.y + heading.height / 2);
    await expect(tooltip).toBeHidden();
    await expect(guide).toBeHidden();
  });
});
