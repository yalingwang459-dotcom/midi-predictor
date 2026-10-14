import { test, expect } from "@playwright/test";
import { exportMidi, example, importMidi } from "../public/core.js";
import fs from "node:fs/promises";
test("中文原型完整操作流程", async ({ page }) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/legacy.html");
  await expect(page.getByRole("heading")).toHaveText("旋律续写工作台");
  const download = async () => {
    const pending = page.waitForEvent("download");
    await page.locator("#export").click();
    const d = await pending;
    return importMidi(await fs.readFile(await d.path()));
  };
  await page.locator("#predict").click();
  await expect(page.locator("#accept")).toBeEnabled();
  expect((await download()).tracks[0].notes).toHaveLength(8);
  await page.locator("#roll").focus();
  await page.keyboard.press("Escape");
  await expect(page.locator("#accept")).toBeDisabled();
  await page.locator("#predict").click();
  await expect(page.locator("#accept")).toBeEnabled();
  await page.locator("#roll").focus();
  await page.keyboard.press("Tab");
  await expect(page.locator("#accept")).toBeDisabled();
  expect((await download()).tracks[0].notes).toHaveLength(16);
  await page.locator("#example").click();
  await page.locator("#canvas").click({ position: { x: 84, y: 516 } });
  await page.locator("#duration").fill("0.5");
  await page.locator("#update").click();
  expect((await download()).tracks[0].notes[0].duration_beats).toBe(0.5);
  await page.locator("#delete").click();
  expect((await download()).tracks[0].notes).toHaveLength(7);
  await page.locator("#canvas").click({ position: { x: 648, y: 436 } });
  expect((await download()).tracks[0].notes).toHaveLength(8);
  await page.locator("#file").setInputFiles({
    name: "example.mid",
    mimeType: "audio/midi",
    buffer: Buffer.from(exportMidi(example())),
  });
  await expect(page.locator("#track option")).toHaveCount(1);
  expect((await download()).tracks[0].notes).toHaveLength(8);
  await page.locator("#play").click();
  await expect(page.locator("#status")).toContainText("正在播放");
  await page.locator("#stop").click();
  await expect(page.locator("#status")).toHaveText("已停止播放");
  expect(errors).toEqual([]);
});
test("拖动时值、拒绝重叠、按钮接受取消和多轨选择", async ({ page }) => {
  await page.goto("/legacy.html");
  const canvas = page.locator("#canvas");
  await canvas.click({ position: { x: 109, y: 516 } });
  const box = await canvas.boundingBox();
  await page.mouse.move(box.x + 109, box.y + 516);
  await page.mouse.down();
  await page.mouse.move(box.x + 128, box.y + 516);
  await page.mouse.up();
  await expect(page.locator("#duration")).toHaveValue("1");
  await page.locator("#duration").fill("8");
  await page.locator("#update").click();
  await expect(page.locator("#status")).toContainText("重叠");
  await page.locator("#predict").click();
  await page.locator("#cancel").click();
  await expect(page.locator("#accept")).toBeDisabled();
  await page.locator("#predict").click();
  await page.locator("#accept").click();
  await expect(page.locator("#status")).toContainText("已加入正式旋律");
  const a = exportMidi(example()),
    b = exportMidi([
      { pitch: 72, start_beat: 0, duration_beats: 1, velocity: 100 },
    ]);
  const head = Array.from(a.slice(0, 14));
  head[9] = 1;
  head[11] = 2;
  await page.locator("#file").setInputFiles({
    name: "tracks.mid",
    mimeType: "audio/midi",
    buffer: Buffer.from([...head, ...a.slice(14), ...b.slice(14)]),
  });
  await expect(page.locator("#track option")).toHaveCount(2);
  await page.locator("#track").selectOption("1");
  const pending = page.waitForEvent("download");
  await page.locator("#export").click();
  const d = await pending;
  expect(
    importMidi(await fs.readFile(await d.path())).tracks[0].notes[0].pitch,
  ).toBe(72);
});
test("真实 AI 模式发送音乐要求，错误保留原旋律，成功后才可接受", async ({
  page,
}) => {
  await page.route("**/api/config", (route) =>
    route.fulfill({ json: { ai_configured: true, model: "test-model" } }),
  );
  let fail = true;
  await page.route("**/api/predict", async (route) => {
    const sent = route.request().postDataJSON();
    expect(sent.mode).toBe("ai");
    expect(sent.notes).toHaveLength(8);
    expect(sent.requirements).toBe("温柔抒情");
    expect(sent.tempo).toBe(120);
    expect(sent.numerator).toBe(4);
    if (fail)
      await route.fulfill({
        status: 429,
        json: { error: "OpenAI HTTP 429：额度不足" },
      });
    else
      await route.fulfill({
        json: {
          notes: [
            { pitch: 67, start_beat: 8, duration_beats: 1, velocity: 90 },
          ],
          mode: "ai",
          model: "test-model",
          duration_ms: 100,
          attempt_count: 2,
          validation: { passed: true },
        },
      });
  });
  await page.goto("/legacy.html");
  await page.locator("#predictionMode").selectOption("ai");
  await page.locator("#requirements").fill("温柔抒情");
  await expect(page.locator("#predict")).toHaveText("真实 AI 续写");
  await page.locator("#predict").click();
  await expect(page.locator("#status")).toContainText("额度不足");
  await expect(page.locator("#accept")).toBeDisabled();
  const download = async () => {
    const pending = page.waitForEvent("download");
    await page.locator("#export").click();
    const d = await pending;
    return importMidi(await fs.readFile(await d.path()));
  };
  expect((await download()).tracks[0].notes).toHaveLength(8);
  fail = false;
  await page.locator("#predict").click();
  await expect(page.locator("#status")).toContainText("真实 AI（test-model）");
  expect((await download()).tracks[0].notes).toHaveLength(8);
  await page.locator("#accept").click();
  expect((await download()).tracks[0].notes).toHaveLength(9);
});
test("生成途中切换模式或按 Esc，迟到响应不会加入建议", async ({ page }) => {
  let release;
  await page.route("**/api/predict", async (route) => {
    await new Promise((resolve) => (release = resolve));
    await route.fulfill({
      json: {
        notes: [{ pitch: 67, start_beat: 8, duration_beats: 1, velocity: 90 }],
        mode: "ai",
        model: "test-model",
        duration_ms: 100,
        attempt_count: 1,
      },
    });
  });
  await page.goto("/legacy.html");
  await page.locator("#predictionMode").selectOption("ai");
  await page.locator("#predict").click();
  await expect(page.locator("#predict")).toBeDisabled();
  await page.locator("#roll").focus();
  await page.keyboard.press("Escape");
  release();
  await expect(page.locator("#predict")).toBeEnabled();
  await expect(page.locator("#accept")).toBeDisabled();
  await expect(page.locator("#status")).toHaveText("已取消建议。");
});
