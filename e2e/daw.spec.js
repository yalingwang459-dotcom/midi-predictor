import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
import { importMidi } from "../public/core.js";
import { demoPlan, agentInput } from "../public/project.js";
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() =>
    document.addEventListener("DOMContentLoaded", () => {
      const d = document.getElementById("advancedAgent");
      if (d) d.open = true;
    }),
  );
});
async function saved(page) {
  const pending = page.waitForEvent("download");
  await page.locator("#saveProject").click();
  const d = await pending;
  return JSON.parse(await fs.readFile(await d.path(), "utf8"));
}
async function prompt(page, task = "compose") {
  await page.locator("#predictionMode").selectOption("rule");
  await page.locator(`[data-task="${task}"]`).click();
  await page.locator("#predict").click();
  await expect(page.locator("#proposal")).toBeVisible();
}
test("空白工程通过 Agent 创建多轨，预览隔离、接受、播放、撤销与 MIDI 导出", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await expect(page.locator("h1")).toHaveText("把想法写成音乐");
  expect((await saved(page)).tracks[0].notes).toHaveLength(0);
  await prompt(page);
  expect((await saved(page)).tracks).toHaveLength(1);
  await expect(page.locator("#trackList .track")).toHaveCount(3);
  await page.locator("#play").click();
  await expect(page.locator("#status")).toContainText("预览");
  await page.locator("#stop").click();
  await page.locator("#roll").focus();
  await page.keyboard.press("Tab");
  const project = await saved(page);
  expect(project.tracks).toHaveLength(3);
  expect(project.tracks.every((t) => t.notes.length)).toBe(true);
  const download = page.waitForEvent("download");
  await page.locator("#export").click();
  const d = await download;
  expect(importMidi(await fs.readFile(await d.path())).tracks).toHaveLength(3);
  await page.locator("#undo").click();
  expect((await saved(page)).tracks).toHaveLength(1);
  expect((await saved(page)).tracks[0].notes).toHaveLength(0);
  await page.locator("#redo").click();
  expect((await saved(page)).tracks).toHaveLength(3);
  expect(errors).toEqual([]);
});
test("保留自有旋律，配伴奏；取消不修改，接受后保留原音符", async ({ page }) => {
  await page.goto("/");
  await page.locator("#example").click();
  const original = await saved(page);
  await prompt(page, "accompany");
  await page.locator("#roll").focus();
  await page.keyboard.press("Escape");
  expect((await saved(page)).tracks).toHaveLength(1);
  await prompt(page, "accompany");
  await page.locator("#accept").click();
  const next = await saved(page);
  expect(next.tracks).toHaveLength(3);
  expect(next.tracks[0].notes).toEqual(original.tracks[0].notes);
});
test("手动编辑多轨、混音、撤销重做及自动恢复", async ({ page }) => {
  await page.goto("/");
  await page.locator("#canvas").click({ position: { x: 72, y: 445 } });
  expect((await saved(page)).tracks[0].notes).toHaveLength(1);
  await page.locator("#addTrack").click();
  await page
    .locator('#trackList .track.active select[aria-label$="音色"]')
    .selectOption("strings");
  await page.locator("#canvas").click({ position: { x: 116, y: 377 } });
  const project = await saved(page);
  expect(project.tracks).toHaveLength(2);
  expect(project.tracks[1].instrument).toBe("strings");
  await page.locator("#trackList .track.active button").first().click();
  expect((await saved(page)).tracks[1].mute).toBe(true);
  await page.reload();
  expect((await saved(page)).tracks).toHaveLength(2);
  expect((await saved(page)).tracks[1].mute).toBe(true);
  await page.locator("#trackList .track").last().click();
  await page.locator("#deleteTrack").click();
  expect((await saved(page)).tracks).toHaveLength(1);
  await page.locator("#undo").click();
  expect((await saved(page)).tracks).toHaveLength(2);
});
test("真实 Agent 请求整个多轨工程，结构化操作预览，失败保留工程", async ({
  page,
}) => {
  let fail = true;
  await page.route("**/api/agent", async (route) => {
    const data = route.request().postDataJSON();
    expect(data.mode).toBe("ai");
    expect(data.project.tracks).toHaveLength(1);
    expect(data.bars).toBe(4);
    if (fail)
      await route.fulfill({
        status: 503,
        json: { error: "后端未配置 OPENAI_API_KEY" },
      });
    else
      await route.fulfill({
        json: {
          plan: demoPlan(agentInput(data)),
          attempt_count: 1,
          duration_ms: 10,
          model: "test",
        },
      });
  });
  await page.goto("/");
  await page.locator('[data-task="compose"]').click();
  await page.locator("#predict").click();
  await expect(page.locator("#status")).toContainText("OPENAI_API_KEY");
  expect((await saved(page)).tracks[0].notes).toHaveLength(0);
  fail = false;
  await page.locator("#predict").click();
  await expect(page.locator("#proposal")).toBeVisible();
  await page.locator("#accept").click();
  expect((await saved(page)).tracks).toHaveLength(3);
});
test("多轨工程 JSON 与 MIDI 可重新打开", async ({ page }) => {
  await page.goto("/");
  await prompt(page);
  await page.locator("#accept").click();
  const project = await saved(page);
  await page.locator("#newProject").click();
  await page.locator("#openProject").setInputFiles({
    name: "project.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(project)),
  });
  expect((await saved(page)).tracks).toHaveLength(3);
  const pending = page.waitForEvent("download");
  await page.locator("#export").click();
  const d = await pending,
    bytes = await fs.readFile(await d.path());
  await page.locator("#newProject").click();
  await page.locator("#file").setInputFiles({
    name: "multi.mid",
    mimeType: "audio/midi",
    buffer: bytes,
  });
  expect((await saved(page)).tracks).toHaveLength(3);
});
test("播放期间轨道静音、音量和声像更新不中断播放", async ({ page }) => {
  await page.goto("/");
  await prompt(page);
  await page.locator("#accept").click();
  await page.locator("#play").click();
  await expect(page.locator("#play")).toBeDisabled();
  await page
    .locator("#trackList .track")
    .nth(1)
    .getByRole("button", { name: "和弦伴奏静音" })
    .click();
  await expect(page.locator("#play")).toBeDisabled();
  const mix = page
    .locator("#trackList .track")
    .nth(1)
    .getByRole("slider", { name: "和弦伴奏音量" });
  await mix.fill("0.3");
  await mix.dispatchEvent("change");
  await expect(page.locator("#play")).toBeDisabled();
  const p = await saved(page);
  expect(p.tracks[1].mute).toBe(true);
  expect(p.tracks[1].volume).toBe(0.3);
  await page.locator("#stop").click();
});
