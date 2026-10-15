import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
async function save(page) {
  const pending = page.waitForEvent("download");
  await page.locator("#saveProject").click();
  const file = await pending;
  return JSON.parse(await fs.readFile(await file.path(), "utf8"));
}
const result = {
  candidates: [
    { pitch: 64, start_beat: 7.75, duration_beats: 0.5, velocity: 90 },
    { pitch: 67, start_beat: 7.75, duration_beats: 1, velocity: 85 },
  ],
  cache_hit: false,
  latency_ms: 25,
  model: "test-local",
  quality: "实验",
};
test("本地逐音符无需提示词或和弦，显示候选；接受前不写入正式工程", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/api/local/next", async (route) => {
    const input = route.request().postDataJSON();
    expect(input.chords).toBe("");
    expect(input.notes).toHaveLength(8);
    expect(input.requirements).toBeUndefined();
    await route.fulfill({ json: result });
  });
  await page.goto("/");
  await page.locator("#creativeTask").selectOption("next");
  await page.locator("#example").click();
  await page.locator("#nextNote").click();
  await expect(page.locator("#nextCandidates button")).toHaveCount(2);
  expect((await save(page)).tracks[0].notes).toHaveLength(8);
  await page.locator("#nextCandidates button").last().click();
  await page.locator("#roll").focus();
  await page.keyboard.press("Tab");
  const p = await save(page);
  expect(p.tracks[0].notes).toHaveLength(9);
  expect(p.tracks[0].notes.at(-1).pitch).toBe(67);
  expect(errors).toEqual([]);
});
test("本地模型不可用时说明原因；编辑后自动请求，Esc 取消不修改", async ({
  page,
}) => {
  let error = true;
  await page.route("**/api/local/next", async (route) => {
    await route.fulfill(
      error
        ? {
            status: 503,
            json: { error: "无法连接本机 Ollama，请先打开 Ollama" },
          }
        : { json: result },
    );
  });
  await page.goto("/");
  await page.locator("#creativeTask").selectOption("next");
  await page.locator("#example").click();
  await page.locator("#nextNote").click();
  await expect(page.locator("#localInfo")).toContainText("Ollama");
  error = false;
  await page.locator("#autoNext").check();
  await expect(page.locator("#nextCandidates button")).toHaveCount(2);
  await page.locator("#roll").focus();
  await page.keyboard.press("Escape");
  await expect(page.locator("#proposal")).toBeHidden();
  expect((await save(page)).tracks[0].notes).toHaveLength(8);
});
test("迟到的本地结果不覆盖用户新输入", async ({ page }) => {
  let release;
  await page.route("**/api/local/next", async (route) => {
    await new Promise((r) => (release = r));
    await route.fulfill({ json: result });
  });
  await page.goto("/");
  await page.locator("#creativeTask").selectOption("next");
  await page.locator("#example").click();
  await page.locator("#nextNote").click();
  await expect(page.locator("#nextNote")).toBeDisabled();
  await page.locator("#newProject").click();
  release();
  await expect(page.locator("#nextNote")).toBeEnabled();
  await expect(page.locator("#proposal")).toBeHidden();
  expect((await save(page)).tracks[0].notes).toHaveLength(0);
});
test("接受下一音符后自动请求新的上下文，不再需要填写提示词", async ({
  page,
}) => {
  const lengths = [];
  await page.route("**/api/local/next", async (route) => {
    const input = route.request().postDataJSON();
    lengths.push(input.notes.length);
    const start = Math.max(
      ...input.notes.map((n) => n.start_beat + n.duration_beats),
    );
    await route.fulfill({
      json: {
        candidates: [
          { pitch: 64, start_beat: start, duration_beats: 0.5, velocity: 90 },
        ],
        cache_hit: input.notes.length > 8,
        model: "test-local",
      },
    });
  });
  await page.goto("/");
  await page.locator("#creativeTask").selectOption("next");
  await page.locator("#example").click();
  await page.locator("#autoNext").check();
  await expect(page.locator("#nextCandidates button")).toHaveCount(1);
  await page.locator("#roll").focus();
  await page.keyboard.press("Tab");
  await expect.poll(() => lengths.includes(9)).toBe(true);
  await expect(page.locator("#nextCandidates button")).toHaveCount(1);
  expect((await save(page)).tracks[0].notes).toHaveLength(9);
  await expect(page.locator("#localInfo")).toContainText("缓存命中");
});
