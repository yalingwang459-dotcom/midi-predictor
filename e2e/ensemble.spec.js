import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
import { workflowInput } from "../public/music-workflows.js";
import { ensembleFixture } from "../test/fixtures/ensemble.js";
import { emptyProject, projectFromMidi } from "../public/project.js";
import { example } from "../public/core.js";
async function saved(page) {
  const wait = page.waitForEvent("download");
  await page.locator("#saveProject").click();
  const d = await wait;
  return JSON.parse(await fs.readFile(await d.path(), "utf8"));
}
async function load(page, p) {
  await page.locator("#openProject").setInputFiles({
    name: "project.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(p)),
  });
}
async function mockGeneration(page, requests = []) {
  await page.route("**/api/local/arrange", (route) => {
    const r = route.request().postDataJSON();
    requests.push(r);
    const input = workflowInput(r);
    return route.fulfill({
      json: {
        plan: ensembleFixture(input),
        model: "mock-arranger",
        latency_ms: 1200,
      },
    });
  });
}
test("已有旋律按场景一键八小节完整编配、独立副旋律、多轨导出再导入", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const requests = [];
  await mockGeneration(page, requests);
  await page.goto("/");
  await page.locator("#example").click();
  const original = await saved(page);
  await expect(page.locator("#creativeTask")).toHaveValue("ensemble");
  await page.locator("#musicScene").selectOption("story");
  await page.locator("#musicStyle").selectOption("cinematic");
  await page.locator("#musicPalette").selectOption("chamber");
  await page.locator("#wantCounter").check();
  await page.locator("#makeMusic").click();
  await expect(page.locator("#workflowStatus")).toContainText("生成成功");
  expect(requests[0].bars).toBe(8);
  expect(requests[0].scene).toBe("story");
  expect(requests[0].palette).toBe("chamber");
  expect((await saved(page)).tracks).toEqual(original.tracks);
  await expect(page.locator("#trackList .track")).toHaveCount(5);
  await page.locator("#compareSuggestion").click();
  await expect(page.locator("#status")).toContainText("建议版本");
  await page.locator("#stop").click();
  await page.locator("#acceptTop").click();
  const result = await saved(page);
  expect(result.tracks).toHaveLength(5);
  expect(result.bars).toBe(8);
  expect(result.tracks[0].notes.slice(0, 8)).toEqual(original.tracks[0].notes);
  const wait = page.waitForEvent("download");
  await page.locator("#export").click();
  const d = await wait;
  const imported = projectFromMidi(await fs.readFile(await d.path()));
  expect(imported.tracks).toHaveLength(5);
  expect(imported.tracks.map((t) => t.instrument)).toEqual(
    result.tracks.map((t) => t.instrument),
  );
  await page.locator("#undo").click();
  expect((await saved(page)).tracks).toEqual(original.tracks);
  expect(errors).toEqual([]);
});
test("从空白电子编曲后，所有声部同步延伸相同两小节", async ({ page }) => {
  const requests = [];
  await mockGeneration(page, requests);
  await page.goto("/");
  await page.locator("#creativeTask").selectOption("compose");
  await page.locator("#musicPalette").selectOption("electronic");
  await page.locator("#musicStyle").selectOption("electronic");
  await page.locator("#makeMusic").click();
  await expect(page.locator("#acceptTop")).toBeEnabled();
  await page.locator("#acceptTop").click();
  const before = await saved(page);
  expect(before.tracks.map((t) => t.instrument)).toEqual([
    "synth",
    "pad",
    "bass",
    "drums",
  ]);
  await page.locator("#creativeTask").selectOption("continue_all");
  await page.locator("#creativeBars").fill("2");
  await page.locator("#makeMusic").click();
  await expect(page.locator("#acceptTop")).toBeEnabled();
  await page.locator("#acceptTop").click();
  const after = await saved(page);
  expect(after.bars).toBe(10);
  expect(after.tracks).toHaveLength(4);
  for (let i = 0; i < 4; i++) {
    expect(
      after.tracks[i].notes.slice(0, before.tracks[i].notes.length),
    ).toEqual(before.tracks[i].notes);
    expect(after.tracks[i].notes.some((n) => n.start_beat >= 32)).toBe(true);
  }
  expect(requests[1].task).toBe("continue_all");
});
test("缺声部或一个音不被当作完整编曲；错误旁显且正式工程不变", async ({
  page,
}) => {
  await page.route("**/api/local/arrange", (route) =>
    route.fulfill({
      json: { plan: { summary: "只有一个音", operations: [] }, model: "mock" },
    }),
  );
  await page.goto("/");
  await page.locator("#example").click();
  const before = await saved(page);
  await page.locator("#makeMusic").click();
  await expect(page.locator("#workflowStatus")).toContainText("完整编曲");
  await expect(page.locator("#acceptTop")).toBeDisabled();
  expect((await saved(page)).tracks).toEqual(before.tracks);
});
test("编曲模型检查与点击下载不使用远程密钥，完成后提示就绪", async ({
  page,
}) => {
  const calls = [];
  await page.route("**/api/local/status", (route) =>
    route.fulfill({
      json: {
        available: true,
        model: "qwen3:0.6b",
        model_ready: true,
        arrangement_model: "qwen3:4b",
        arrangement_ready: false,
      },
    }),
  );
  await page.route("**/api/local/install-arranger", (route) => {
    calls.push(route.request().postDataJSON());
    return route.fulfill({ json: { model: "qwen3:4b", installed: true } });
  });
  await page.goto("/");
  await page.locator("#checkLocal").click();
  await expect(page.locator("#arrangerInfo")).toContainText("尚未安装");
  await page.locator("#installArranger").click();
  await expect(page.locator("#arrangerInfo")).toContainText("已安装");
  expect(calls).toEqual([{}]);
});
test("人工多声部示例可直接播放；八种真实采样在浏览器解码且输出有音频能量", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await page.locator("#ensembleExample").click();
  await expect(page.locator("#trackList .track")).toHaveCount(5);
  await expect(page.locator("#status")).toContainText("不是模型生成");
  await page.locator("#play").click();
  await expect(page.locator("#stop")).toBeEnabled();
  await page.locator("#stop").click();
  const results = await page.evaluate(async () => {
    const { SampleBank } = await import("/sample-bank.js");
    const { AudioEngine } = await import("/audio-engine.js");
    const context = new AudioContext(),
      bank = new SampleBank(),
      result = {};
    for (const id of [
      "piano",
      "epiano",
      "guitar",
      "strings",
      "bass",
      "flute",
      "synth",
      "pad",
    ]) {
      const samples = await bank.load(context, id);
      const sample = bank.closest(samples, 60);
      const offline = new OfflineAudioContext(1, 44100, 44100),
        engine = new AudioEngine();
      engine.context = offline;
      engine.instrumentSamples.set(id, samples);
      engine.note(
        { pitch: 60, velocity: 90 },
        id,
        0,
        0.7,
        offline.destination,
        "test",
      );
      const rendered = await offline.startRendering();
      const data = rendered.getChannelData(0);
      const rms = Math.sqrt(data.reduce((s, x) => s + x * x, 0) / data.length);
      result[id] = {
        count: samples.length,
        rms,
        duration: sample.buffer.duration,
      };
    }
    await context.close();
    return result;
  });
  for (const value of Object.values(results)) {
    expect(value.count).toBe(25);
    expect(value.rms).toBeGreaterThan(0.00001);
    expect(value.duration).toBeGreaterThan(0.05);
  }
  const distinct = new Set(Object.values(results).map((v) => v.rms.toFixed(6)));
  expect(distinct.size).toBeGreaterThan(5);
  expect(errors).toEqual([]);
});

test("编曲等待中可点击取消生成，迟到结果不写入工程", async ({ page }) => {
  let release;
  await page.route("**/api/local/arrange", async (route) => {
    await new Promise((r) => (release = r));
    await route
      .fulfill({ json: { plan: { summary: "迟到", operations: [] } } })
      .catch(() => {});
  });
  await page.goto("/");
  await page.locator("#example").click();
  const before = await saved(page);
  await page.locator("#makeMusic").click();
  await expect(page.locator("#makeMusic")).toBeDisabled();
  await expect(page.locator("#cancelTop")).toHaveText("取消生成");
  await page.locator("#cancelTop").click();
  await expect(page.locator("#workflowStatus")).toContainText("已取消");
  await expect(page.locator("#makeMusic")).toBeEnabled();
  release();
  expect((await saved(page)).tracks).toEqual(before.tracks);
  await expect(page.locator("#acceptTop")).toBeDisabled();
});

test("上次关闭建议预览后，再生成完整编配应显示并播放新声部", async ({
  page,
}) => {
  await mockGeneration(page);
  await page.goto("/");
  await page.locator("#example").click();
  await page.locator("#makeMusic").click();
  await expect(page.locator("#acceptTop")).toBeEnabled();
  await page.locator("#preview").uncheck();
  await expect(page.locator("#trackList .track")).toHaveCount(1);
  await page.locator("#cancelTop").click();
  await page.locator("#makeMusic").click();
  await expect(page.locator("#acceptTop")).toBeEnabled();
  await expect(page.locator("#preview")).toBeChecked();
  await expect(page.locator("#trackList .track")).toHaveCount(4);
  await page.locator("#play").click();
  await expect(page.locator("#status")).toContainText("建议预览");
  await page.locator("#stop").click();
});

test("生成依据显示推断与不确定性，可导出真实输入和结果用于比较，不声称识别风格", async ({
  page,
}) => {
  const requests = [];
  await mockGeneration(page, requests);
  await page.goto("/");
  await page.locator("#example").click();
  await page.locator("#creativeBars").fill("2");
  await page.locator("#makeMusic").click();
  await expect(page.locator("#acceptTop")).toBeEnabled();
  await expect(page.locator("#musicBasis")).toContainText("未识别风格");
  await expect(page.locator("#musicBasis")).toContainText("8 个旋律音符");
  const wait = page.waitForEvent("download");
  await page.locator("#exportMusicReport").click();
  const d = await wait;
  const report = JSON.parse(await fs.readFile(await d.path(), "utf8"));
  expect(report.style_recognized).toBe(false);
  expect(report.seed).toBe(requests[0].seed);
  expect(report.analysis.note_count).toBe(8);
  expect(report.plan.operations.length).toBeGreaterThanOrEqual(3);
  expect(report.review.method).toContain("不是审美评分");
  expect(report.voice_plan).toHaveLength(report.plan.operations.length);
  expect(report.input.project.tracks[0].notes).toHaveLength(8);
  expect(report.review.target.recognized_style).toBeNull();
});
