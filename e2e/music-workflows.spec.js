import { test, expect } from "@playwright/test";
import fs from "node:fs/promises";
import { emptyProject, newTrack } from "../public/project.js";
import { example } from "../public/core.js";
const note = (pitch, start_beat, duration_beats = 1) => ({
  pitch,
  start_beat,
  duration_beats,
  velocity: 75,
});
async function save(page) {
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
function project() {
  const p = emptyProject();
  p.tracks[0].notes = example();
  const t = newTrack("和弦背景", "epiano", "accompaniment");
  t.notes = [note(60, 8, 2), note(64, 8, 2), note(67, 8, 2)];
  p.tracks.push(t);
  return p;
}
function operation(p, extra = {}) {
  return {
    action: "append",
    target_track_id: p.tracks[0].id,
    name: p.tracks[0].name,
    instrument: p.tracks[0].instrument,
    role: p.tracks[0].role,
    notes: [note(64, 8)],
    ...extra,
  };
}
test("默认无需指令，下一音符自动带入其他声部；换组改变采样编号", async ({
  page,
}) => {
  const requests = [];
  await page.route("**/api/local/next", async (route) => {
    const r = route.request().postDataJSON();
    requests.push(r);
    await route.fulfill({
      json: {
        model: "test-local",
        candidates: [note(64, 7.75)],
        cache_hit: false,
      },
    });
  });
  await page.goto("/");
  await expect(page.locator("#requirements")).toBeHidden();
  await page.locator("#creativeTask").selectOption("next");
  await load(page, project());
  await page.locator("#nextNote").click();
  await expect(page.locator("#nextCandidates button")).toHaveCount(1);
  expect(requests[0].voices[0].name).toBe("和弦背景");
  expect(requests[0].voices[0].notes).toHaveLength(3);
  expect(requests[0].requirements).toBeUndefined();
  await page.locator("#moreCandidates").click();
  await expect.poll(() => requests.length).toBe(2);
  expect(requests[1].variation).toBe(1);
});
test("已有旋律短句续写，先预览，接受后只追加选中轨道", async ({ page }) => {
  const p = project();
  await page.route("**/api/local/arrange", async (route) => {
    const input = route.request().postDataJSON();
    expect(input.task).toBe("phrase");
    expect(input.project.tracks).toHaveLength(2);
    expect(input.requirements).toBeUndefined();
    await route.fulfill({
      json: {
        model: "test",
        latency_ms: 100,
        plan: {
          summary: "保留旋律与伴奏，追加下一句",
          operations: [operation(p)],
        },
      },
    });
  });
  await page.goto("/");
  await load(page, p);
  await page.locator("#creativeTask").selectOption("phrase");
  await page.locator("#makeMusic").click();
  await expect(page.locator("#proposal")).toBeVisible();
  expect((await save(page)).tracks[0].notes).toHaveLength(8);
  await page.locator("#compareOriginal").click();
  await expect(page.locator("#status")).toContainText("原工程");
  await page.locator("#compareSuggestion").click();
  await expect(page.locator("#status")).toContainText("建议版本");
  await page.locator("#stop").click();
  await page.locator("#acceptTop").click();
  const next = await save(page);
  expect(next.tracks[0].notes).toHaveLength(9);
  expect(next.tracks[1]).toEqual(p.tracks[1]);
});
test("空缺补全只插入休止，不改变前后的音符", async ({ page }) => {
  const p = project();
  p.tracks[0].notes = [note(60, 0), note(67, 3)];
  await page.route("**/api/local/arrange", (route) =>
    route.fulfill({
      json: {
        model: "test",
        latency_ms: 10,
        plan: {
          summary: "补空缺",
          operations: [operation(p, { notes: [note(62, 1), note(64, 2)] })],
        },
      },
    }),
  );
  await page.goto("/");
  await load(page, p);
  await page.locator("#creativeTask").selectOption("gap");
  await page.locator("#makeMusic").click();
  await expect(page.locator("#proposal")).toBeVisible();
  await page.locator("#acceptTop").click();
  const next = await save(page);
  expect(next.tracks[0].notes.slice(0, 2)).toEqual(p.tracks[0].notes);
  expect(next.tracks[0].notes).toHaveLength(4);
});
test("增加对旋律是独立、较轻的新声部，取消不改正式工程", async ({ page }) => {
  const p = project();
  await page.route("**/api/local/arrange", (route) =>
    route.fulfill({
      json: {
        model: "test",
        latency_ms: 10,
        plan: {
          summary: "对旋律",
          operations: [
            operation(p, {
              action: "create",
              target_track_id: "",
              name: "对旋律",
              role: "counter",
              instrument: "strings",
              notes: [note(67, 0, 0.5), note(65, 1, 0.5)],
            }),
          ],
        },
      },
    }),
  );
  await page.goto("/");
  await load(page, p);
  await page.locator("#creativeTask").selectOption("counter");
  await page.locator("#makeMusic").click();
  await expect(page.locator("#trackList .track")).toHaveCount(3);
  await page.locator("#cancelTop").click();
  expect((await save(page)).tracks).toHaveLength(2);
  await page.locator("#makeMusic").click();
  await page.locator("#acceptTop").click();
  const next = await save(page);
  expect(next.tracks[2].role).toBe("counter");
  expect(next.tracks[2].volume).toBeLessThan(next.tracks[0].volume);
  expect(next.tracks[0]).toEqual(p.tracks[0]);
});
function wav() {
  const rate = 22050,
    length = rate,
    buffer = Buffer.alloc(44 + length * 2);
  buffer.write("RIFF");
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write("WAVEfmt ", 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(rate, 24);
  buffer.writeUInt32LE(rate * 2, 28);
  buffer.writeUInt16LE(2, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write("data", 36);
  buffer.writeUInt32LE(length * 2, 40);
  for (let i = 0; i < length; i++)
    buffer.writeInt16LE(
      Math.round(Math.sin((i * 2 * Math.PI * 261.63) / rate) * 5000),
      44 + i * 2,
    );
  return buffer;
}
test("采样只在浏览器解码试听，不上传；区域播放和声部平衡可用", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  let upload = false;
  page.on("request", (r) => {
    if (r.method() === "POST") upload = true;
  });
  await page.goto("/");
  await page.locator("#example").click();
  await page
    .locator("#sampleFile")
    .setInputFiles({ name: "C4.wav", mimeType: "audio/wav", buffer: wav() });
  await expect(page.locator("#sampleInfo")).toContainText("C4.wav");
  await page.locator("#hearTrack").click();
  await expect(page.locator("#status")).toContainText("只试听");
  await page.locator("#stop").click();
  await page.locator("#hearRegion").click();
  await expect(page.locator("#status")).toContainText("所选区域");
  await page.locator("#stop").click();
  await page.locator("#balanceMix").click();
  await expect(page.locator("#status")).toContainText("平衡");
  await page.locator("#clearSample").click();
  await expect(page.locator("#sampleInfo")).toContainText("恢复");
  expect(upload).toBe(false);
  expect(errors).toEqual([]);
});

test("编曲失败原因显示在生成按钮旁，原工程保留；旧后端明确提示重启", async ({
  page,
}) => {
  await page.goto("/");
  const p = project();
  await load(page, p);
  await page.locator("#creativeTask").selectOption("accompany");
  await page.route("**/api/local/arrange", (route) =>
    route.fulfill({
      status: 422,
      json: { error: "声部生成结果验证失败：音符超出创作范围" },
    }),
  );
  await page.locator("#makeMusic").click();
  await expect(page.locator("#workflowStatus")).toContainText(
    "音符超出创作范围",
  );
  expect((await save(page)).tracks).toEqual(p.tracks);
  await page.route("**/api/local/arrange", (route) =>
    route.fulfill({ status: 404, body: "Not found" }),
  );
  await page.locator("#makeMusic").click();
  await expect(page.locator("#workflowStatus")).toContainText("停止旧程序");
  await expect(page.locator("#makeMusic")).toBeEnabled();
});
