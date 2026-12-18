// Requires playwright-core, a running avatar server, and a speech WAV with
// a short trailing silence. Chrome receives only the supplied virtual mic.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
(async () => {
  const args = [
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
  ];
  if (process.argv[2])
    args.push(
      "--use-file-for-fake-audio-capture=" + path.resolve(process.argv[2]),
    );
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1400, height: 900 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    const wait = (fn) => p.waitForFunction(fn, null, { timeout: 100000 });
    await p.addInitScript(() => localStorage.setItem("sightar.language", "zh-CN"));
    await p.goto("http://127.0.0.1:" + (process.env.AVATAR_TEST_PORT || "8765") + "/");
    await p.click("#chatTab");
    await wait(() => !document.querySelector("#mic").disabled);
    async function turn(text, cancel = false) {
      await wait(() => !document.querySelector("#mic").disabled);
      if (text) {
        await p.fill("#question", text);
        await p.click("#sendText");
      } else await p.click("#mic");
      await wait(
        () =>
          current?.chat ||
          document.querySelector("#message").classList.contains("error"),
      );
      await p.evaluate(() => {
        if (!current)
          throw Error(document.querySelector("#message").textContent);
        window.run = current;
        window.playAt = null;
        window.clockErrors = [];
        function sample() {
          if (current !== window.run) return;
          const time = ctx.getOutputTimestamp().contextTime;
          const span = current.spans.find(
            (s) => s.start <= time && time < s.end,
          );
          if (span) {
            window.playAt ??= performance.now();
            clockErrors.push(
              Math.abs(span.offset + time - span.start - current.shown / 24) *
                1000,
            );
          }
          requestAnimationFrame(sample);
        }
        sample();
      });
      await wait(() => !current || current.shown >= 0);
      if (cancel) await p.click("#interrupt");
      await wait(() => !current);
      if (!text && (await p.getAttribute("#mic", "aria-pressed")) === "true")
        await p.click("#mic");
      const stats = await p.evaluate(() => ({
        status: document.querySelector("#message").textContent,
        segments: run.parts.length,
        asrMs: Math.round(run.recognized - run.started),
        tokenMs: Math.round(run.firstToken - run.started),
        ttsMs: Math.round(run.firstPcm - run.started),
        firstMs: Math.round(run.firstArrival - run.started),
        startMs: playAt ? Math.round(playAt - run.started) : null,
        frames: run.frames.length,
        total: run.total,
        done: run.done,
        gaps: run.spans.filter((s, i, a) => i && s.start - a[i - 1].end > 0.001)
          .length,
        gapMs: Math.round(
          1000 *
            run.spans.reduce(
              (sum, s, i, a) =>
                sum + (i ? Math.max(0, s.start - a[i - 1].end) : 0),
              0,
            ),
        ),
        maxOffsetMs: Math.max(...clockErrors),
        p95OffsetMs: clockErrors.slice().sort((a, b) => a - b)[
          Math.floor(clockErrors.length * 0.95)
        ],
        endMs: Math.round(performance.now() - run.started),
        samples: run.samples,
      }));
      console.log(stats);
      if (cancel) assert.equal(stats.status, "已打断");
      else {
        assert.ok(
          stats.done && stats.frames === stats.total && stats.frames > 0,
        );
        assert.equal(stats.samples, Math.round((stats.frames * 32000) / 24));
        assert.ok(Number.isFinite(stats.maxOffsetMs));
      }
    }
    await turn("你好，我叫小明，很高兴见到你。");
    if (process.argv[2]) await turn("");
    await turn("请讲一个很短的小故事。", true);
    await turn(
      "请复述：春天的花开了，公园里到处都是鲜艳的花朵。我们一起出去散散步，感受春天的气息吧。",
    );
    for (let i = 0; i < Number(process.env.EXTRA_TURNS || 0); i++) {
      await turn(
        [
          "你还记得我叫什么吗？",
          "一句话介绍杭州。",
          "推荐一道家常菜。",
          "用一句话鼓励我。",
          "你喜欢什么颜色？",
          "一句话形容春天。",
        ][i % 6],
      );
    }
    await p.click("#clearChat");
    assert.equal(await p.locator("#messages p").count(), 1);
    await p.click("#studioTab");
    await p.click("#go");
    await wait(() => !current);
    await wait(() => standby.count === 72 && document.querySelector("#flag").textContent === "待机中");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
