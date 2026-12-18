// Optional browser smoke test. Requires playwright-core and local Chrome.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.addInitScript(() => localStorage.setItem("sightar.language", "zh-CN"));
    await page.goto("http://127.0.0.1:8765/");
    const wait = (fn) => page.waitForFunction(fn, null, { timeout: 180000 });
    await wait(() => !document.querySelector("#go").disabled);
    const files = process.argv.slice(2);
    for (const file of files.length ? files : [null, null]) {
      if (file) await page.setInputFiles("#sound", file);
      await wait(() => !document.querySelector("#go").disabled);
      await page.evaluate(() => {
        document.querySelector("#go").addEventListener("click", () => {
          window.clickedAt = performance.now();
          window.firstAt = window.playAt = null;
          const sample = () => {
            if (!current) return;
            if (current.frames.length) window.firstAt ??= performance.now();
            if (current.shown >= 0 && document.querySelector("#flag").textContent === "播放中")
              window.playAt = performance.now();
            else requestAnimationFrame(sample);
          };
          requestAnimationFrame(sample);
        }, { once: true });
      });
      await page.click("#go");
      await wait(() => !current || current.spans.length > 0);
      const result = await page.evaluate(async () => {
        if (!current)
          throw new Error(document.querySelector("#message").textContent);
        const run = current;
        const initial = run.frames.length;
        const diffs = [];
        while (current) {
          await new Promise(requestAnimationFrame);
          const t = ctx.getOutputTimestamp().contextTime;
          const s = run.spans.find((s) => s.start <= t && t < s.end);
          if (s)
            diffs.push(
              Math.abs(s.offset + t - s.start - run.shown / 24) * 1000,
            );
        }
        return {
          initial,
          firstMs: Math.round(window.firstAt - window.clickedAt),
          playingMs: Math.round(window.playAt - window.clickedAt),
          received: run.frames.length,
          total: run.total,
          complete: run.done && run.samples === clip.length,
          gaps: run.spans.filter(
            (s, i, a) => i && s.start - a[i - 1].end > 0.001,
          ).length,
          maxClockMs: Math.max(...diffs),
          fps: document.querySelector("#fps").textContent,
        };
      });
      console.log(file || "sample", result);
      assert.equal(result.received, result.total);
      assert.ok(result.complete);
      if (result.total >= 72) assert.ok(result.initial < result.total);
    }
    await page.click("#again");
    await wait(() => current?.shown >= 1);
    await page.click("#go");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
