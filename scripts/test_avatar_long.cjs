const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage();
    page.on("pageerror", console.error);
    await page.route("**/chat-state", (route) =>
      route.fulfill({ json: { state: "standby" } }),
    );
    await page.addInitScript(() =>
      localStorage.setItem("sightar.language", "zh-CN"),
    );
    await page.goto("http://127.0.0.1:8786/");
    await page.waitForFunction(() => !document.querySelector("#go").disabled);
    const checkIdle = async () => {
      await page.waitForFunction(
        () => standby.count === 72 && $("flag").textContent === "待机中",
      );
      const sample = () =>
        page.evaluate(() => display.getImageData(1, 1, 1, 1).data[0]);
      const color = await sample();
      await page.waitForFunction(
        (color) => display.getImageData(1, 1, 1, 1).data[0] !== color,
        color,
      );
    };
    await checkIdle();
    await page.click("#chatTab");
    await checkIdle();
    await page.click("#studioTab");
    await checkIdle();
    await page.setInputFiles("#sound", process.argv[2]);
    await page.waitForFunction(
      () => clip?.length === 420 * 32000 + 753 && !loading,
    );
    await page.click("#go");
    await page.waitForFunction(
      () => !current || (current.done && current.shown > 0),
    );
    const result = await page.evaluate(() => [
      current?.frames.length,
      document.querySelector("#message").textContent,
    ]);
    assert.equal(result[0], 10081, result[1]);
    assert.equal(await page.evaluate(() => current.batchFrames), 13);
    await page.click("#go");
    await page.click("#again");
    await page.waitForFunction(() => current?.shown > 0);
    await page.evaluate(() => {
      window.replaying = current;
    });
    await page.selectOption("#language", "en");
    assert.equal(await page.textContent("#go span"), "Stop");
    assert.ok(
      await page.evaluate(
        () => current && current === replaying && recording === current.frames,
      ),
    );
    await page.selectOption("#language", "zh-CN");
    assert.equal(await page.textContent("#go span"), "停止");
    const rail = await page.locator("#seek").boundingBox();
    for (const x of [0.75, 0.2]) {
      await page.mouse.move(rail.x + rail.width * 0.45, rail.y + 10);
      await page.mouse.down();
      await page.mouse.move(rail.x + rail.width * x, rail.y + 10, { steps: 5 });
      await page.mouse.up();
      await page.waitForFunction(
        (x) =>
          current?.spans.length &&
          Math.abs(current.shown / current.total - x) < 0.05 &&
          Math.abs(current.spans[0].offset / clip.duration - x) < 0.05,
        x,
        { timeout: 4000 },
      );
    }
    await page.click("#go");
    await checkIdle();
    await page.click("#worksTab");
    assert.equal(await page.evaluate(() => standby.count), 0);
    await page.reload();
    await page.waitForSelector(".workCover");
    assert.equal(await page.textContent(".workBody a"), "下载 MP4");
    await page.selectOption("#language", "en");
    await page.waitForFunction(
      () =>
        document.querySelector(".workBody a")?.textContent === "Download MP4",
    );
    await page.selectOption("#language", "zh-CN");
    await page.waitForFunction(
      () => document.querySelector(".workBody a")?.textContent === "下载 MP4",
    );
    await page.click(".workCover");
    await page.waitForFunction(() => movie.currentTime > 0);
    await page.evaluate(() => (movie.currentTime = 398));
    await page.waitForFunction(() => !movie.seeking && movie.currentTime > 398);
    await page.click("#closeWork");
    const pending = page.waitForEvent("download");
    await page.click(".workBody a");
    const download = await pending;
    assert.equal(await download.failure(), null);
    await download.saveAs(process.argv[2].replace(/\.wav$/, ".mp4"));
    const works = await page.evaluate(
      async () => await (await fetch("/work-list")).json(),
    );
    assert.equal(
      require("node:fs").statSync(await download.path()).size,
      works[0].size,
    );
    console.log(
      "seek both directions, library reload, MP4 playback/seek and download",
      works[0].size,
    );
    page.once("dialog", (d) => d.accept());
    await page.click(".workBody button");
    await page.waitForFunction(() =>
      document.querySelector("#worksInfo").textContent.includes("暂无成品"),
    );
    console.log("Received all 10081 mock frames, started playback and replay");
  } finally {
    await browser.close();
  }
})();
