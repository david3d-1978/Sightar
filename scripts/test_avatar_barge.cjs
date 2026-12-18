// Real turn interruption with Chrome's virtual microphone. Use a speech WAV
// containing 0.6 s leading silence and at least 8 s of trailing silence.
const assert = require("node:assert/strict"),
  path = require("node:path");
const { chromium } = require("playwright-core");
(async () => {
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: [
      "--use-fake-device-for-media-stream",
      "--use-fake-ui-for-media-stream",
      "--use-file-for-fake-audio-capture=" + path.resolve(process.argv[2]),
    ],
  });
  const page = await browser.newPage({
    viewport: { width: 1380, height: 900 },
  });
  const errors = [];
  page.on("pageerror", (e) => {
    console.error(e);
    errors.push(e.message);
  });
  const wait = (fn) => page.waitForFunction(fn, null, { timeout: 95000 });
  const stats = () =>
    page.evaluate(() => ({
      msg: document.querySelector("#message").textContent,
      flag: document.querySelector("#flag").textContent,
      log: document.querySelector("#messages").innerText.slice(-140),
      idle: standby.count,
    }));
  try {
    await page.addInitScript(() => localStorage.setItem("sightar.language", "zh-CN"));
    await page.goto("http://127.0.0.1:8765/chat");
    await wait(
      () => standby.count === 72 && !document.querySelector("#mic").disabled,
    );
    const snap = () =>
      page.evaluate(() =>
        document.querySelector("#screen").toDataURL("image/jpeg", 0.45),
      );
    const first = await snap();
    await page.waitForTimeout(750);
    assert.notEqual(first, await snap());
    console.log(await stats());
    await page.screenshot({ path: "outputs/chat_standby.png" });
    async function send() {
      await page.fill(
        "#question",
        "请复述：春天的花开了，公园里到处都是鲜艳的花朵。我们一起出去散散步，感受春天的气息吧。",
      );
      await page.click("#sendText");
      await page.evaluate(() => {
        window.before = current;
        window.started = performance.now();
      });
      await wait(() => !current || current.shown > 0);
      console.log(
        "start",
        await stats(),
        await page.evaluate(() => performance.now() - started),
      );
      assert(await page.evaluate(() => !!current));
    }
    await send();
    // Feed the real scheduled answer back after 93 ms. The virtual
    // microphone question arrives over a second later, on top of echo.
    if (process.env.MIX_ECHO) {
      await page.evaluate(() => {
        const devices = navigator.mediaDevices;
        const get = devices.getUserMedia.bind(devices);
        devices.getUserMedia = async (opts) => {
          const stream = await get(opts);
          const mix = ctx.createMediaStreamDestination();
          const room = ctx.createDelay();
          room.delayTime.value = 0.093;
          const volume = ctx.createGain();
          volume.gain.value = 0.55;
          playbackBus.connect(room).connect(volume).connect(mix);
          const near = ctx.createDelay(2);
          near.delayTime.value = 1.35;
          ctx.createMediaStreamSource(stream).connect(near).connect(mix);
          const track = mix.stream.getAudioTracks()[0];
          const stop = track.stop.bind(track);
          track.stop = () => {
            playbackBus.disconnect(room);
            stream.getTracks().forEach((t) => t.stop());
            stop();
          };
          return mix.stream;
        };
      });
    }
    await page.click("#mic");
    if (process.env.MIX_ECHO) {
      await page.waitForTimeout(1500);
      assert(
        await page.evaluate(() => current === before),
        "echo interrupted playback",
      );
    }
    await wait(
      () =>
        document.querySelector("#messages").textContent.includes("语音打断") ||
        before.done,
    );
    console.log(
      "cut",
      await stats(),
      await page.evaluate(() => [
        before.frames.length,
        before.total,
        before.shown,
        before.done,
      ]),
    );
    assert(
      await page.evaluate(() =>
        document.querySelector("#messages").textContent.includes("语音打断"),
      ),
    );
    await wait(() => current && current !== before);
    await page.evaluate(() => (window.follow = current));
    await wait(() => !current);
    if ((await page.getAttribute("#mic", "aria-pressed")) === "true")
      await page.click("#mic");
    console.log("follow", await stats());
    if (process.env.MIX_ECHO) assert.match((await stats()).log, /我叫什么名字/);
    assert(
      await page.evaluate(
        () => follow.done && follow.frames.length === follow.total,
      ),
    );
    await send();
    await wait(() => !current);
    const result = await page.evaluate(() => [
      before.parts.length,
      before.frames.length,
      before.total,
      before.spans.filter((s, i, a) => i && s.start - a[i - 1].end > 0.001)
        .length,
    ]);
    console.log("full", result, await stats());
    assert.equal(result[1], result[2]);
    assert.equal(result[0], 2);
    await page.waitForTimeout(450);
    const idle = await snap();
    await page.waitForTimeout(500);
    assert.notEqual(idle, await snap());
    await page.click("#studioTab");
    assert.equal(await page.evaluate(() => standby.count), 72);
    const studioIdle = await snap();
    await page.waitForTimeout(500);
    assert.notEqual(studioIdle, await snap());
    await page.click("#avatarsTab");
    assert.equal(await page.evaluate(() => standby.count), 0);
    assert.deepEqual(errors, []);
  } catch (e) {
    console.log(await stats());
    throw e;
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
