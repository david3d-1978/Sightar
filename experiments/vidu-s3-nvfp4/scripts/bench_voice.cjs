// Feed PCM and delayed playback through the real AudioWorklet, VAD and /dialog.
const { chromium } = require("playwright-core");
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
const dir = process.argv[2];
(async () => {
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--autoplay-policy=no-user-gesture-required"],
  });
  const p = await browser.newPage({ viewport: { width: 1380, height: 900 } });
  const wait = (fn, timeout = 50000) =>
    p.waitForFunction(fn, null, { timeout });
  p.on("pageerror", (e) => console.error(e));
  try {
    const opened = Date.now();
    await p.goto("http://127.0.0.1:" + process.argv[3] + "/chat");
    await wait(() => !$("mic").disabled && standby.count === 108, 300000);
    console.log("chat ready ms", Date.now() - opened);
    const width = Number(process.env.SIGHTAR_TEST_WIDTH || 480);
    assert.equal(await p.inputValue("#videoSize"), String(width));
    assert.equal(await p.evaluate(() => $("screen").width), width);
    await p.evaluate((room) => {
      window.runs = [];
      window.questions = [];
      navigator.mediaDevices.getUserMedia = async () => {
        window.mix = ctx.createMediaStreamDestination();
        const delay = ctx.createDelay(),
          gain = ctx.createGain();
        delay.delayTime.value = 0.093;
        gain.gain.value = 0.45;
        playbackBus.connect(delay).connect(gain).connect(mix);
        if (room) {
          for (const [seconds, level] of [
            [0.137, 0.22],
            [0.21, 0.14],
            [0.32, 0.09],
          ]) {
            const delay = ctx.createDelay(),
              gain = ctx.createGain();
            delay.delayTime.value = seconds;
            gain.gain.value = level;
            playbackBus.connect(delay).connect(gain).connect(mix);
          }
        }
        return mix.stream;
      };
      function tick() {
        let r = runs.at(-1),
          t = performance.now();
        if (r && r !== current && !r.endAt) r.endAt = t;
        if (current?.chat) {
          if (current !== r) {
            r = current;
            r.errors = [];
            runs.push(r);
          }
          const time = ctx.getOutputTimestamp().contextTime;
          const span = r.spans.find((s) => s.start <= time && time < s.end);
          if (span && r.shown >= 0)
            r.errors.push(
              1000 * Math.abs(span.offset + time - span.start - r.shown / 24),
            );
        }
        requestAnimationFrame(tick);
      }
      tick();
    }, !!process.env.SIGHTAR_TEST_ROOM);
    await p.click("#mic");
    await wait(() => window.mix !== undefined);
    const turn = async (i) => {
      const data = fs
        .readFileSync(path.join(dir, "q" + i + ".pcm"))
        .toString("base64");
      await p.evaluate((data) => {
        const samples = new Float32Array(
          Uint8Array.from(atob(data), (c) => c.charCodeAt(0)).buffer,
        );
        const src = ctx.createBufferSource();
        src.buffer = ctx.createBuffer(1, samples.length, 32000);
        src.buffer.copyToChannel(samples, 0);
        src.connect(mix);
        const start = performance.now();
        questions.push({ start, end: start + samples.length / 32 });
        src.start();
      }, data);
      await wait(
        () =>
          runs.length >= questions.length ||
          $("message").classList.contains("error"),
        16000,
      );
      await wait(
        () =>
          runs.at(-1)?.playStarted || $("message").classList.contains("error"),
        18000,
      );
      assert.equal(await p.evaluate(() => runs.length), i + 1);
      if (i === 1 || i === 4) {
        await p.waitForTimeout(950);
        assert(
          await p.evaluate(() => current === runs.at(-1) && !!current),
          "early interruption",
        );
      } else {
        await wait(() => !current && !!runs.at(-1)?.endAt);
        await p.waitForTimeout(process.env.SIGHTAR_TEST_ROOM ? 1550 : 540);
        assert.equal(
          await p.evaluate(() => runs.length),
          i + 1,
          "phantom turn",
        );
      }
      const results = await p.evaluate(() =>
        runs.map((r, j) => {
          const ms = (x) => Math.round(x - r.started),
            q = questions[j];
          return {
            turn: j,
            transcriptAck: ms(r.recognized),
            token: ms(r.firstToken),
            pcm: ms(r.firstPcm),
            jpeg: ms(r.firstArrival),
            play: ms(r.playStarted),
            endpoint: Math.round(r.started - q.end),
            endToPlay: Math.round(r.playStarted - q.end),
            cutMs:
              [1, 4].includes(j) && questions[j + 1]
                ? Math.round(r.endAt - questions[j + 1].start)
                : null,
            frames: r.frames.length,
            expected: r.total,
            complete: r.done,
            parts: r.parts.length,
            gapMs: Math.round(
              1000 *
                r.spans.reduce(
                  (a, s, k, b) =>
                    a + (k ? Math.max(0, s.start - b[k - 1].end) : 0),
                  0,
                ),
            ),
            syncP95: Math.round(
              r.errors.slice().sort((a, b) => a - b)[
                Math.floor(0.95 * r.errors.length)
              ],
            ),
            answer: r.spokenText,
          };
        }),
      );
      console.log(JSON.stringify(results.slice(-2)));
      fs.writeFileSync(
        path.join(dir, "turns.json"),
        JSON.stringify(results, null, 2),
      );
    };
    for (let i = 0; i < 8; i++) await turn(i);
    const final = await p.evaluate(() =>
      runs.map((r) => ({
        played: r.shown,
        frames: r.frames.length,
        total: r.total,
        done: r.done,
        parts: r.parts.length,
      })),
    );
    assert.equal(final.length, 8);
    for (const [i, r] of final.entries()) {
      if (i === 1 || i === 4) assert(r.played > 0 && r.played < r.total - 1);
      else assert(r.done && r.frames === r.total && r.played === r.total - 1);
    }
    console.log("PASS");
  } finally {
    console.log(
      await p.evaluate(() => [
        $("message").textContent,
        $("messages").innerText.slice(-540),
      ]),
    );
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
