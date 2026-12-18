// Run with test_avatar_long.py's isolated gateway. No real mic or model.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const p = await browser.newPage({
      locale: "zh-CN",
      viewport: { width: 1280, height: 900 },
    });
    p.setDefaultTimeout(6000);
    const errors = [];
    p.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    let vidu = false,
      renderReady = false;
    await p.route("**/status", (route) =>
      route.fulfill({
        json: {
          status: "推理未加载",
          ready: renderReady,
          standby: !renderReady,
          videoBackend: vidu ? "vidu-s3-nvfp4" : "realita-nvfp4",
          videoSize: vidu ? [544, 736] : [480, 640],
          viduWidth: 544,
          videoChoices: ["realita-nvfp4", "vidu-s3-nvfp4"],
        },
      }),
    );
    await p.route("**/chat-state", (route) =>
      route.fulfill({ json: { state: "standby" } }),
    );
    await p.goto("http://127.0.0.1:8786/");
    const read = async (selector) => (await p.textContent(selector)).trim();
    const language = (value) => p.selectOption("#language", value);
    const ready = () =>
      p.waitForFunction(
        () => !loading && libraryItems.length > 0 && libraryOnly,
      );
    await ready();
    assert.equal(await p.title(), "Sightar · Avatar Studio");
    assert.equal(await p.inputValue("#language"), "en");
    assert.equal(await read("#model"), "Not loaded");
    assert.equal(await p.inputValue("#videoEngine"), "realita-nvfp4");
    assert.ok(await p.isEnabled("#videoEngine"));
    assert.equal(await read("#go"), "Generate & play");
    assert.equal(await p.getAttribute("#again", "aria-label"), "Replay");
    await p.evaluate(() => {
      window.oldClip = clip;
      window.oldPerson = selectedAvatar;
    });
    await language("zh-CN");
    assert.equal(await p.title(), "心可达 · 数字人工作台");
    assert.equal(await read("#model"), "推理未加载");
    assert.equal(
      await p.getAttribute("#videoEngine", "aria-label"),
      "视频推理引擎",
    );
    assert.equal(await read("#go"), "生成并播放");
    assert.equal(await p.getAttribute("#again", "aria-label"), "重播");
    assert.ok(
      await p.evaluate(() => clip === oldClip && selectedAvatar === oldPerson),
    );
    await p.reload();
    await ready();
    assert.equal(await p.inputValue("#language"), "zh-CN");
    assert.equal(await read("#loadModels"), "加载推理模型");
    await p.click("#chatTab");
    await p.fill("#question", "保留 text");
    const greeting = await read("#messages");
    await language("en");
    assert.equal(await p.inputValue("#question"), "保留 text");
    assert.equal(await read("#messages"), greeting);
    assert.equal(await p.title(), "Sightar · Live Chat");
    assert.equal(await p.getAttribute("#question", "aria-label"), "Message");
    await p.click("#avatarsTab");
    assert.equal(await read("#libraryTitle"), "Avatars");
    await p.click("#createAvatar");
    assert.equal(await read("#editTitle"), "New avatar");
    assert.match(await read("#voice"), /Huayan/);
    assert.equal(await p.inputValue("#ttsEngine"), "local");
    await p.selectOption("#ttsEngine", "qwen3");
    assert.match(await read("#ttsEngine"), /Qwen3-TTS/);
    await p.click("#cancelAvatar");
    await language("zh-CN");
    assert.match(await read("#voice"), /华言/);
    assert.match(await read("#ttsEngine"), /标准/);
    await p.click("#uploadVoice");
    assert.equal(await read("#sampleVoice"), "▷ 试听合成");
    await p.click("#cancelImport");
    await p.click("#worksTab");
    await p.waitForFunction(() =>
      $("worksInfo").textContent.includes("暂无成品"),
    );
    await language("en");
    await p.waitForFunction(() =>
      $("worksInfo").textContent.includes("No videos yet"),
    );
    await p.reload();
    await ready();
    assert.equal(await p.title(), "Sightar · Videos");
    await p.click("#settingsTab");
    const speech = "#prompt-speech";
    const original = await p.inputValue(speech);
    await p.fill(speech, "A new prompt.");
    await p.click("#realitaSettings");
    assert.match(await p.inputValue(speech), /subject_definitions/);
    await p.fill("#prompt-motion", "Custom motion");
    await p.click("#savePrompts");
    await p.waitForFunction(
      () => $("promptStatus").textContent === "Settings saved.",
    );
    await p.click("#viduSettings");
    assert.equal(await p.inputValue(speech), "A new prompt.");
    await p.click("#savePrompts");
    await p.waitForFunction(
      () => $("promptStatus").textContent === "Settings saved.",
    );
    await p.reload();
    await ready();
    assert.equal(await p.inputValue(speech), "A new prompt.");
    await p.click("#reset-speech");
    assert.equal(await p.inputValue(speech), original);
    await p.click("#savePrompts");
    await p.waitForFunction(
      () => $("promptStatus").textContent === "Settings saved.",
    );
    await p.click("#realitaSettings");
    assert.equal(await p.inputValue("#prompt-motion"), "Custom motion");
    await p.click("#restoreEngine");
    await p.click("#savePrompts");
    await p.waitForFunction(
      () => $("promptStatus").textContent === "Settings saved.",
    );
    await language("zh-CN");
    assert.equal(await read("#settingsTitle"), "设置");
    await language("en");
    vidu = true;
    await p.click("#studioTab");
    await p.waitForFunction(
      () => $("screen").width === 544 && $("screen").height === 736,
    );
    assert.deepEqual(
      await p
        .locator("#videoSize option")
        .evaluateAll((a) => a.map((o) => o.value)),
      ["480", "512", "544", "576"],
    );
    assert.equal(await p.inputValue("#videoSize"), "544");
    assert.equal(await p.inputValue("#performanceMode"), "speech");
    assert.equal(await p.inputValue("#directionMode"), "auto");
    assert.equal(await p.inputValue("#expressionMode"), "auto");
    await p.selectOption("#directionMode", "import");
    const duration = await p.evaluate(() => clip.duration);
    const timelineFile = (end) => ({
      name: "timeline.json",
      mimeType: "application/json",
      buffer: Buffer.from(
        JSON.stringify([{ time_range: [0, end], prompt: "A".repeat(2000) }]),
      ),
    });
    await p.setInputFiles("#planFile", timelineFile(duration + 1));
    await p.waitForFunction(() => $("planSummary").classList.contains("bad"));
    await p.setInputFiles("#planFile", timelineFile(duration));
    await p.waitForSelector("#cueText");
    assert.equal((await p.inputValue("#cueText")).length, 2000);
    await p.click("#splitCue");
    assert.equal(await p.locator("#cueList button").count(), 2);
    await p.click("#mergeCue");
    await p.fill("#cueText", "An edited prompt.");
    await p.click("#applyPlan");
    await p.click("#editPlan");
    assert.equal(await p.inputValue("#cueText"), "An edited prompt.");
    await p.click("#cancelPlan");
    await p.selectOption("#directionMode", "auto");
    await p.selectOption("#performanceMode", "singing");
    assert.ok(await p.isVisible("#expressionMode"));
    await p.selectOption("#expressionMode", "neutral");
    renderReady = true;
    await p.waitForFunction(() => !$("go").disabled);
    assert.equal(await read("#go"), "Auto-direct & play");
    // Keep this CPU test isolated from the actual video engine.
    await p.evaluate(() => {
      window.origStart = start;
      window.submitted = [];
      start = () => window.submitted.push(window.director.rows());
      $("go").click();
      $("go").click();
    });
    assert.equal(await p.evaluate(() => submitted.length), 0);
    await p.click("#go");
    await p.waitForFunction(() => submitted.length === 1);
    assert.match(
      await p.evaluate(() => submitted[0][0].prompt),
      /# Dynamic Description/,
    );
    assert.ok(await p.isHidden("#timelineEditor"));
    assert.ok(
      !(await p.evaluate(() => submitted[0][0].prompt)).includes("smile"),
    );
    await p.selectOption("#expressionMode", "serious");
    assert.equal(await read("#go"), "Auto-direct & play");
    await p.click("#buildPlan");
    await p.waitForSelector("#cueText");
    assert.match(await p.inputValue("#cueText"), /# Dynamic Description/);
    await p.fill("#cueText", "Keep my edit");
    await p.click("#applyPlan");
    await p.click("#go");
    assert.equal(
      await p.evaluate(() => submitted[1][0].prompt),
      "Keep my edit",
    );
    await p.evaluate(() => {
      start = window.origStart;
    });
    renderReady = false;
    await p.selectOption("#directionMode", "fixed");
    await p.selectOption("#performanceMode", "singing");
    await language("zh-CN");
    assert.equal(
      await p.textContent("#performanceMode option:checked"),
      "演唱",
    );
    await language("en");
    await p.click("#chatTab");
    assert.ok(await p.isVisible("#videoSize"));
    assert.ok(await p.isHidden("#performanceMode"));
    assert.ok(await p.isHidden("#directionMode"));
    assert.ok(await p.isHidden("#expressionMode"));
    for (const width of [1280, 1024, 940, 768, 390, 320]) {
      await p.setViewportSize({ width, height: 900 });
      for (const lang of ["en", "zh-CN"]) {
        await language(lang);
        for (const id of [
          "studioTab",
          "chatTab",
          "avatarsTab",
          "worksTab",
          "settingsTab",
        ]) {
          await p.click("#" + id);
          const extra = await p.evaluate(
            () => document.documentElement.scrollWidth - innerWidth,
          );
          assert.equal(extra, 0, [id, width, lang, extra].join(" "));
        }
      }
    }
    assert.deepEqual(errors, []);
    console.log("Sightar bilingual UI PASS");
  } finally {
    await browser.close();
  }
})();
