// Pass a synthetic reference WAV (2–15 s) as argument. Only creates a temporary voice.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--mute-audio"],
  });
  const p = await b.newPage({ viewport: { width: 1280, height: 850 } });
  const name = "上传测试" + Date.now();
  const errors = [];
  p.on("pageerror", (e) => {
    errors.push(e.message);
    console.error(e.message);
  });
  p.setDefaultTimeout(15000);
  try {
    await p.addInitScript(() => localStorage.setItem("sightar.language", "zh-CN"));
    await p.goto("http://127.0.0.1:8765/avatars");
    await p.waitForFunction(() => !loading && voiceList.length);
    const original = await p.evaluate(() => libraryItems);
    await p.click("#createAvatar");
    await p.click("#addVoice");
    await p.setInputFiles("#voiceFile", process.argv[2]);
    await p.waitForFunction(() => !$("referenceText").disabled);
    const text = await p.inputValue("#referenceText");
    console.log("ASR", text);
    assert(text.length > 2);
    await p.fill("#voiceName", name);
    await p.fill("#referenceText", text.replace(/[。！]$/, "") + "！");
    await p.fill("#sampleSentence", "今天天气真不错，我们去公园走走吧。");
    await p
      .locator("#voiceImport")
      .screenshot({ path: "outputs/voice-import.png" });
    await p.click("#hearReference");
    await p.waitForFunction(() => !!importPlayer);
    await p.click("#hearReference");
    await p.click("#sampleVoice");
    await p.waitForFunction(() => !!importPlayer);
    console.log(
      "synth duration",
      await p.evaluate(() => importPlayer.buffer.duration),
    );
    await p.click("#sampleVoice");
    await p.click("#saveVoice");
    await p.waitForFunction(() => !importBox.open);
    const key = await p.inputValue("#voice");
    assert(key.startsWith("custom_"));
    await p.click("#cancelEdit");
    await p.reload();
    await p.waitForFunction((k) => voiceList.some((v) => v.key === k), key);
    const listen = p
      .locator(".customRow")
      .filter({ hasText: name })
      .locator("button")
      .first();
    await listen.click();
    await p.waitForFunction(() => playingVoice?.audio?.currentTime > 0);
    await listen.click();
    await p.click("#createAvatar");
    await p.selectOption("#voice", key);
    await p.click("#previewVoice");
    await p.waitForFunction(() => playingVoice?.audio?.currentTime > 0);
    await p.click("#previewVoice");
    await p.click("#cancelEdit");
    await p.setViewportSize({ width: 390, height: 750 });
    await p.click("#uploadVoice");
    await p.setInputFiles("#voiceFile", process.argv[2]);
    await p.waitForFunction(() => !$("referenceText").disabled);
    await p.fill("#voiceName", name);
    await p.click("#saveVoice");
    await p.waitForFunction(() =>
      $("importStatus").textContent.includes("已存在"),
    );
    assert(
      await p.evaluate(
        () => importBox.scrollWidth <= importBox.clientWidth + 1,
      ),
    );
    await p.click("#cancelImport");
    await p
      .locator(".customRow")
      .filter({ hasText: name })
      .getByText("删除")
      .click();
    await p.click("#confirmVoiceDelete");
    await p.waitForFunction((k) => !voiceList.some((v) => v.key === k), key);
    assert.deepEqual(await p.evaluate(() => libraryItems), original);
    assert.deepEqual(errors, []);
    console.log(
      "preview, selection, reload, duplicate, deletion, unchanged avatars OK",
    );
  } catch (e) {
    console.error(
      await p.evaluate(() => [
        $("importStatus").textContent,
        $("voiceNote").textContent,
      ]),
    );
    throw e;
  } finally {
    await p.evaluate(async (n) => {
      const list = await (await fetch("/voices")).json();
      const temp = list.find((v) => v.custom && v.name === n);
      if (temp) await voiceRequest({ action: "delete", key: temp.key });
    }, name);
    await b.close();
  }
})().catch((e) => {
  console.error(e.message.slice(0, 350));
  process.exitCode = 1;
});
