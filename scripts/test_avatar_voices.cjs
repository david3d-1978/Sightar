// No changes to saved avatars, no GPU. Test the editor on a running server.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--mute-audio"],
  });
  const p = await browser.newPage({ viewport: { width: 1280, height: 850 } });
  p.on("pageerror", console.error);
  try {
    await p.goto("http://127.0.0.1:8765/avatars");
    await p.waitForFunction(() => !loading && libraryItems.length > 0);
    const before = await p.evaluate(() => libraryItems);
    console.log(before.map((a) => [a.name, a.voice]));
    for (let i = 0; i < before.length; i++) {
      await p.locator(".cardButtons button:first-child").nth(i).click();
      await p.waitForFunction(() => draft?.photo && !$("saveAvatar").disabled);
      assert.equal(await p.inputValue("#voice"), before[i].voice);
      if (!i) {
        const keys = await p.evaluate(() =>
          voiceList.filter((v) => v.available).map((v) => v.key),
        );
        for (const key of keys) {
          await p.selectOption("#voice", key);
          await p.click("#previewVoice");
          await p.waitForFunction(
            () => playingVoice?.audio?.currentTime > 0.05,
            null,
            { timeout: 15000 },
          );
          console.log(key, await p.evaluate(() => playingVoice.audio.duration));
          await p.click("#previewVoice");
          assert(await p.evaluate(() => playingVoice === null));
        }
      } else {
        await p.click("#previewVoice");
        await p.waitForFunction(() => playingVoice?.audio?.currentTime > 0.05);
      }
      await p.click("#cancelAvatar");
      await p.waitForFunction(() => !draft && !playingVoice);
    }
    await p.reload();
    await p.waitForFunction(() => !loading && !!selectedAvatar);
    assert.deepEqual(await p.evaluate(() => libraryItems), before);
    await p.click("#createAvatar");
    await p.locator("#editor").screenshot({ path: "outputs/voice-editor.png" });
    await p.setViewportSize({ width: 390, height: 740 });
    assert(
      await p.evaluate(() => editor.scrollWidth <= editor.clientWidth + 1),
    );
    console.log("preview/play/stop/cancel/reload passed");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e.message.slice(0, 300));
  process.exitCode = 1;
});
