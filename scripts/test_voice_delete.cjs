// Only run with the temporary database created by test_voice_delete.py.
const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const p = await b.newPage({ viewport: { width: 390, height: 780 } });
    p.setDefaultTimeout(6500);
    p.on("pageerror", console.error);
    await p.goto("http://127.0.0.1:18794/avatars");
    const ready = () =>
      p.waitForFunction(() => !loading && libraryItems.length === 3);
    await ready();
    const remove = (name) =>
      p
        .locator(".customRow")
        .filter({ hasText: name })
        .locator(".removeVoiceButton")
        .click();
    await remove("Unused");
    await p.click("#cancelVoiceDelete");
    assert.equal(await p.locator(".customRow").count(), 2);
    await remove("Unused");
    assert(await p.isHidden("#replacementVoice"));
    await p.click("#confirmVoiceDelete");
    await p.waitForFunction(
      () => document.querySelectorAll(".customRow").length === 1,
    );
    await p.selectOption("#language", "zh-CN");
    await remove("Assigned");
    assert(await p.isDisabled("#confirmVoiceDelete"));
    assert.match(await p.innerText("#boundAvatars"), /小映.*馨宝/);
    await p.selectOption("#replacementVoice", "huayan");
    await p.click("#confirmVoiceDelete");
    await p.waitForFunction(
      () =>
        $("customBank").hidden &&
        !loading &&
        libraryItems[1].voice === "huayan",
    );
    await p.reload();
    await ready();
    assert(await p.isHidden("#customBank"));
  } finally {
    await b.close();
  }
})();
