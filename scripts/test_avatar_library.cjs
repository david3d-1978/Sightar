// Adds and removes only its own temporary avatar. Use with the local demo.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage({
    viewport: { width: 1320, height: 940 },
  });
  const name = "小雨" + Date.now().toString().slice(-6);
  const errors = [];
  page.on("pageerror", (e) => {
    console.log(e.message);
    errors.push(e.message);
  });
  page.setDefaultTimeout(12000);
  let key;
  try {
    await page.addInitScript(() => localStorage.setItem("sightar.language", "zh-CN"));
    await page.goto("http://127.0.0.1:8765/avatars");
    await page.waitForFunction(() => !loading && libraryItems.length > 0);
    const previous = await page.evaluate(() => selectedAvatar.id);
    await page.screenshot({ path: "outputs/avatar-library.png" });
    await page.click("#createAvatar");
    await page.fill("#avatarName", name);
    await page.fill("#avatarRole", "旅行向导");
    await page.selectOption("#voice", "xiao_ya");
    await page.fill("#personality", "活泼热情，喜欢分享当地故事。");
    await page.fill("#greeting", "你好，准备好一起出发了吗？");
    const bytes = await (
      await page.request.get("http://127.0.0.1:8765/portrait.png")
    ).body();
    await page.setInputFiles("#photo", {
      name: "portrait.png",
      mimeType: "image/png",
      buffer: bytes,
    });
    await page.click("#cropApply");
    await page.waitForFunction(() => !!draft?.photo);
    await page.click("#mouthCanvas", { position: { x: 162, y: 150 } });
    const xy = await page.evaluate(() => draft.center);
    await page
      .locator("#editor")
      .screenshot({ path: "outputs/avatar-editor.png" });
    await page.click("#saveAvatar");
    await page.waitForFunction(
      (n) => !loading && selectedAvatar?.name === n,
      name,
    );
    key = await page.evaluate(() => selectedAvatar.id);
    await page.reload();
    await page.waitForFunction(
      (id) => !loading && selectedAvatar?.id === id,
      key,
    );
    assert.deepEqual(await page.evaluate(() => center), xy);
    assert.equal(await page.evaluate(() => selectedAvatar.voice), "xiao_ya");

    await page.locator(".selected").getByText("编辑").click();
    await page.waitForFunction(() => !!draft?.photo);
    await page.fill("#avatarName", "小雨");
    await page.selectOption("#voice", "chaowen");
    await page.click("#saveAvatar");
    await page.waitForFunction(
      () => !loading && selectedAvatar?.name === "小雨",
    );
    assert.equal(await page.evaluate(() => selectedAvatar.voice), "chaowen");
    await page.click("#studioTab");
    assert.equal(await page.textContent("#imgName"), "小雨");
    await page.click("#chooseAvatar");
    await page.locator("#choices button").first().click();
    await page.waitForFunction(
      (id) => !loading && selectedAvatar.id === id,
      previous,
    );
    await page.click("#chatTab");
    await page.click("#chooseAvatar");
    await page.locator("#choices button").last().click();
    await page.waitForFunction(
      (id) => !loading && selectedAvatar.id === id,
      key,
    );
    assert.match(await page.textContent("#messages"), /准备好/);
    if (process.env.TALK) {
      await page.fill("#question", "请用一句话介绍你的名字和职业。");
      await page.click("#sendText", { timeout: 90000 });
      await page.waitForFunction(
        () => !current && document.querySelectorAll("#messages p").length >= 3,
        null,
        { timeout: 90000 },
      );
      console.log(await page.textContent("#messages"));
    }
    await page.click("#avatarsTab");
    await page.setViewportSize({ width: 390, height: 790 });
    await page.screenshot({ path: "outputs/avatar-library-mobile.png" });
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    assert.equal(await page.evaluate(() => selectedAvatar.id), key);
    await page.locator(".selected .remove").click();
    await page.click("#cancelDelete");
    await page.locator(".selected .remove").click();
    await page.click("#deleteAvatar");
    await page.waitForFunction(
      (id) => !loading && !libraryItems.some((i) => i.id === id),
      key,
    );
    assert.equal(await page.evaluate(() => selectedAvatar.id), previous);
    assert.deepEqual(errors, []);
    console.log(
      "Profile CRUD, selection, reload, mouth, opening, mobile, delete fallback passed",
    );
  } catch (e) {
    console.log(
      await page.evaluate(() => [
        $("editError")?.textContent,
        $("libraryStatus")?.textContent,
        $("message")?.textContent,
      ]),
    );
    throw e;
  } finally {
    if (key)
      await page.evaluate(async (id) => {
        const list = await (await fetch("/avatar-list")).json();
        const row = list.find((a) => a.id === id);
        if (row && row.greeting === "你好，准备好一起出发了吗？")
          await mutate({ id, action: "delete", rev: row.rev });
      }, key);
    await browser.close();
  }
})().catch((e) => {
  console.error(e.message.slice(0, 360));
  process.exitCode = 1;
});
