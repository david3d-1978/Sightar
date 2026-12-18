// Run with playwright-core and a local avatar server.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const p = await browser.newPage({
      viewport: { width: 1280, height: 800 },
      hasTouch: true,
    });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.setDefaultTimeout(7000);
    await p.addInitScript(() => localStorage.setItem("sightar.language", "zh-CN"));
    await p.goto("http://127.0.0.1:8765/");
    await p.waitForFunction(() => !loading && hasPhoto);
    const preview = () => p.evaluate(() => cropCanvas.toDataURL());
    await p.click("#avatarsTab");
    await p.click("#createAvatar");
    const saved = () => p.evaluate(() => mouth.toDataURL());
    const original = await saved();
    await p.setInputFiles(
      "#photo",
      "upstream/examples/01_refa2va/reference.jpg",
    );
    await p.waitForSelector("#cropDialog[open]");
    const initial = await preview();
    await p.click("#zoomIn");
    assert.notEqual(await preview(), initial);
    await p.click("#cropReset");
    assert.equal(await preview(), initial);
    await p.click("#cropCancel");
    await p.waitForFunction(() => !loading);
    assert.equal(await saved(), original);
    await p.waitForFunction(() => !$("choosePhoto").disabled);
    await p.setInputFiles(
      "#photo",
      "upstream/examples/01_refa2va/reference.jpg",
    );
    await p.waitForSelector("#cropDialog[open]");
    const r = await p.locator("#cropCanvas").boundingBox();
    await p.mouse.move(r.x + r.width / 2, r.y + r.height / 2);
    await p.mouse.wheel(0, -140);
    await p.waitForFunction(
      () => document.querySelector("#zoomValue").value !== "100%",
    );
    const before = await preview();
    await p.mouse.down();
    await p.mouse.move(r.x + r.width * 0.62, r.y + r.height * 0.56, {
      steps: 6,
    });
    await p.mouse.up();
    const after = await preview();
    assert.notEqual(after, before);
    await p
      .locator("#cropDialog")
      .screenshot({ path: "outputs/crop-desktop.png" });
    await p.click("#cropApply");
    await p.waitForFunction(() => !!draft?.photo);
    assert.equal(await saved(), after);
    await p.click("#mouthCanvas");
    await p.setViewportSize({ width: 390, height: 740 });
    await p.click("#reframe");
    await p.waitForSelector("#cropDialog[open]");
    assert.equal(await preview(), after);
    await p.locator("#cropZoom").press("End");
    assert.equal(await p.locator("#zoomValue").textContent(), "500%");
    await p.click("#cropReset");
    await p
      .locator("#cropDialog")
      .screenshot({ path: "outputs/crop-mobile.png" });
    const mobile = await p.locator("#cropCanvas").boundingBox();
    const driver = await p.context().newCDPSession(p);
    const pinch = (type, dist) =>
      driver.send("Input.dispatchTouchEvent", {
        type,
        touchPoints: dist
          ? [-1, 1].map((d, id) => ({
              id,
              x: mobile.x + mobile.width / 2 + d * dist,
              y: mobile.y + mobile.height / 2,
            }))
          : [],
      });
    await pinch("touchStart", 40);
    await pinch("touchMove", 68);
    await pinch("touchEnd", 0);
    await p.waitForFunction(
      () => parseInt(document.querySelector("#zoomValue").value) > 140,
    );
    await p.keyboard.press("Escape");
    await p.waitForFunction(() => !loading);
    assert.equal(await saved(), after);
    await p.waitForFunction(() => !$("choosePhoto").disabled);
    const wide = await p.evaluate(() => {
      const c = document.createElement("canvas");
      c.width = 960;
      c.height = 480;
      c.getContext("2d").fillRect(0, 0, 960, 480);
      return c.toDataURL().split(",")[1];
    });
    await p.setInputFiles("#photo", {
      name: "wide.png",
      mimeType: "image/png",
      buffer: Buffer.from(wide, "base64"),
    });
    await p.waitForSelector("#cropDialog[open]");
    await p.locator("#cropZoom").press("Home");
    assert.match(await p.textContent("#cropTip"), /留边/);
    await p.click("#cropReset");
    assert.equal(await p.textContent("#zoomValue"), "100%");
    await p.click("#cropCancel");
    await p.waitForFunction(() => !loading);
    assert.equal(await saved(), after);
    assert.deepEqual(errors, []);
    console.log(
      "crop controls, cancellation, touch, re-edit, 480x640 preview passed",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(
    e.stack.split("\n").filter((line) => line.includes("test_avatar_crop.cjs")),
    e.message.slice(0, 96),
  );
  process.exitCode = 1;
});
