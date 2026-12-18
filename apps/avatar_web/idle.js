"use strict";
// One silent clip per portrait. Playback stays on the browser; the GPU
// worker is free for dialogue during the entire forward/reverse loop.
const standby = (() => {
  let frames = [],
    key = "",
    socket = null,
    active = false,
    raf = 0,
    phase = 0,
    breathTurn = 0,
    tiltLimit = 36,
    breathsLeft = 0,
    last = 0,
    fade = 0;
  // Match pose and illumination at reply -> idle boundaries. Read only
  // a small grayscale thumbnail, once per clip frame and once per handoff.
  const tiny = document.createElement("canvas");
  tiny.width = 24;
  tiny.height = 32;
  const scratch = tiny.getContext("2d", { willReadFrequently: true });
  let poses = [];
  function poseKey(source) {
    scratch.drawImage(source, 0, 0, 24, 32);
    const pixels = scratch.getImageData(0, 0, 24, 32).data;
    const key = new Uint8Array(24 * 32);
    for (let i = 0; i < key.length; i++)
      key[i] = (pixels[4 * i] + 2 * pixels[4 * i + 1] + pixels[4 * i + 2]) >> 2;
    return key;
  }
  // The Vidu clip starts with three seconds of quiet breathing. Measure
  // the onset of the tilt against that pose, not against the background.
  function gentleLimit() {
    const base = poses[34];
    const distances = poses.slice(36,72).map(pose => {
      let change = 0;
      for (let y = 0; y < 18; y++)
        for (let x = 4; x < 20; x++) {
          const i = y * 24 + x;
          change += Math.abs(pose[i] - base[i]);
        }
      return change / (16 * 18);
    });
    const limit = Math.min(9, 0.34 * Math.max(...distances));
    let end = 35;
    while (end < 47 && distances[end - 35] <= limit) end++;
    return end;
  }
  function nextBreath() {
    if (breathsLeft <= 0) {
      breathsLeft = 5 + Math.floor(Math.random() * 4);
      return tiltLimit;
    }
    breathsLeft--;
    return 25 + Math.floor(Math.random() * 10);
  }
  function align() {
    if (!poses.length) return;
    const now = poseKey(previous);
    let best = Infinity;
    poses.forEach((key, j) => {
      if (frames.length === 108 && j > 35) return;
      let cost = 0;
      for (let i = 0; i < now.length; i++) cost += (now[i] - key[i]) ** 2;
      if (cost < best) {
        best = cost;
        phase = frames.length === 108 && j > 16 ? 2 * (frames.length - 1) - j : j;
      }
    });
  }
  const previous = document.createElement("canvas");
  const hold = () => {
    previous.width = screenCanvas.width;
    previous.height = screenCanvas.height;
    previous.getContext("2d").drawImage(screenCanvas, 0, 0);
  };
  function paint(bitmap, step) {
    display.drawImage(bitmap, 0, 0, screenCanvas.width, screenCanvas.height);
    // Vidu can move eyes and hair substantially between poses. Preserve
    // the closest-frame handoff without superimposing displaced features.
    if (activeEngine !== "vidu-s3-nvfp4" && step < 5) {
      display.globalAlpha = 0.5 + 0.5 * Math.cos((Math.PI * (step + 1)) / 6);
      display.drawImage(
        previous,
        0,
        0,
        screenCanvas.width,
        screenCanvas.height,
      );
      display.globalAlpha = 1;
    }
  }
  function reset() {
    key = "";
    socket?.close();
    socket = null;
    for (const f of frames) f.close();
    frames = [];
    poses = [];
    phase = 0;
    breathTurn = 0;
  }
  function clipKey() {
    return [
      activeEngine,
      screenCanvas.width,
      selectedAvatar?.id,
      selectedAvatar?.rev,
      ...center,
    ].join(",");
  }
  function loadIdle() {
    const id = clipKey();
    const cachedOnly = !isReady;
    if (key === id) return;
    reset();
    key = id;
    const png = portraitBytes;
    const { width, height } = screenCanvas;
    const request = {
      x: center[0],
      y: center[1],
      width,
      profileId: selectedAvatar?.id,
      revision: selectedAvatar?.rev,
      cachedOnly,
    };
    const ws = (socket = new WebSocket("ws://" + location.host + "/idle"));
    const pending = [];
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      if (socket !== ws || id !== clipKey()) return ws.close();
      ws.send(JSON.stringify(request));
      ws.send(png);
    };
    ws.onmessage = ({ data }) => {
      if (typeof data === "string" || socket !== ws) return;
      if (new DataView(data).getUint32(0, true) !== pending.length) {
        ws.close();
        return;
      }
      pending.push(
        createImageBitmap(
          new Blob([data.slice(4)], { type: "image/jpeg" }),
        ).catch(() => null),
      );
    };
    ws.onclose = async () => {
      const clip = await Promise.all(pending);
      if (
        ws !== socket ||
        id !== clipKey() ||
        clip.length !== (activeEngine === "vidu-s3-nvfp4" ? 108 : 72) ||
        clip.some((x) => !x || x.width !== width || x.height !== height)
      ) {
        clip.forEach((f) => f?.close());
        if (socket === ws) {
          socket = null;
          if (cachedOnly) {
            key = "standby";
            return;
          }
          setTimeout(() => {
            if (!socket && key === id) key = "";
          }, 4000);
        }
        return;
      }
      frames = clip;
      poses = frames.map(poseKey);
      if (frames.length === 108) {
        tiltLimit = gentleLimit();
        breathsLeft = 5 + Math.floor(Math.random() * 4);
      }
      socket = null;
      fade = 0;
      hold();
      if (!current) $("flag").textContent = tr("Idle");
    };
  }
  function tick(t) {
    if (!active) return;
    raf = requestAnimationFrame(tick);
    if (
      loading ||
      scrubbing ||
      !hasPhoto ||
      document.hidden ||
      current?.shown >= 0
    )
      return;
    if (
      !current &&
      !socket &&
      (isReady || key !== "standby") &&
      key !== clipKey()
    )
      loadIdle();
    const interval = 1000 / (frames.length === 108 ? 12 : fps);
    if (!frames.length || key !== clipKey() || t - last < interval) return;
    if (!current && $("flag").textContent !== tr("Idle"))
      $("flag").textContent = tr("Idle");
    last = t - ((t - last) % interval);
    const period = 2 * (frames.length - 1);
    paint(frames[Math.min(phase, period - phase)], fade++);
    // Reverse on adjacent frames, without ever showing the deep tilt.
    if (frames.length === 108) {
      if (phase === 0) breathTurn = nextBreath();
      if (phase === breathTurn) phase = period - phase;
    }
    phase = (phase + 1) % period;
  }
  window.invalidateIdle = reset;
  return {
    set(value) {
      if (active === value) return;
      active = value;
      if (!value) {
        cancelAnimationFrame(raf);
        reset();
        return;
      }
      raf = requestAnimationFrame(tick);
    },
    draw(bitmap, frame) {
      if (current.shown < 0) hold();
      paint(bitmap, frame);
    },
    resume() {
      hold();
      if (frames.length === 108) {
        breathsLeft = 5 + Math.floor(Math.random() * 4);
        breathTurn = nextBreath();
      }
      align();
      fade = 0;
    },
    get count() {
      return frames.length;
    },
  };
})();
