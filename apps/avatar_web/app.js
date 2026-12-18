"use strict";
const $ = (id) => document.getElementById(id);
const screenCanvas = $("screen"),
  display = screenCanvas.getContext("2d", {
    alpha: false,
    willReadFrequently: true,
  });
const portrait = document.createElement("canvas");
portrait.width = 480;
portrait.height = 640;
const rate = 32000,
  fps = 24;
let portraitBytes;
let ctx,
  playbackBus,
  clip,
  preview,
  center = [273, 252],
  isReady = false,
  libraryOnly = false,
  scrubbing = false,
  loading = true;
let current = null,
  recording = null,
  hasPhoto = false;
const time = (t) =>
  [Math.floor(t / 60), Math.floor(t % 60)]
    .map((v) => String(v).padStart(2, "0"))
    .join(":");
function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}
function button(id, icon, label) {
  $(id)
    .querySelector("use")
    .setAttribute("href", "#" + icon);
  if (label) $(id).querySelector("span").textContent = label;
}
let activeEngine = "",
  switching = false;
const videoEnginePicker = $("videoEngine");
const sizePicker = $("videoSize");
sizePicker.onchange = videoEnginePicker.onchange = () => {
  window.dispatchEvent(new Event("video-switching"));
  window.director?.leave();
  const backend = videoEnginePicker.value;
  const width = backend === "vidu-s3-nvfp4" ? Number(sizePicker.value) : 480;
  switching = videoEnginePicker.disabled = sizePicker.disabled = true;
  const socket = new WebSocket("ws://" + location.host + "/switch-video");
  socket.onopen = () =>
    socket.send(
      JSON.stringify({ backend, width, profileId: selectedAvatar?.id }),
    );
  socket.onmessage = (e) => {
    if (!JSON.parse(e.data).accepted)
      message(tr("Engine busy. Try again shortly."), true);
    else {
      isReady = false;
      window.invalidateIdle?.();
      refresh();
    }
  };
  socket.onclose = () => {
    switching = false;
  };
};
function refresh() {
  const busy = !!current;
  $("performanceMode").disabled = busy || switching || loading;
  sizePicker.disabled = videoEnginePicker.disabled =
    busy || switching || (!isReady && !libraryOnly);
  for (const id of [
    "listen",
    "resetAll",
    "chooseAvatar",
    "chooseSound",
    "createAvatar",
  ])
    $(id).disabled = busy || loading;
  $("listen").disabled ||= !clip;
  $("seek").disabled = !recording || loading || !!current?.chat;
  $("again").disabled = busy || loading || !recording;
  $("go").disabled = !busy && (!isReady || loading || !clip || !hasPhoto);
  $("go").classList.toggle("active", busy);
  button(
    "go",
    busy ? "stop" : "play",
    busy ? tr("Stop") : tr("Generate & play"),
  );
  window.director?.update();
  window.refreshChat?.();
}
$("loadModels").onclick = () => {
  const ws = new WebSocket("ws://" + location.host + "/load-models");
  $("loadModels").disabled = true;
  ws.onopen = () => ws.send("load:" + (selectedAvatar?.id || ""));
  ws.onclose = () => {
    $("loadModels").disabled = false;
  };
};
let idleRevision;
async function poll() {
  try {
    const s = await (
      await fetch("/status", { signal: AbortSignal.timeout(4000) })
    ).json();
    libraryOnly = !!s.standby;
    if (idleRevision !== s.idleRevision) {
      idleRevision = s.idleRevision;
      window.invalidateIdle?.();
    }
    $("engineControls").hidden = videoEnginePicker.hidden =
      !s.videoChoices?.includes(s.videoBackend);
    if (!videoEnginePicker.hidden && !switching && !current) {
      if (activeEngine && activeEngine !== s.videoBackend)
        window.invalidateIdle?.();
      activeEngine = videoEnginePicker.value = s.videoBackend;
      const vidu = activeEngine === "vidu-s3-nvfp4";
      sizePicker.hidden = !vidu;
      $("performanceRow").hidden = !vidu;
      sizePicker.value = String(s.viduWidth ?? 480);
      const [w, h] = s.videoSize ?? [480, 640];
      if (screenCanvas.width !== w || screenCanvas.height !== h) {
        window.invalidateIdle?.();
        screenCanvas.width = w;
        screenCanvas.height = h;
        screenCanvas.parentElement.style.aspectRatio = w + "/" + h;
        document.querySelector(".resolution").textContent = w + " × " + h;
        resetStats();
        pose();
      }
      const footer = $("videoInfo");
      footer.firstElementChild.textContent = tr(
        vidu
          ? "Local inference · 24 FPS · Vidu S3"
          : "Local inference · 24 FPS · FAST8 + 256 px mouth detail",
      );
      footer.lastElementChild.textContent = vidu
        ? "NVFP4 / LightVAE"
        : tr("NVFP4 / INT8 / 32 px overlap");
    }
    $("loadModels").hidden = !s.standby;
    $("model").textContent = serviceText(s.status);
    $("model").title = s.videoBackend || "";
    $("dot").className = s.ready ? "on" : "";
    isReady = s.ready;
    window.settingsEngineStatus?.(s);
  } catch {
    $("model").textContent = tr("Offline");
    $("dot").className = "off";
    isReady = false;
  }
  refresh();
  setTimeout(poll, 1500);
}
function pose() {
  const { width, height } = screenCanvas;
  display.clearRect(0, 0, width, height);
  if (hasPhoto) {
    const h = (width * portrait.height) / portrait.width;
    display.drawImage(portrait, 0, (height - h) / 2, width, h);
  }
  $("flag").textContent = hasPhoto ? tr("Preview") : tr("Choose an avatar");
}
function resetStats() {
  scrubbing = false;
  $("seek").value = 0;
  recording = null;
  $("fps").textContent = $("ttff").textContent = "—";
  $("position").textContent = "00:00";
  $("count").textContent =
    "0 / " + (clip ? Math.ceil((clip.length * fps) / rate) : 0);
  $("loaded").style.width = $("played").style.width = "0%";
}
const cropBox = $("cropDialog"),
  cropCanvas = $("cropCanvas");
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function drawPhoto(canvas, img, { x, y, scale }) {
  const g = canvas.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#171e22";
  g.fillRect(0, 0, 480, 640);
  g.imageSmoothingQuality = "high";
  g.drawImage(img, x, y, img.width * scale, img.height * scale);
}
function framePhoto(img, initial, cover) {
  const fit = Math.min(480 / img.width, 640 / img.height);
  const limit = cover * 5;
  const zoom = $("cropZoom");
  const pointers = new Map();
  let view = { ...initial };
  function paint() {
    const w = img.width * view.scale,
      h = img.height * view.scale;
    // Keep the short dimension centered when the full photo is visible.
    view.x = w < 480 ? (480 - w) / 2 : clamp(view.x, 480 - w, 0);
    view.y = h < 640 ? (640 - h) / 2 : clamp(view.y, 640 - h, 0);
    drawPhoto(cropCanvas, img, view);
    zoom.value = (1000 * Math.log(view.scale / fit)) / Math.log(limit / fit);
    $("zoomValue").value = Math.round((100 * view.scale) / cover) + "%";
    $("zoomIn").disabled = view.scale >= limit;
    $("zoomOut").disabled = view.scale <= fit;
    $("cropTip").textContent =
      view.scale < cover - 1e-8
        ? tr(
            "Dark borders will appear in the video. Use Fill frame to remove them.",
          )
        : tr("Drag to reposition. Scroll or pinch to zoom.");
  }
  function transform(scale, from = [240, 320], to = from) {
    scale = clamp(scale, fit, limit);
    const ratio = scale / view.scale;
    view = {
      x: to[0] + (view.x - from[0]) * ratio,
      y: to[1] + (view.y - from[1]) * ratio,
      scale,
    };
    paint();
  }
  function point(e) {
    const r = cropCanvas.getBoundingClientRect();
    return [
      ((e.clientX - r.left) * 480) / r.width,
      ((e.clientY - r.top) * 640) / r.height,
    ];
  }
  function gesture() {
    const [a, b = a] = pointers.values();
    return {
      center: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
      span: Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])),
    };
  }
  cropCanvas.onpointerdown = (e) => {
    if (e.button !== 0 || pointers.size >= 2) return;
    cropCanvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, point(e));
  };
  cropCanvas.onpointermove = (e) => {
    if (!pointers.has(e.pointerId)) return;
    const prev = gesture();
    pointers.set(e.pointerId, point(e));
    const next = gesture();
    transform((view.scale * next.span) / prev.span, prev.center, next.center);
  };
  cropCanvas.onlostpointercapture =
    cropCanvas.onpointerup =
    cropCanvas.onpointercancel =
      (e) => pointers.delete(e.pointerId);
  cropCanvas.onwheel = (e) => {
    e.preventDefault();
    transform(
      view.scale *
        Math.exp(-clamp(e.deltaY * (e.deltaMode ? 16 : 1), -160, 160) * 0.0015),
      point(e),
    );
  };
  cropCanvas.onkeydown = (e) => {
    const dir = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    }[e.key];
    if (!dir) return;
    e.preventDefault();
    const step = e.shiftKey ? 20 : 2;
    view.x += step * dir[0];
    view.y += step * dir[1];
    paint();
  };
  zoom.oninput = () =>
    transform(fit * Math.pow(limit / fit, zoom.value / 1000));
  $("zoomIn").onclick = () => transform(view.scale * 1.1);
  $("zoomOut").onclick = () => transform(view.scale / 1.1);
  $("cropReset").onclick = () => {
    view = {
      scale: cover,
      x: (480 - img.width * cover) / 2,
      y: (640 - img.height * cover) / 2,
    };
    paint();
  };
  $("cropCancel").onclick = () => cropBox.close("cancel");
  $("cropApply").onclick = () => cropBox.close("apply");
  cropBox.returnValue = "";
  paint();
  cropBox.showModal();
  return new Promise((resolve) => {
    cropBox.onclose = () => {
      cropBox.onclose = null;
      cropCanvas.onpointerdown =
        cropCanvas.onpointermove =
        cropCanvas.onpointerup =
          null;
      cropCanvas.onpointercancel = cropCanvas.onlostpointercapture = null;
      cropCanvas.onwheel = cropCanvas.onkeydown = zoom.oninput = null;
      for (const id of [
        "zoomIn",
        "zoomOut",
        "cropReset",
        "cropCancel",
        "cropApply",
      ])
        $(id).onclick = null;
      resolve(cropBox.returnValue === "apply" ? view : null);
    };
  });
}
function drawWave() {
  const c = $("wave"),
    p = c.getContext("2d"),
    d = clip.getChannelData(0);
  p.clearRect(0, 0, c.width, c.height);
  const peaks = [];
  for (let i = 0; i < 107; i++) {
    let peak = 0;
    for (
      let j = Math.floor((i * d.length) / 107);
      j < Math.floor(((i + 1) * d.length) / 107);
      j++
    )
      peak = Math.max(peak, Math.abs(d[j]));
    peaks.push(peak);
  }
  p.fillStyle = "#78e5ca";
  const scale = Math.max(0.01, ...peaks);
  peaks.forEach((peak, i) => {
    const h = 5 + 96 * Math.pow(peak / scale, 0.7);
    p.beginPath();
    p.roundRect(8 * i, (110 - h) / 2, 4, h, 2);
    p.fill();
  });
}
async function sound(blob, name) {
  const decoded = await new OfflineAudioContext(2, 1, rate).decodeAudioData(
    await blob.arrayBuffer(),
  );
  if (decoded.duration < 0.1)
    throw Error(tr("Choose audio at least 0.1 seconds long."));
  clip = decoded;
  window.director?.clear();
  $("wavName").textContent = name || "audio.wav";
  $("duration").textContent = clip.duration.toFixed(2) + " s";
  $("length").textContent = time(clip.duration);
  drawWave();
}
function silence() {
  if (preview) {
    preview.onended = null;
    preview.stop();
    preview = null;
  }
  button("listen", "play");
}
async function openAudio() {
  if (!ctx) ctx = new AudioContext({ latencyHint: "interactive" });
  playbackBus ??= ctx.createGain();
  await ctx.resume();
}
$("listen").onclick = async () => {
  if (preview) {
    silence();
    return;
  }
  await openAudio();
  preview = ctx.createBufferSource();
  preview.buffer = clip;
  preview.connect(ctx.destination);
  preview.onended = () => {
    preview = null;
    button("listen", "play");
  };
  preview.start();
  button("listen", "stop");
};
async function load(which, file) {
  if (current || (loading && which) || (!file && which)) return;
  silence();
  loading = true;
  refresh();
  try {
    if (which === "audio") await sound(file, file.name);
    else {
      const sample = await fetch("/sample.wav");
      if (sample.status === 204) return;
      await sound(await sample.blob());
    }
    message(tr("Audio and photos are processed locally."));
  } catch (e) {
    message(
      e.name === "Error"
        ? e.message
        : tr("Unable to read this file. Choose another or restore the sample."),
      true,
    );
  } finally {
    resetStats();
    loading = false;
    pose();
    refresh();
  }
}
for (const [kind, id, trigger] of [["audio", "sound", "chooseSound"]]) {
  $(trigger).onclick = () => $(id).click();
  $(id).onchange = () => {
    load(kind, $(id).files[0]);
    $(id).value = "";
  };
  const zone = $(kind + "Zone");
  zone.ondragover = (e) => {
    e.preventDefault();
    zone.classList.add("drag");
  };
  zone.ondragleave = () => zone.classList.remove("drag");
  zone.ondrop = (e) => {
    e.preventDefault();
    zone.classList.remove("drag");
    if (!loading && !current) load(kind, e.dataTransfer.files[0]);
  };
}
$("resetAll").onclick = () => load();
function finish(run, note, failed = false) {
  if (run !== current) return;
  current = null;
  run.socket?.close();
  cancelAnimationFrame(run.raf);
  clearTimeout(run.watchdog);
  for (const node of run.nodes) node.stop();
  for (const bitmap of run.images.values()) bitmap.close();
  if (run.chat) {
    run.complete(note, failed);
    refresh();
    return;
  }
  standby.resume();
  if (note) {
    if (!standby.count) pose();
    message(note, failed);
  } else {
    $("flag").textContent = tr("Playback ended");
    $("played").style.width = "100%";
    $("position").textContent = time(clip.duration);
    $("seek").value = clip.duration;
    if (run.saveFailed)
      message(
        tr("Playback ended. Save failed. Check disk space and PyAV."),
        true,
      );
    else
      message(
        run.work
          ? tr("Saved to Videos. Drag the timeline to replay.")
          : tr("Playback ended. Drag the timeline to replay."),
      );
  }
  isReady = isReady || run.done;
  refresh();
}
// JPEGs stay compressed for replay. Decode a bounded lookahead and only
// release PCM covering a contiguous sequence of already decoded frames.
function pump(run) {
  if (run !== current || run.decoding) return;
  run.decoding = true;
  (async () => {
    try {
      while (
        run === current &&
        run.next < run.frames.length &&
        run.next - run.shown < Math.max(55, (run.batchFrames ?? 17) + 1)
      ) {
        const frame = await createImageBitmap(run.frames[run.next]);
        if (run !== current) {
          frame.close();
          break;
        }
        run.images.set(run.next++, frame);
      }
    } catch {
      finish(run, tr("Could not decode a video frame."), true);
    } finally {
      run.decoding = false;
    }
  })();
}
// The active video service reports its batch size. Compare arrival times at the same
// position in each batch, excluding model startup and JPEG burst speed.
function enoughLead(run) {
  const received = run.frames.length;
  if (run.done || (received === run.total && !run.qwen)) return true;
  const batch = run.batchFrames ?? 17;
  const queued = received - run.scheduled;
  const batches = Math.floor(received / batch);
  if (queued < batch) return false;
  // A new text layout captures its graph when the rolling window fills.
  // Reserve two extra windows only for directed studio renders.
  if (run.directed && !run.scheduled) return batches >= 3;
  if (batch === 12 && screenCanvas.width >= 512) {
    // During KV fill HD batches can briefly take more than 500 ms.
    // Reserve a little lead once, never a whole extra batch after a late frame.
    if (run.scheduled) return true;
    // Fast chat starts with one complete window. Keep extra lead for
    // longer answers, cold starts and studio playback.
    // A second sentence may compete with early video windows. Give
    // long Qwen replies enough lead to cover the measured fill deficit.
    const longQwen =
      run.qwen && (run.spokenText?.length >= 22 || run.total > 108);
    if (longQwen && screenCanvas.width === 512 && !run.scheduled)
      return (
        batches >= 3 ||
        (batches >= 2 && performance.now() - run.firstBatch >= 680)
      );
    const shortReply = run.chat && run.total <= 96 && run.firstSeconds < 1.05;
    const cushion = {
      512: run.qwen ? (run.continuing ? 100 : 60) : shortReply ? 25 : 70,
      544: 155,
      576: 315,
    }[screenCanvas.width];
    if (batches === 1)
      return (
        performance.now() - run.lastBatch >= cushion + (run.chat ? 0 : 100)
      );
  }
  if (batches === 1) {
    // Warm Vidu delivers a half-second window every ~430 ms in the fill stage.
    // Keep the conservative path for slower starts and workbench recordings.
    if (run.chat && batch === 12 && run.firstSeconds < 1.05)
      return performance.now() - run.lastBatch >= 20;
    // Speech generation may be waiting on TTS while rendering the first
    // batch. Once both phrases have arrived only video pacing matters.
    if (
      run.chat &&
      run.total > 2 * batch &&
      run.firstSeconds >= 1.3 &&
      run.firstSeconds < 1.55
    )
      return performance.now() - run.lastBatch >= 155;
    if (run.chat && run.parts.length > 1 && run.firstSeconds < 3.5)
      return (
        performance.now() - run.lastBatch >= (run.firstSeconds < 1.4 ? 65 : 120)
      );
    // A warm model can start with one window. Keep a small jitter margin
    // for long clips. On a cold capture measure a real gap before starting.
    return (
      run.firstSeconds < 1.55 &&
      performance.now() - run.lastBatch >= (run.total > 120 ? 140 : 35)
    );
  }
  if (run.scheduled && queued < 2 * batch) return false;
  const gap = (run.lastBatch - run.firstBatch) / (batches - 1) / 1000;
  const remaining = Math.ceil((run.total - received) / batch);
  const deficit = Math.max(0, gap - batch / fps) * remaining;
  return queued / fps >= gap + 0.12 + deficit;
}
function clock(run) {
  if (run !== current) return;
  const now = ctx.currentTime;
  const stamp = ctx.getOutputTimestamp?.();
  const t = stamp?.contextTime > 0 ? Math.min(now, stamp.contextTime) : now;
  // Each span carries an absolute media offset. A stall inserts silence
  // between spans, never a discontinuity in the source timeline.
  // When appending to an existing timeline, keep its exact endpoint
  // as long as there is still time for two render quanta.
  const lead = run.chat && run.scheduled ? 256 / ctx.sampleRate : 0.025;
  const waiting = run.until < now + lead;
  const part = run.chat && run.parts.find((p) => p.end > run.scheduled);
  const next = part ? Math.min(run.next, part.end) : run.next;
  const avail = next - run.scheduled;
  const length = run.chat ? Math.round((run.total * rate) / fps) : clip.length;
  const duration = length / rate;
  if (
    avail > 0 &&
    (!waiting || enoughLead(run)) &&
    (next === run.total ||
      next === part?.end ||
      avail >= (run.batchFrames ?? 17) ||
      (!waiting && run.until - now < 0.15))
  ) {
    const start = Math.max(now + lead, run.until);
    const first = run.samples;
    const last = next === run.total ? length : Math.round((next * rate) / fps);
    if (last > first) {
      const node = ctx.createBufferSource();
      node.buffer = part ? part.audio : clip;
      node.connect(ctx.destination);
      if (run.chat) node.connect(playbackBus);
      run.nodes.add(node);
      node.onended = () => run.nodes.delete(node);
      node.start(
        start,
        (first - (part ? part.offset : 0)) / rate,
        (last - first) / rate,
      );
      run.until = start + (last - first) / rate;
      run.spans.push({
        start,
        end: run.until,
        offset: first / rate,
        last: last / rate,
      });
      run.samples = last;
      run.scheduled = next;
    }
  }
  let pos = run.spans[0]?.offset ?? 0,
    playing = false;
  for (const span of run.spans) {
    if (t < span.start) break;
    pos = Math.min(span.last, span.offset + t - span.start);
    playing = t < span.end;
  }
  if (run.spans.length) {
    const frame = Math.min(
      run.scheduled - 1,
      Math.max(0, Math.floor(pos * fps + 1e-6)),
    );
    if (frame > run.shown && run.images.has(frame)) {
      if (run.draw) run.draw(run.images.get(frame), frame);
      else
        display.drawImage(
          run.images.get(frame),
          0,
          0,
          screenCanvas.width,
          screenCanvas.height,
        );
      for (let j = run.shown + 1; j <= frame; j++) {
        run.images.get(j)?.close();
        run.images.delete(j);
      }
      run.shown = frame;
    }
    if (run.chat && playing && !run.playStarted) {
      run.playStarted = performance.now();
      message(
        tr(
          "Reply started in {0} s · Audio and video in sync",
          ((run.playStarted - run.started) / 1000).toFixed(2),
        ),
      );
    }
    if (!run.chat) $("seek").value = pos;
    $("position").textContent = time(pos);
    $("played").style.width = (100 * pos) / duration + "%";
    $("flag").textContent = playing ? tr("Playing") : tr("Buffering");
    if (run.done && run.samples === length && t >= run.until) {
      finish(run);
      return;
    }
  }
  pump(run);
  // A busy graphics queue can delay a compositor tick. Keep the PCM
  // scheduler and the canvas on the audio clock when that happens.
  const id = (run.raf = requestAnimationFrame(() => {
    if (id !== run.raf) return;
    clearTimeout(run.watchdog);
    clock(run);
  }));
  if (run.chat)
    run.watchdog = setTimeout(() => {
      if (id !== run.raf || current !== run) return;
      cancelAnimationFrame(id);
      clock(run);
    }, 38);
}
async function uploadPCM(socket, source, valid, progress = false) {
  const block = 262144; // 1 MiB of float32, planar stereo
  for (let c = 0; c < 2; c++) {
    const channel = source.getChannelData(
      Math.min(c, source.numberOfChannels - 1),
    );
    for (let i = 0; i < channel.length; i += block) {
      while (socket.bufferedAmount > 4 * 1024 ** 2) {
        if (!valid() || socket.readyState !== WebSocket.OPEN) return;
        if (progress)
          message(
            tr(
              "Uploading audio · {0}%",
              Math.floor(50 * (c + i / channel.length)),
            ),
          );
        await new Promise((resolve) => setTimeout(resolve, 10));
      }
      if (!valid() || socket.readyState !== WebSocket.OPEN) return;
      socket.send(channel.subarray(i, i + block));
    }
  }
}
let previousTimeline = false;
async function start(replay = false, offset = 0) {
  if (current) return;
  silence();
  scrubbing = false;
  const total = Math.ceil((clip.length * fps) / rate);
  const sample = Math.min(clip.length - 1, Math.round(offset * rate));
  const frame = Math.floor((sample * fps) / rate);
  const run = (current = {
    total,
    frames: replay ? recording : [],
    draw: replay ? null : standby.draw,
    done: replay,
    images: new Map(),
    nodes: new Set(),
    shown: frame - 1,
    next: frame,
    spans: [],
    until: 0,
    samples: sample,
    scheduled: frame,
  });
  if (!replay) resetStats();
  refresh();
  $("flag").textContent = tr("Buffering");
  $("seek").value = offset;
  $("position").textContent = time(offset);
  $("played").style.width = (100 * offset) / clip.duration + "%";
  message(
    replay ? tr("Replaying") : tr("Connecting to the local inference service…"),
  );
  try {
    await openAudio();
    if (run !== current) return;
    clock(run);
    if (replay) return;
    const data = portraitBytes;
    if (run !== current) return;
    const source = clip;
    const socket = (run.socket = new WebSocket(
      "ws://" + location.host + "/stream",
    ));
    socket.binaryType = "arraybuffer";
    socket.onopen = async () => {
      if (current !== run) return;
      try {
        socket.send(
          JSON.stringify({
            x: center[0],
            y: center[1],
            samples: source.length,
            timeline: window.director?.rows(),
            performance:
              activeEngine === "vidu-s3-nvfp4"
                ? $("performanceMode").value
                : "speech",
            profileId: selectedAvatar?.id,
            revision: selectedAvatar?.rev,
            width: screenCanvas.width,
            save: {
              avatar: selectedAvatar?.name || tr("Avatar"),
              title: $("wavName").textContent,
            },
          }),
        );
        socket.send(data);
        await uploadPCM(socket, source, () => current === run, true);
        if (current !== run) return;
        message(tr("Upload complete. Waiting for inference…"));
      } catch {
        if (current === run)
          finish(run, tr("Audio upload failed. Please try again."), true);
      }
    };
    socket.onmessage = ({ data }) => {
      if (current !== run) return;
      if (typeof data === "string") {
        const msg = JSON.parse(data);
        if (msg.error) {
          finish(run, serviceText(msg.error), true);
          return;
        }
        if (msg.started) {
          run.batchFrames = msg.batchFrames;
          run.directed =
            !!msg.segments ||
            (previousTimeline && activeEngine === "vidu-s3-nvfp4");
          previousTimeline = !!msg.segments;
        }
        if (msg.started && msg.segments)
          message(
            tr(
              "Preparing {0} segments. New prompts need encoding…",
              msg.segments,
            ),
          );
        else if (msg.started)
          message(
            msg.cached
              ? tr("Model ready. Generating…")
              : tr("Preparing avatar. First use may take a moment…"),
          );
        if (msg.first !== undefined) {
          run.firstSeconds = msg.first;
          $("ttff").textContent = msg.first.toFixed(2) + " s";
        }
        if (msg.done) {
          if (run.frames.length !== total) {
            finish(run, tr("Incomplete video. Please try again."), true);
            return;
          }
          run.done = true;
          recording = run.frames;
          run.work = msg.work;
          run.saveFailed = !msg.work;
          $("seek").max = clip.duration;
          refresh();
          $("fps").textContent = msg.fps.toFixed(1) + " fps";
          message(
            msg.work
              ? tr("Saved to Videos · {0} GB VRAM", msg.vram.toFixed(1))
              : tr("Video complete. Save failed. Check disk space and PyAV."),
            !msg.work,
          );
        }
        return;
      }
      if (new DataView(data).getUint32(0, true) !== run.frames.length) {
        finish(run, tr("Video frames arrived out of order."), true);
        return;
      }
      run.frames.push(new Blob([data.slice(4)], { type: "image/jpeg" }));
      if (run.frames.length % (run.batchFrames ?? 17) === 0) {
        run.lastBatch = performance.now();
        run.firstBatch ??= run.lastBatch;
      }
      $("count").textContent = run.frames.length + " / " + total;
      $("loaded").style.width = (100 * run.frames.length) / total + "%";
      if (run.frames.length === 1)
        message(tr("Receiving frames. Audio and video will start together."));
      pump(run);
    };
    socket.onclose = ({ code }) => {
      if (run.done) return;
      const reason =
        code === 1009
          ? tr("Upload chunk too large. Hard refresh and try again.")
          : tr("Disconnected ({0}). Check the local service.", code);
      finish(run, reason, true);
    };
  } catch (e) {
    finish(run, tr("Playback failed. Restart playback."), true);
  }
}
$("go").onclick = () =>
  current ? finish(current, tr("Stopped")) : window.director.generate();
$("again").onclick = () => start(true);
const seek = $("seek");
seek.oninput = async () => {
  if (!recording || seek.disabled) return;
  scrubbing = true;
  if (current) finish(current, tr("Release to play from here"));
  silence();
  const seconds = seek.valueAsNumber;
  const frames = recording;
  $("played").style.width = (100 * seconds) / clip.duration + "%";
  $("position").textContent = time(seconds);
  $("flag").textContent = tr("Seeking");
  const target = Math.min(frames.length - 1, Math.floor(seconds * fps));
  try {
    const image = await createImageBitmap(frames[target]);
    if (
      !current &&
      recording === frames &&
      seconds === seek.valueAsNumber &&
      location.pathname === "/"
    )
      display.drawImage(image, 0, 0, screenCanvas.width, screenCanvas.height);
    image.close();
  } catch {
    // Playback will retry the frame after the pointer is released.
  }
};
seek.onchange = () => {
  if (!recording || seek.disabled) return;
  if (current) finish(current, tr("Seeking…"));
  start(true, Math.min(seek.valueAsNumber, (recording.length - 1) / fps));
};
poll();
