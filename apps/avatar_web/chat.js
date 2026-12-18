"use strict";
// Browser AEC runs first. Estimate the dominant residual playback path
// on 20 ms blocks, outside the audio thread. Never modify speaker output.
class PlaybackEcho {
  constructor(rate) {
    this.step = Math.max(1, Math.round(rate / 8000));
    this.block = Math.round(rate * 0.02);
    this.history = new Float32Array(16 * this.block);
    this.delay = -1;
  }
  clean(input, ref) {
    this.correlated = false;
    const h = this.history,
      n = this.block,
      end = h.length - n;
    h.copyWithin(0, n);
    h.set(ref, end);
    let power = 0;
    for (let i = 0; i < n; i += this.step) power += input[i] * input[i];
    if (power < 0.00001) return input;
    let best = 0,
      lag = -1,
      gain = 0;
    const match = (d) => {
      if (d < 0 || d > end) return;
      let dot = 0,
        energy = 0;
      for (let i = 0; i < n; i += this.step) {
        const x = h[end - d + i];
        dot += input[i] * x;
        energy += x * x;
      }
      if (energy < 0.001) return;
      const score = (dot * dot) / (power * energy);
      if (score > best) {
        best = score;
        lag = d;
        gain = dot / energy;
      }
    };
    for (let d = 0; d <= end; d += this.step) match(d);
    const center = lag;
    for (let k = 1 - this.step; k < this.step; k++) match(center + k);
    if (this.delay >= 0) match(this.delay);
    this.correlated = best > 0.4;
    // Learn delay/gain only from echo-dominant blocks. Searching over
    // thousands of offsets during double talk can fit a near-end vowel.
    const stable = Math.abs(lag - this.candidate) <= this.step;
    this.candidate = best > 0.8 ? lag : undefined;
    if ((best > 0.96 || (best > 0.82 && stable)) && Math.abs(gain) < 2) {
      this.delay = lag;
      this.gain = gain;
      this.age = 0;
    } else {
      if (this.delay < 0 || ++this.age > 14) return input;
      lag = this.delay;
      gain = this.gain;
      let dot = 0,
        energy = 0;
      for (let i = 0; i < n; i += this.step) {
        const x = gain * h[end - lag + i];
        dot += input[i] * x;
        energy += x * x;
      }
      if (dot <= 0.55 * energy) return input;
    }
    for (let i = 0; i < n; i++) input[i] -= gain * h[end - lag + i];
    return input;
  }
}

(() => {
  let inChat = false,
    ready = false,
    turns = [],
    mic = null,
    acquiring = false,
    epoch = 0,
    modulePromise;
  let pre = [],
    speech = [],
    quiet = 0,
    loud = 0,
    mutedUntil = 0,
    resampling = false;
  const bubble = (text, cls = "") => {
    const el = document.createElement("p");
    el.className = cls;
    el.textContent = text;
    $("messages").append(el);
    while ($("messages").childElementCount > 34)
      $("messages").firstChild.remove();
    scrollLog();
    return el;
  };
  function scrollLog() {
    $("messages").scrollTop = $("messages").scrollHeight;
  }
  function clear() {
    turns = [];
    $("messages").replaceChildren();
    const greeting = bubble(
      selectedAvatar?.greeting ||
        (selectedAvatar
          ? tr("Hi! I'm listening. What's on your mind?")
          : tr("Choose an avatar first.")),
    );
    if (!selectedAvatar?.greeting) greeting.dataset.fallback = "true";
  }
  function canTalk() {
    return (
      inChat &&
      ready &&
      (selectedAvatar?.ttsEngine !== "qwen3" ||
        preparedProfile === selectedAvatar) &&
      hasPhoto &&
      !loading &&
      !current &&
      isReady &&
      !resampling
    );
  }
  window.refreshChat = () => {
    if (!inChat) return;
    $("sendText").disabled = !canTalk() || !$("question").value.trim();
    $("clearChat").disabled = !!current;
    $("mic").disabled = acquiring || (!mic && !canTalk() && !current?.chat);
    $("interrupt").disabled = !current;
    $("mic").setAttribute("aria-pressed", String(!!mic));
    $("mic").querySelector("span").textContent = mic
      ? tr("Mute mic")
      : tr("Start voice chat");
    $("micStatus").textContent = mic
      ? current
        ? tr("Speak to interrupt. Stay near the mic when using speakers.")
        : speech.length
          ? tr("Listening · Pause to send")
          : tr("Mic on · Pause to send")
      : tr("Start voice chat or type a message.");
  };
  let localModel = false,
    preparedProfile = null;
  async function check() {
    if (inChat) {
      try {
        const checked = selectedAvatar;
        const s = await (
          await fetch("/chat-state", {
            signal: AbortSignal.timeout(4000),
            headers:
              selectedAvatar?.ttsEngine === "qwen3"
                ? {
                    "X-Sightar-Avatar": selectedAvatar.id,
                    "X-Sightar-Revision": String(selectedAvatar.rev),
                  }
                : {},
          })
        ).json();
        ready = s.state === "ready" && selectedAvatar === checked;
        preparedProfile = ready ? checked : null;
        localModel = ready && s.remote === false;
        $("brain").textContent = s.qwenError
          ? tr("Qwen3-TTS is unavailable. Check the worker configuration.")
          : ready
            ? s.remote
              ? tr("Remote model · Chat text is sent to the configured service")
              : tr("Local · {0}", s.model)
            : s.state === "standby"
              ? tr("Click Load models above to start chatting.")
              : s.state === "error"
                ? tr("Chat model failed to load. Check the server log.")
                : tr("Loading speech and chat models…");
      } catch {
        ready = false;
        $("brain").textContent = tr("Chat service offline");
      }
      refreshChat();
    }
    setTimeout(check, 2000);
  }
  function updateTitles() {
    const works = location.pathname === "/works";
    const settings = location.pathname === "/settings";
    const library = location.pathname === "/avatars";
    $("title").textContent = inChat ? tr("Live Chat") : tr("Avatar Studio");
    $("eyebrow").textContent = inChat
      ? tr("AVATAR   /   LIVE CHAT")
      : tr("AVATAR   /   LIVE STUDIO");
    document.title =
      tr("Sightar") +
      " · " +
      (settings
        ? tr("Settings")
        : works
          ? tr("Videos")
          : library
            ? tr("Avatars")
            : $("title").textContent);
  }
  window.addEventListener("sightar-language", () => {
    updateTitles();
    refresh();
    if (
      !selectedAvatar?.greeting &&
      $("messages").firstChild?.dataset.fallback
    ) {
      $("messages").firstChild.textContent = selectedAvatar
        ? tr("Hi! I'm listening. What's on your mind?")
        : tr("Choose an avatar first.");
    }
    if (!$("works").hidden) loadWorks();
  });
  function view() {
    stopVoice();
    const next = location.pathname === "/chat";
    if (location.pathname !== "/") window.director?.leave();
    const library = location.pathname === "/avatars";
    const works = location.pathname === "/works";
    const settings = location.pathname === "/settings";
    if (current && (settings || library || works || next !== inChat))
      finish(current, tr("Stopped"));
    stopMic();
    silence();
    inChat = next;
    scrubbing = false;
    standby.set(!settings && !library && !works);
    $("settings").hidden = !settings;
    if (settings) window.openSettings();
    $("library").hidden = !library;
    $("workspace").hidden = library || works || settings;
    $("works").hidden = !works;
    if (works) loadWorks();
    else $("workPlayer").close();
    if (library) renderCards();
    document.body.classList.toggle("chat", inChat);
    $("dialog").hidden = !inChat;
    updateTitles();
    for (const id of [
      "studioTab",
      "chatTab",
      "avatarsTab",
      "worksTab",
      "settingsTab",
    ]) {
      const a = $(id);
      if (a.pathname === location.pathname)
        a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    if (hasPhoto) pose();
    if (!inChat) {
      $("seek").value = 0;
      $("position").textContent = "00:00";
      $("played").style.width = "0%";
    }
    message(
      inChat
        ? tr("Chat history stays on this page.")
        : tr("Audio and photos are processed locally."),
    );
    refresh();
  }
  for (const id of [
    "studioTab",
    "chatTab",
    "avatarsTab",
    "worksTab",
    "settingsTab",
  ])
    $(id).onclick = (e) => {
      if (e.ctrlKey || e.metaKey || e.shiftKey) return;
      e.preventDefault();
      const path = $(id).pathname;
      if (path === location.pathname) return;
      history.pushState(null, "", path);
      view();
    };
  addEventListener("popstate", view);
  addEventListener("pagehide", stopMic);
  window.addEventListener("avatar-switch", () => {
    stopMic();
    $("question").value = "";
    clear();
  });
  window.addEventListener("avatar-selecting", stopMic);
  window.addEventListener("video-switching", stopMic);
  $("clearChat").onclick = () => {
    clear();
    pose();
    message(tr("Chat cleared"));
  };
  $("question").oninput = refreshChat;
  $("ask").onsubmit = (e) => {
    e.preventDefault();
    const text = $("question").value.trim();
    if (!text || !canTalk()) return;
    $("question").value = "";
    reply(text, new ArrayBuffer(0));
  };
  $("interrupt").onclick = () => {
    if (current?.chat) finish(current, tr("Interrupted"));
  };
  // Use the remaining endpoint wait for local inference. Keep all
  // speculative audio, text and video out of the player and history.
  let tentative = null;
  function discardTentative() {
    tentative?.ws.close();
    tentative = null;
  }
  function dialogueSocket(text, raw) {
    const ws = new WebSocket("ws://" + location.host + "/dialog");
    const bytes = portraitBytes;
    const header = JSON.stringify({
      text,
      history: turns,
      audioBytes: raw.byteLength,
      x: center[0],
      y: center[1],
      width: screenCanvas.width,
      profileId: selectedAvatar.id,
      revision: selectedAvatar.rev,
    });
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      ws.send(header);
      ws.send(bytes);
      if (raw.byteLength) ws.send(raw);
    };
    return ws;
  }
  function anticipate(candidate) {
    candidate
      .then((text) => {
        if (
          !text ||
          candidate !== pendingTranscript ||
          !mic ||
          current ||
          !inChat ||
          !localModel ||
          !hasPhoto ||
          loading ||
          voiced < 8 ||
          tentative ||
          !isReady ||
          (endingReply && !isSpeech(text, endingReply, true))
        )
          return;
        const ws = dialogueSocket(text, new ArrayBuffer(0));
        const messages = [];
        tentative = { ws, text, messages };
        ws.onmessage = (e) => {
          if (messages.length < 128) messages.push(e);
          else discardTentative();
        };
      })
      .catch(() => {});
  }
  async function reply(text, raw, takeover = false, early = null) {
    if (
      !canTalk() &&
      !(
        (takeover || early) &&
        inChat &&
        mic &&
        !current &&
        hasPhoto &&
        !loading
      )
    ) {
      early?.ws.close();
      return;
    }
    resetVoice();
    let user = text,
      answer = "",
      assistant,
      base = 0,
      cached = true;
    const started = performance.now();
    const run = (current = {
      chat: true,
      qwen: selectedAvatar?.ttsEngine === "qwen3",
      started,
      draw: standby.draw,
      frames: [],
      parts: [],
      images: new Map(),
      nodes: new Set(),
      spans: [],
      next: 0,
      shown: -1,
      scheduled: 0,
      samples: 0,
      total: 0,
      until: 0,
      done: false,
      complete(note, failed) {
        standby.resume();
        if (note) {
          bubble(note, "muted");
          if (!standby.count) pose();
          else $("flag").textContent = tr("Idle");
          message(note, failed);
          if (failed) stopMic();
        } else {
          turns = [...turns, [user, answer]].slice(-6);
          $("flag").textContent = tr("Reply finished");
          message(
            tr("Reply complete · Recent turns in context: {0}", turns.length),
          );
        }
        // Keep the beginning of a question that overlaps the last video frame.
        if (mic && run.playStarted) {
          recentReply = { chat: true, spokenText: run.spokenText };
          protectUntil = performance.now() + 1250;
        }
        if (!note && speech.length && voiced >= 8 && mic) {
          endingReply = run;
        } else {
          mutedUntil = performance.now() + 360;
          resetVoice();
        }
        if (!mic && inChat) $("question").focus({ preventScroll: true });
      },
    });
    if (text) bubble(text, "me");
    $("flag").textContent = text ? tr("Thinking") : tr("Transcribing");
    message(text ? tr("Thinking…") : tr("Transcribing…"));
    refresh();
    try {
      await openAudio();
      if (current !== run) {
        early?.ws.close();
        return;
      }
      const ws = (run.socket = early?.ws || dialogueSocket(text, raw));
      ws.onclose = () => {
        if (!run.done)
          finish(run, tr("Chat disconnected. Please try again."), true);
      };
      ws.onmessage = ({ data }) => {
        if (current !== run) return;
        try {
          if (typeof data === "string") {
            const m = JSON.parse(data);
            if (m.error) return finish(run, serviceText(m.error), true);
            if (m.started) {
              cached = m.cached;
              run.batchFrames = m.batchFrames;
            }
            if (m.transcript) {
              run.recognized = performance.now();
              user = m.transcript;
              if (!text) bubble(user, "me");
              $("flag").textContent = tr("Thinking");
              message(tr("Thinking…"));
            }
            if (m.delta) {
              run.firstToken ??= performance.now();
              if (m.continuing) run.continuing = true;
              if (!assistant) assistant = bubble("");
              answer += m.delta;
              run.spokenText = answer;
              assistant.textContent = answer;
              scrollLog();
            }
            if (m.first !== undefined && !run.frames.length)
              run.firstSeconds = m.first;
            if (m.done) {
              if (run.frames.length !== run.total)
                throw Error(tr("Missing video frames."));
              base = run.total;
            }
            if (m.turnDone) {
              if (m.silent && !run.total) {
                run.done = true;
                isReady = true;
                return finish(run);
              }
              if (!base || base !== run.total)
                throw Error(tr("Incomplete reply."));
              run.done = true;
              isReady = true;
            }
            return;
          }
          const index = new DataView(data).getUint32(0, true);
          if (index === 0xffffffff) {
            base = run.total;
            const pcm = new Float32Array(data, 4);
            const offset = Math.round((base * rate) / fps);
            const end = base + Math.ceil((pcm.length * fps) / rate);
            const audio = ctx.createBuffer(
              1,
              Math.round((end * rate) / fps) - offset,
              rate,
            );
            audio.copyToChannel(pcm, 0);
            run.parts.push({ audio, offset, end });
            run.firstPcm ??= performance.now();
            run.total = end;
            if (!base) {
              $("flag").textContent = tr("Preparing video");
              message(
                cached
                  ? tr("Speech ready. Generating video…")
                  : tr("Encoding new avatar. This may take a moment…"),
              );
              clock(run);
            }
            return;
          }
          if (index !== run.frames.length || run.frames.length >= run.total)
            throw Error(tr("Video frames arrived out of order."));
          run.frames.push(new Blob([data.slice(4)], { type: "image/jpeg" }));
          if (run.frames.length % (run.batchFrames ?? 17) === 0) {
            run.lastBatch = performance.now();
            run.firstBatch ??= run.lastBatch;
          }
          if (run.frames.length === 1) {
            run.firstArrival = performance.now();
            message(
              tr(
                "First frame in {0} s · Synchronized audio",
                ((performance.now() - started) / 1000).toFixed(2),
              ),
            );
          }
          pump(run);
        } catch (e) {
          finish(run, tr("Invalid reply. Please try again."), true);
        }
      };
      if (early) {
        for (const event of early.messages) ws.onmessage(event);
        if (ws.readyState === WebSocket.CLOSED) ws.onclose();
      }
    } catch {
      early?.ws.close();
      finish(
        run,
        tr("Could not start chat. Check your audio device and local service."),
        true,
      );
    }
  }

  let recentReply = null,
    protectUntil = 0,
    voiced = 0;
  let endingReply = null,
    pendingTranscript = null;
  function resetVoice() {
    discardTentative();
    endingReply = null;
    pendingTranscript = null;
    pre = [];
    speech = [];
    voiced = 0;
    quiet = loud = 0;
  }
  function stopMic() {
    interrupted = false;
    recentReply = null;
    protectUntil = mutedUntil = 0;
    epoch++;
    if (mic) {
      mic.capture.port.onmessage = null;
      playbackBus.disconnect(mic.capture);
      mic.capture.disconnect();
      mic.source.disconnect();
      mic.stream.getTracks().forEach((t) => t.stop());
      mic = null;
    }
    resetVoice();
    refreshChat();
  }
  $("mic").onclick = async () => {
    if (mic) return stopMic();
    if ((!canTalk() && !current?.chat) || acquiring) return;
    const ticket = ++epoch;
    acquiring = true;
    refreshChat();
    let stream;
    try {
      await openAudio();
      modulePromise ??= ctx.audioWorklet.addModule("/mic.js");
      await modulePromise;
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      if (ticket !== epoch || !inChat) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const source = ctx.createMediaStreamSource(stream);
      const capture = new AudioWorkletNode(ctx, "capture-speech", {
        numberOfInputs: 2,
      });
      const echo = new PlaybackEcho(ctx.sampleRate);
      playbackBus.connect(capture, 0, 1);
      mic = { stream, source, capture };
      capture.port.onmessage = (e) =>
        hear(echo.clean(...e.data), echo.correlated);
      source.connect(capture);
      capture.connect(ctx.destination);
      stream.getAudioTracks()[0].onended = stopMic;
      message(tr("Mic on · Up to 18 seconds per turn"));
    } catch {
      stream?.getTracks().forEach((t) => t.stop());
      stopMic();
      message(
        tr(
          "Microphone unavailable. Check browser permissions or type a message.",
        ),
        true,
      );
    } finally {
      acquiring = false;
      refreshChat();
    }
  };
  let probing = false,
    interrupted = false,
    nextProbe = 0;
  async function pcm16(frames) {
    const offline = new OfflineAudioContext(1, frames.length * 320, 16000);
    const size = frames[0].length;
    const input = offline.createBuffer(1, frames.length * size, ctx.sampleRate);
    frames.forEach((f, i) => input.copyToChannel(f, 0, i * size));
    const src = offline.createBufferSource();
    src.buffer = input;
    src.connect(offline.destination);
    src.start();
    const buffer = await offline.startRendering();
    return Int16Array.from(
      buffer.getChannelData(0),
      (x) => Math.max(-1, Math.min(1, x)) * 32767,
    ).buffer;
  }
  function partial(raw) {
    return new Promise((resolve) => {
      const ws = new WebSocket("ws://" + location.host + "/hear");
      const timer = setTimeout(() => ws.close(), 1200);
      ws.onopen = () => ws.send(raw);
      ws.onmessage = ({ data }) => resolve(JSON.parse(data).partial || "");
      ws.onclose = () => {
        clearTimeout(timer);
        resolve("");
      };
    });
  }
  function isSpeech(text, run, final) {
    const clean = (t) => t.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
    const heard = clean(text),
      reply = clean(run.spokenText || "");
    if (!heard) return false;
    if (reply.includes(heard)) return false;
    if (heard === "停") return true;
    if (heard.length < 2) return false;
    if (/^(停|停止|打住|暂停|等等|别说了|停一下)$/.test(heard)) return true;
    if (heard.length <= 3 && [...heard].every((c) => reply.includes(c)))
      return false;
    // Reject a partially misrecognized copy of the loudspeaker signal.
    let matches = 0;
    for (let i = 1; i < heard.length; i++)
      if (reply.includes(heard.slice(i - 1, i + 1))) matches++;
    return matches / (heard.length - 1) < (final ? 0.5 : 0.6);
  }
  function cut(run) {
    const count = voiced;
    const saved = speech,
      pause = quiet;
    finish(run, tr("Interrupted by voice"));
    endingReply = recentReply;
    voiced = count;
    speech = saved;
    quiet = pause;
    mutedUntil = 0;
    interrupted = true;
    $("flag").textContent = tr("Listening");
    refreshChat();
  }
  async function probe(run, frames) {
    probing = true;
    try {
      const text = await partial(await pcm16(frames.slice()));
      if (
        speech === frames &&
        current === run &&
        mic &&
        !resampling &&
        isSpeech(text, run, false)
      )
        cut(run);
    } catch {
    } finally {
      probing = false;
    }
  }
  async function hear(samples, correlated) {
    if (
      !mic ||
      !hasPhoto ||
      !inChat ||
      loading ||
      !ready ||
      resampling ||
      performance.now() < mutedUntil
    )
      return;
    if (!current && !isReady && !interrupted && !speech.length) return;
    const power = samples.reduce((v, x) => v + x * x, 0) / samples.length;
    const guarded =
      current?.shown >= 0 || performance.now() < protectUntil || !!endingReply;
    const active = !correlated && power > (guarded ? 0.00042 : 0.00019);
    if (correlated) samples.fill(0);
    if (!speech.length) {
      pre.push(samples);
      if (pre.length > 12) pre.shift();
      loud = active ? loud + 1 : 0;
      if (loud >= (guarded ? 5 : 3)) {
        voiced = loud;
        if (!current && guarded) endingReply ??= recentReply;
        speech = pre;
        pre = [];
        nextProbe = speech.length + 8;
        refreshChat();
      }
      return;
    }
    if (active) voiced++;
    speech.push(samples);
    quiet = active ? 0 : quiet + 1;
    // Start local recognition during the pause. Another voiced block
    // invalidates this candidate before it can start a conversation turn.
    if (active) {
      pendingTranscript = null;
      discardTentative();
    }
    const predict =
      selectedAvatar?.ttsEngine === "qwen3" && localModel && !current;
    if (quiet === (predict ? 5 : 10) && speech.length >= 15) {
      const snapshot = predict ? speech.slice() : speech.slice(0, -4);
      pendingTranscript = pcm16(snapshot)
        .then(partial)
        .catch(() => "");
      if (predict) anticipate(pendingTranscript);
    }
    // Allow a 320 ms mid-sentence pause without interrupting our own reply.
    // A short interruption ("stop, ...") often contains a second clause.
    // Cut playback on the partial result but allow that clause to continue.
    // Short commands may precede a longer question with a pause. During
    // double talk AEC can suppress both ends of that first word.
    const endpoint =
      interrupted || current?.chat || endingReply
        ? speech.length - quiet < 55
          ? 36
          : 25
        : speech.length - quiet < 125
          ? 19
          : 21;
    if (quiet < endpoint && speech.length < 900) {
      if (
        current?.chat &&
        voiced >= 8 &&
        !probing &&
        quiet < 10 &&
        speech.length >= nextProbe
      ) {
        nextProbe = speech.length + 6;
        probe(current, speech);
      }
      return;
    }
    const frames = speech.slice(0, speech.length - Math.max(0, quiet - 6));
    const run = current || endingReply,
      candidate = pendingTranscript,
      ticket = epoch,
      enoughVoice = voiced >= (run?.chat ? 8 : 5);
    const early = tentative;
    tentative = null;
    resetVoice();
    if (!enoughVoice || frames.length < 15) {
      early?.ws.close();
      return;
    }
    resampling = true;
    try {
      const text = (await candidate) || "";
      if (ticket !== epoch || !mic) return;
      const raw = text ? new ArrayBuffer(0) : await pcm16(frames);
      if (run?.chat) {
        const heard = text || (await partial(raw));
        if (
          ticket !== epoch ||
          !mic ||
          (current && current !== run) ||
          !isSpeech(heard, run, true)
        )
          return;
        if (current === run) cut(run);
      }
      resampling = false;
      if (ticket === epoch && mic) {
        if (early && early.text === text && early.ws.readyState < 2) {
          early.used = true;
          reply(text, raw, interrupted, early);
        } else reply(text, raw, interrupted);
      }
    } catch {
      stopMic();
      message(tr("Could not process the recording. Please try again."), true);
    } finally {
      if (early && !early.used) early.ws.close();
      resampling = false;
      interrupted = false;
      refreshChat();
    }
  }
  clear();
  view();
  check();
})();
