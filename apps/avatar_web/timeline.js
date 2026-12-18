"use strict";
window.director = (() => {
  const mode = $("directionMode"),
    dialog = $("timelineEditor"),
    style = $("performanceMode");
  let applied = null,
    draft = null,
    pos = 0,
    job = null,
    error = "",
    lastMode = mode.value,
    previewNode = null;
  const isVidu = () => activeEngine === "vidu-s3-nvfp4";
  const seconds = (t) => Number(t.toFixed(3));
  function validate(rows) {
    if (!Array.isArray(rows) || !rows.length || rows.length > 2048)
      throw Error("Use a JSON array of 1–2048 segments.");
    let end = 0;
    const plan = rows.map((row, i) => {
      if (
        !Array.isArray(row?.time_range) ||
        row.time_range.length !== 2 ||
        typeof row.prompt !== "string" ||
        !row.prompt.trim() ||
        row.prompt.length > 16384 ||
        row.prompt.includes("\0")
      )
        throw Error("Check time_range and prompt in segment {0}.");
      const [a, b] = row.time_range;
      if (
        ![a, b].every(Number.isFinite) ||
        a < 0 ||
        b <= a ||
        Math.abs(a - end) > 1e-6 ||
        Math.ceil(2 * a) >= Math.ceil(2 * b)
      )
        throw Error(
          "Use continuous ranges with at least one inference window per segment.",
        );
      end = b;
      return { time_range: [a, b], prompt: row.prompt };
    });
    if (Math.abs(end - clip.duration) > 0.001)
      throw Error("Timeline ends at {0} s. Audio lasts {1} s.");
    if (new Blob([JSON.stringify(plan)]).size > 4 * 1024 ** 2)
      throw Error("Timeline exceeds 4 MiB.");
    return plan;
  }
  function warn(e, rows) {
    const index = Array.isArray(rows)
      ? rows.findIndex(
          (x) =>
            !x?.prompt?.trim?.() ||
            !Array.isArray(x.time_range) ||
            x.time_range.length !== 2 ||
            x.prompt.includes("\0") ||
            x.prompt.length > 16384,
        )
      : -1;
    if (e.message.startsWith("Timeline ends"))
      return tr(
        e.message,
        seconds(rows.at(-1).time_range[1]),
        seconds(clip.duration),
      );
    return tr(e.message, index + 1);
  }
  function update() {
    const enabled = isVidu(),
      auto = mode.value === "auto",
      fixed = mode.value === "fixed";
    $("directionPanel").hidden = !enabled;
    $("performanceRow").hidden = !enabled || mode.value === "import";
    mode.disabled = !!current || !!job || loading || switching;
    style.disabled = mode.disabled;
    $("expressionLabel").hidden = $("expressionMode").hidden = !auto;
    $("expressionMode").disabled = mode.disabled;
    $("directionTools").hidden = fixed;
    $("buildPlan").hidden = !auto;
    $("buildPlan").textContent = tr(
      job ? "Cancel analysis" : applied ? "Analyze again" : "Analyze audio",
    );
    $("pickPlan").hidden = auto;
    $("editPlan").hidden = !applied;
    $("buildPlan").disabled =
      !job && (!clip || !selectedAvatar || mode.disabled);
    $("editPlan").disabled = $("pickPlan").disabled = mode.disabled || !clip;
    const info = $("planSummary");
    info.hidden = fixed;
    info.classList.toggle("bad", !!error);
    info.textContent =
      error ||
      (job
        ? tr("Analyzing phrasing and pauses…")
        : applied
          ? tr("{0} segments · {1} s", applied.length, seconds(clip.duration))
          : tr(
              auto
                ? "Generate directly, or analyze first to preview and edit."
                : "Import a timeline that matches the audio duration.",
            ));
    if (!enabled || fixed || current) return;
    if (job) {
      button("go", "stop", tr("Cancel analysis"));
      $("go").disabled = false;
      $("again").disabled = true;
    } else if (auto && !applied) {
      button("go", "play", tr("Auto-direct & play"));
      $("go").disabled ||= !selectedAvatar || switching;
    } else if (!auto && (!applied || error)) {
      $("go").disabled = true;
    }
  }
  function clear() {
    if (job) {
      job.close();
      job = null;
    }
    applied = null;
    error = "";
    if (dialog.open) dialog.close();
    refresh();
  }
  mode.onchange = () => {
    if (mode.value !== lastMode) {
      lastMode = mode.value;
      clear();
    }
  };
  $("expressionMode").onchange = clear;
  style.addEventListener("change", () => {
    if (mode.value === "auto") clear();
  });
  window.addEventListener("avatar-switch", () => {
    if (mode.value === "auto") clear();
  });
  function stop() {
    if (previewNode) previewNode.stop();
    previewNode = null;
    $("cuePlay").textContent = tr("Preview audio");
  }
  function edit(rows) {
    draft = structuredClone(rows);
    pos = 0;
    error = "";
    silence();
    $("timelineCaption").textContent =
      $("wavName").textContent + " · " + seconds(clip.duration) + " s";
    dialog.showModal();
    show();
  }
  function show() {
    stop();
    $("cueAlert").textContent = "";
    const data = draft[pos];
    $("cueIn").value = data.time_range[0];
    $("cueOut").value = data.time_range[1];
    $("cueIn").disabled = pos === 0;
    $("cueOut").disabled = pos === draft.length - 1;
    $("cueText").value = data.prompt;
    $("cueText").scrollTop = 0;
    $("cueCount").textContent = data.prompt.length + " / 16384";
    $("mergeCue").disabled = pos === draft.length - 1;
    $("splitCue").disabled =
      Math.ceil(2 * data.time_range[1]) - Math.ceil(2 * data.time_range[0]) <
        2 || draft.length >= 2048;
    const list = $("cueList");
    list.replaceChildren(
      ...draft.map((row, i) => {
        const b = document.createElement("button");
        b.textContent =
          String(i + 1).padStart(2, "0") +
          "   " +
          row.time_range.map(seconds).join(" – ") +
          " s";
        b.setAttribute("aria-current", String(i === pos));
        b.onclick = () => {
          if (commit()) {
            pos = i;
            show();
          }
        };
        return b;
      }),
    );
    list.children[pos].scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  function retime(text, duration) {
    return text.replace(
      /^(At 0(?:\.0)?-)\d+(?:\.\d+)?( seconds,)/m,
      (_, prefix, suffix) => prefix + duration.toFixed(1) + suffix,
    );
  }
  function commit() {
    const a = $("cueIn").valueAsNumber,
      b = $("cueOut").valueAsNumber;
    const copy = draft.slice();
    copy[pos] = { time_range: [a, b], prompt: $("cueText").value };
    if (pos)
      copy[pos - 1] = {
        ...draft[pos - 1],
        time_range: [draft[pos - 1].time_range[0], a],
      };
    if (pos + 1 < draft.length)
      copy[pos + 1] = {
        ...draft[pos + 1],
        time_range: [b, draft[pos + 1].time_range[1]],
      };
    try {
      const next = validate(copy);
      for (const [i, row] of next.entries()) {
        const length = row.time_range[1] - row.time_range[0];
        const old = draft[i].time_range;
        if (Math.abs(length - (old[1] - old[0])) > 1e-6) {
          row.prompt = retime(row.prompt, length);
        }
      }
      draft = next;
      $("cueText").value = draft[pos].prompt;
      $("cueAlert").textContent = "";
      return true;
    } catch (e) {
      $("cueAlert").textContent = warn(e, copy);
      return false;
    }
  }
  $("cueText").oninput = () => {
    $("cueCount").textContent = $("cueText").value.length + " / 16384";
  };
  $("splitCue").onclick = () => {
    if (!commit()) return;
    const {
      time_range: [a, b],
      prompt,
    } = draft[pos];
    const mid =
      Math.min(
        Math.ceil(2 * b) - 1,
        Math.max(Math.ceil(2 * a) + 1, Math.round(a + b)),
      ) / 2;
    if (mid >= b) return;
    draft.splice(
      pos,
      1,
      { time_range: [a, mid], prompt: retime(prompt, mid - a) },
      { time_range: [mid, b], prompt: retime(prompt, b - mid) },
    );
    show();
  };
  $("mergeCue").onclick = () => {
    if (!commit()) return;
    const x = draft[pos],
      y = draft[pos + 1];
    const prompt =
      retime(x.prompt, 1) === retime(y.prompt, 1)
        ? retime(x.prompt, y.time_range[1] - x.time_range[0])
        : x.prompt + "\n\n" + y.prompt;
    if (prompt.length > 16384) {
      $("cueAlert").textContent = tr("Merged prompt is too long.");
      return;
    }
    draft.splice(pos, 2, {
      time_range: [x.time_range[0], y.time_range[1]],
      prompt,
    });
    show();
  };
  $("cuePlay").onclick = async () => {
    if (previewNode) {
      stop();
      return;
    }
    if (!commit()) return;
    await openAudio();
    const [a, b] = draft[pos].time_range;
    const src = ctx.createBufferSource();
    src.buffer = clip;
    src.connect(ctx.destination);
    previewNode = src;
    src.onended = () => {
      if (previewNode === src) {
        previewNode = null;
        $("cuePlay").textContent = tr("Preview audio");
      }
    };
    src.start(0, a, b - a);
    $("cuePlay").textContent = tr("Stop");
  };
  $("exportPlan").onclick = () => {
    if (!commit()) return;
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(draft, null, 2)], { type: "application/json" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "sightar-timeline.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
  };
  $("applyPlan").onclick = () => {
    if (commit()) {
      applied = draft;
      dialog.close();
      refresh();
    }
  };
  $("closeTimeline").onclick = $("cancelPlan").onclick = () => dialog.close();
  dialog.onclose = () => {
    stop();
    draft = null;
    refresh();
  };
  $("editPlan").onclick = () => edit(applied);
  $("pickPlan").onclick = () => $("planFile").click();
  $("planFile").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    let rows;
    try {
      if (file.size > 8 * 1024 ** 2) throw Error("Timeline exceeds 4 MiB.");
      rows = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
      edit(validate(rows));
    } catch (err) {
      error =
        err instanceof SyntaxError ? tr("Invalid JSON file.") : warn(err, rows);
      update();
    }
  };
  $("buildPlan").onclick = () => analyze(false);
  function analyze(play) {
    if (job) {
      job.close();
      job = null;
      refresh();
      return;
    }
    silence();
    error = "";
    const avatar = selectedAvatar;
    const ws = (job = new WebSocket("ws://" + location.host + "/plan-audio")),
      source = clip;
    refresh();
    ws.onopen = async () => {
      if (ws !== job) return;
      try {
        ws.send(
          JSON.stringify({
            samples: source.length,
            performance: style.value,
            mood: $("expressionMode").value,
            profileId: selectedAvatar.id,
            revision: selectedAvatar.rev,
          }),
        );
        await uploadPCM(ws, source, () => job === ws);
      } catch {
        ws.close();
      }
    };
    ws.onmessage = ({ data }) => {
      if (job !== ws) return;
      job = null;
      try {
        const msg = JSON.parse(data);
        if (msg.error) throw Error();
        const rows = validate(msg.timeline);
        if (play) {
          if (
            current ||
            !isVidu() ||
            source !== clip ||
            avatar !== selectedAvatar ||
            location.pathname !== "/"
          ) {
            refresh();
            return;
          }
          applied = rows;
          refresh();
          if (!$("go").disabled) start();
          return;
        }
        edit(rows);
      } catch {
        error = tr("Could not build the timeline. Check the audio and avatar.");
      }
      refresh();
    };
    ws.onclose = () => {
      if (job !== ws) return;
      job = null;
      error = tr("Audio analysis disconnected.");
      refresh();
    };
  }
  window.addEventListener("sightar-language", () => {
    update();
    if (dialog.open) stop();
  });
  return {
    generate() {
      if (job || (isVidu() && mode.value === "auto" && !applied)) analyze(true);
      else start();
    },
    update,
    leave() {
      if (job) {
        job.close();
        job = null;
      }
      if (dialog.open) dialog.close();
    },
    clear,
    rows: () => (isVidu() && mode.value !== "fixed" ? applied : undefined),
  };
})();
