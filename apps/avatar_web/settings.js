"use strict";
(() => {
  const vidu = "vidu-s3-nvfp4",
    realita = "realita-nvfp4";
  const tabs = { [vidu]: $("viduSettings"), [realita]: $("realitaSettings") };
  let engine = vidu,
    saved,
    draft = {},
    loading = false,
    saving = false,
    note = "",
    error = false;
  const labels = {
    speech: "Speech",
    expressive: "Expressive speech",
    singing: "Singing",
    idle: "Idle prompt",
    motion: "Speaking motion",
    idle_motion: "Idle motion",
  };
  const changed = (id) =>
    saved &&
    Object.keys(saved[id].values).some(
      (k) => draft[id][k] !== saved[id].values[k],
    );
  function status(key = "", bad = false) {
    note = key;
    error = bad;
    $("promptStatus").textContent = key ? tr(key) : "";
    $("promptStatus").classList.toggle("error", bad);
  }
  function update() {
    for (const [id, btn] of Object.entries(tabs)) {
      btn.disabled = saving || loading;
      btn.setAttribute("aria-pressed", String(engine === id));
      btn.classList.toggle("edited", !!changed(id));
    }
    if (!saved) return;
    const data = saved[engine],
      v = draft[engine];
    let valid = true,
      custom = false;
    for (const key of Object.keys(data.values)) {
      const field = $("prompt-" + key);
      field.disabled = saving || loading;
      const different = v[key] !== data.defaults[key];
      const ok = v[key].trim().length > 0 && v[key].length <= data.limit;
      $("reset-" + key).disabled = !different || saving || loading;
      $("count-" + key).textContent = v[key].length + " / " + data.limit;
      field.setAttribute("aria-invalid", String(!ok));
      custom ||= different;
      valid &&= ok;
    }
    $("restoreEngine").disabled = !custom || saving || loading;
    $("discardPrompts").disabled = !changed(engine) || saving || loading;
    $("savePrompts").disabled = !valid || !changed(engine) || saving || loading;
    if (!note)
      $("promptStatus").textContent = !valid
        ? tr("Prompts cannot be empty.")
        : changed(engine)
          ? tr("Unsaved changes")
          : "";
    $("promptStatus").classList.toggle("error", error || !valid);
  }
  function render() {
    if (!saved) return;
    const data = saved[engine];
    $("promptHint").textContent = tr(
      engine === vidu
        ? "Speech also drives live chat. Use English to describe movement and expression."
        : "Keep the shot, subject and audio tags consistent between scene and motion prompts.",
    );
    $("promptFields").replaceChildren();
    for (const key of Object.keys(data.values)) {
      const card = document.createElement("div");
      card.className = "promptCard";
      const label = document.createElement("label");
      label.htmlFor = "prompt-" + key;
      label.textContent = tr(
        engine === realita && key === "speech"
          ? "Speaking scene"
          : engine === realita && key === "idle"
            ? "Idle scene"
            : labels[key],
      );
      const reset = document.createElement("button");
      reset.id = "reset-" + key;
      reset.textContent = tr("Restore default");
      reset.onclick = () => {
        field.value = data.defaults[key];
        field.oninput();
        field.focus();
      };
      const field = document.createElement("textarea");
      field.id = label.htmlFor;
      field.maxLength = data.limit;
      field.spellcheck = false;
      field.rows =
        engine === realita && ["speech", "idle"].includes(key) ? 11 : 6;
      field.value = draft[engine][key];
      field.oninput = () => {
        draft[engine][key] = field.value;
        status();
        update();
      };
      const count = document.createElement("small");
      count.id = "count-" + key;
      card.append(label, reset, field, count);
      $("promptFields").append(card);
    }
    update();
  }
  for (const [id, btn] of Object.entries(tabs))
    btn.onclick = () => {
      engine = id;
      status();
      render();
    };
  $("restoreEngine").onclick = () => {
    draft[engine] = { ...saved[engine].defaults };
    status();
    render();
  };
  $("discardPrompts").onclick = () => {
    draft[engine] = { ...saved[engine].values };
    status();
    render();
  };
  window.openSettings = async () => {
    if (loading || saving) return;
    if (saved && Object.keys(tabs).some(changed)) return;
    loading = true;
    status("Loading…");
    update();
    try {
      const res = await fetch("/settings-data", { cache: "no-store" });
      if (!res.ok) throw Error();
      saved = await res.json();
      for (const key of Object.keys(tabs))
        draft[key] = { ...saved[key].values };
      status();
      render();
    } catch {
      status("Could not load settings. Reopen this page to retry.", true);
    } finally {
      loading = false;
      update();
    }
  };
  $("savePrompts").onclick = async () => {
    saving = true;
    status("Saving…");
    update();
    try {
      const result = await new Promise((resolve, reject) => {
        const ws = new WebSocket("ws://" + location.host + "/save-settings");
        const timer = setTimeout(() => ws.close(), 15000);
        ws.onopen = () =>
          ws.send(
            JSON.stringify({
              engine,
              values: draft[engine],
              revision: saved[engine].revision,
            }),
          );
        ws.onmessage = ({ data }) => {
          try {
            resolve(JSON.parse(data));
          } catch {
            reject();
          }
        };
        ws.onclose = () => {
          clearTimeout(timer);
          reject();
        };
      });
      if (result.error) {
        status(
          result.error === "busy"
            ? "Engine busy. Try again shortly."
            : result.error === "conflict"
              ? "Settings changed elsewhere. Reload before saving."
              : "Could not save settings. Check your prompts.",
          true,
        );
        return;
      }
      saved[engine] = result.data;
      draft[engine] = { ...result.data.values };
      if (result.restarting) {
        window.invalidateIdle?.();
        isReady = false;
        refresh();
      }
      status(
        result.restarting
          ? "Saved. Reloading the video engine…"
          : "Settings saved.",
      );
      render();
    } catch {
      status("Could not save settings. Check the connection.", true);
    } finally {
      saving = false;
      update();
    }
  };
  window.settingsEngineStatus = (s) => {
    if (note !== "Saved. Reloading the video engine…") return;
    if (s.ready) status("Settings saved.");
    else if (s.standby)
      status(
        "Saved, but the engine could not load. Review your prompts or restore defaults.",
        true,
      );
  };
  window.addEventListener("sightar-language", () => {
    status(note, error);
    render();
  });
})();
