"use strict";
let selectedAvatar = null,
  libraryItems = [];
const asset = (item, kind) =>
  "/avatar-image/" + item.id + "/" + item.rev + "/" + kind;
const editor = $("editor"),
  picker = $("chooser"),
  mouth = $("mouthCanvas");
const detailFields = {
  voice: "voice",
  ttsEngine: "ttsEngine",
  name: "avatarName",
  role: "avatarRole",
  personality: "personality",
  visual: "visualBase",
  greeting: "greeting",
};
let draft = null,
  removing = null;
let voiceList = [],
  playingVoice = null;
function voiceLabel(voice) {
  if (!voice) return "";
  return voice.custom ? voice.name : serviceText(voice.name);
}
function voiceName(item) {
  return (
    voiceLabel(voiceList.find((v) => v.key === item.voice)).split(" · ")[0] ||
    tr("Default voice")
  );
}
function stopVoice(note) {
  const previous = playingVoice;
  playingVoice = null;
  if (previous) {
    previous.button.textContent = tr("▷ Preview");
    if (previous.button !== $("previewVoice") && note)
      $("libraryStatus").textContent = note;
    previous.ws.close();
    if (previous.audio) previous.audio.pause();
    if (previous.url) URL.revokeObjectURL(previous.url);
  }
  $("previewVoice").textContent = tr("▷ Preview");
  const missing = !voiceList.some(
    (v) => v.key === $("voice").value && v.available,
  );
  $("previewVoice").disabled = missing;
  $("voiceNote").textContent =
    note ||
    (missing
      ? tr("Voice not installed. Run scripts/setup_avatar_chat.py.")
      : $("ttsEngine").value === "qwen3"
        ? tr(
            "First preview loads Qwen3-TTS. Built-in voices use a synthesized reference.",
          )
        : tr("Preview the greeting. Studio uses the original uploaded audio."));
}
$("ttsEngine").onchange =
  $("voice").onchange =
  $("greeting").oninput =
    () => stopVoice();
$("previewVoice").onclick = () =>
  playStoredVoice(
    $("previewVoice"),
    $("voice").value,
    $("greeting").value.trim(),
  );
function playStoredVoice(button, voice, text) {
  if (playingVoice?.button === button) return stopVoice();
  stopVoice();
  text ||= tr("Hi, nice to meet you! What would you like to talk about today?");
  const ws = new WebSocket("ws://" + location.host + "/voice-preview");
  const run = (playingVoice = { ws, button });
  ws.binaryType = "blob";
  button.textContent = tr("■ Stop");
  $("voiceNote").textContent = tr("Synthesizing…");
  ws.onopen = () =>
    ws.send(
      JSON.stringify({
        voice,
        text,
        ttsEngine:
          button === $("previewVoice") ? $("ttsEngine").value : "local",
      }),
    );
  ws.onclose = () => {
    if (playingVoice === run && !run.audio)
      stopVoice(tr("Preview disconnected. Please try again."));
  };
  ws.onmessage = async ({ data }) => {
    if (playingVoice !== run) return;
    if (typeof data === "string") return stopVoice(tr(serviceText(data)));
    run.url = URL.createObjectURL(new Blob([data], { type: "audio/wav" }));
    const audio = (run.audio = new Audio(run.url));
    audio.onended = () => {
      if (playingVoice === run) stopVoice();
    };
    $("voiceNote").textContent = tr("Playing · {0}", text);
    try {
      await audio.play();
    } catch {
      if (playingVoice === run)
        stopVoice(tr("Playback failed. Please try again."));
    }
  };
}
async function fetchAsset(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error(tr("Profile changed. Refresh and try again."));
  return response;
}
function mutate(req, files = []) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket("ws://" + location.host + "/profiles");
    const timer = setTimeout(() => ws.close(), 45000);
    ws.onopen = () => {
      ws.send(JSON.stringify(req));
      for (const file of files) ws.send(file);
    };
    ws.onmessage = ({ data }) => {
      const m = JSON.parse(data);
      if (m.ok) resolve(m.id);
      else reject(Error(serviceText(m.error)));
    };
    ws.onclose = () => {
      clearTimeout(timer);
      reject(Error(tr("Could not save. Check the local service.")));
    };
  });
}
function label(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function action(text, fn, cls) {
  const b = label("button", text, cls);
  b.onclick = fn;
  return b;
}
function thumbnail(item) {
  const img = new Image();
  img.alt = "";
  img.loading = "lazy";
  img.src = asset(item, "thumb");
  return img;
}
function voiceUsage() {
  for (const el of $("customRows").querySelectorAll("[data-voice]")) {
    const users = libraryItems.filter(
      (item) => item.voice === el.dataset.voice,
    );
    el.textContent = users.length
      ? tr("Used by {0}", users.map((item) => item.name).join(", "))
      : tr("Not assigned");
  }
}
function renderCards() {
  voiceUsage();
  const grid = $("cards");
  grid.replaceChildren();
  $("libraryStatus").textContent = libraryItems.length
    ? tr("Avatars: {0} · Stored locally", libraryItems.length)
    : tr("No avatars yet. Select New avatar to get started.");
  for (const item of libraryItems) {
    const active = item.id === selectedAvatar?.id;
    const card = label(
      "article",
      "",
      active ? "avatarCard selected" : "avatarCard",
    );
    const cover = label("div", "", "cardPhoto");
    cover.append(thumbnail(item));
    if (active) cover.append(label("span", tr("✓ Selected")));
    const body = label("div", "", "cardBody");
    body.append(
      label("strong", item.name),
      label(
        "span",
        (item.role || tr("Avatar")) +
          " · " +
          voiceName(item) +
          (item.ttsEngine === "qwen3" ? " · Qwen3" : ""),
      ),
      label("p", item.personality || tr("No personality set")),
    );
    const buttons = label("div", "", "cardButtons");
    buttons.append(
      action(tr("Edit"), () => editAvatar(item)),
      action(tr("Delete"), () => askDelete(item), "remove"),
      action(
        active ? tr("Open studio") : tr("Select"),
        async () => {
          if (active) $("studioTab").click();
          else await choose(item);
        },
        "use",
      ),
    );
    body.append(buttons);
    card.append(cover, body);
    grid.append(card);
  }
  grid.append(action(tr("＋ New avatar"), () => editAvatar(), "addCard"));
}
function choices() {
  $("choices").replaceChildren();
  for (const item of libraryItems) {
    const active = item.id === selectedAvatar?.id;
    const row = action("", () => choose(item), active ? "chosen" : "");
    const info = label("div");
    info.append(
      label("strong", item.name),
      label("span", item.role || item.personality || tr("Avatar")),
    );
    row.append(thumbnail(item), info, label("span", active ? "✓" : ""));
    $("choices").append(row);
  }
  if (!libraryItems.length)
    $("choices").append(label("p", tr("Create an avatar first.")));
}
function updateAvatarLabels(item) {
  $("imgName").textContent = item?.name || tr("No avatars");
  $("roleLabel").textContent = item
    ? item.role || item.personality || tr("Avatar")
    : tr("Create one in Avatars.");
}

window.addEventListener("sightar-language", () => {
  updateAvatarLabels(selectedAvatar);
  renderCards();
  choices();
  renderVoiceOptions($("voice").value);
});
async function activate(item) {
  if (item && item.id === selectedAvatar?.id && item.rev === selectedAvatar.rev)
    return;
  if (item) {
    const blob = await (await fetchAsset(asset(item, "photo"))).blob();
    const img = await createImageBitmap(blob);
    portrait.getContext("2d").drawImage(img, 0, 0);
    img.close();
    portraitBytes = new Uint8Array(await blob.arrayBuffer());
    center = [...item.center];
    $("thumb").src = portrait.toDataURL();
  } else {
    portraitBytes = null;
    portrait.getContext("2d").clearRect(0, 0, 480, 640);
    $("thumb").removeAttribute("src");
  }
  selectedAvatar = item || null;
  hasPhoto = !!item;
  $("thumb").hidden = !item;
  updateAvatarLabels(item);
  try {
    localStorage.setItem("sightar.avatar", item?.id || "");
  } catch {}
  window.invalidateIdle?.();
  dispatchEvent(new Event("avatar-switch"));
  resetStats();
  pose();
}
async function refreshLibrary(preferred) {
  const items = await (await fetchAsset("/avatar-list")).json();
  const item = items.find((i) => i.id === preferred) ||
    items.find((i) => i.id === "preset-xiaoya") || items[0];
  await activate(item);
  libraryItems = items;
  renderCards();
  choices();
}
function libraryError(error) {
  $("libraryStatus").textContent = error.message;
  message(error.message, true);
}
async function choose(item) {
  if (current || loading) return;
  loading = true;
  refresh();
  try {
    silence();
    await activate(item);
    picker.close();
    renderCards();
    choices();
    message(tr("Selected {0}", item.name));
  } catch (e) {
    picker.close();
    libraryError(e);
  } finally {
    loading = false;
    refresh();
  }
}
$("chooseAvatar").onclick = async () => {
  if (current || loading) return;
  dispatchEvent(new Event("avatar-selecting"));
  loading = true;
  refresh();
  try {
    await refreshLibrary(selectedAvatar?.id);
    picker.showModal();
  } catch (e) {
    libraryError(e);
  } finally {
    loading = false;
    refresh();
  }
};
$("closeChooser").onclick = () => picker.close();
$("manageAvatars").onclick = () => {
  picker.close();
  $("avatarsTab").click();
};
function mark() {
  const [x, y] = draft.center;
  $("mouthRegion").hidden = $("mouthPin").hidden = !draft.photo;
  $("mouthRegion").style.left = (clamp(x, 128, 352) / 480) * 100 + "%";
  $("mouthRegion").style.top = (clamp(y, 128, 512) / 640) * 100 + "%";
  $("mouthPin").style.left = (x / 480) * 100 + "%";
  $("mouthPin").style.top = (y / 640) * 100 + "%";
  $("uploadPrompt").hidden = !!draft.photo;
  $("reframe").disabled = !draft.photo;
  $("choosePhoto").disabled = false;
  $("mouthNote").textContent = draft.photo
    ? tr("Click the center of the lips · {0}, {1}", x, y)
    : tr("After cropping, click the center of the lips.");
}
mouth.onclick = (e) => {
  if (!draft?.photo) return;
  const r = mouth.getBoundingClientRect();
  draft.center = [
    clamp(Math.floor(((e.clientX - r.left) * 480) / r.width), 0, 479),
    clamp(Math.floor(((e.clientY - r.top) * 640) / r.height), 0, 639),
  ];
  mark();
};
mouth.onkeydown = (e) => {
  if (!draft?.photo) return;
  const dir = {
    ArrowLeft: [-1, 0],
    ArrowRight: [1, 0],
    ArrowUp: [0, -1],
    ArrowDown: [0, 1],
  }[e.key];
  if (dir) {
    e.preventDefault();
    draft.center = dir.map((v, i) =>
      clamp(draft.center[i] + v, 0, i ? 639 : 479),
    );
    mark();
  }
};
function lockEdit(locked) {
  for (const id of [
    "saveAvatar",
    "choosePhoto",
    "reframe",
    "uploadPrompt",
    "cancelEdit",
    "cancelAvatar",
  ])
    $(id).disabled = locked;
  if (!locked) $("reframe").disabled = !draft?.photo;
  editor.oncancel = locked ? (e) => e.preventDefault() : null;
}
async function editAvatar(item) {
  if (loading || current) return;
  draft = {
    item,
    center: item ? [...item.center] : [240, 288],
    view: item?.view,
  };
  $("editTitle").textContent = item ? tr("Edit avatar") : tr("New avatar");
  for (const [field, id] of Object.entries(detailFields))
    $(id).value =
      item?.[field] ||
      (field === "voice" ? "huayan" : field === "ttsEngine" ? "local" : "");
  stopVoice();
  $("editError").textContent = "";
  mouth.getContext("2d").clearRect(0, 0, 480, 640);
  mark();
  editor.showModal();
  $("avatarName").focus();
  if (!item) return;
  lockEdit(true);
  try {
    const [source, photo] = await Promise.all(
      ["source", "photo"].map(async (k) =>
        (await fetchAsset(asset(item, k))).blob(),
      ),
    );
    const bitmap = await createImageBitmap(photo);
    mouth.getContext("2d").drawImage(bitmap, 0, 0);
    bitmap.close();
    Object.assign(draft, { source, photo, originalPhoto: photo });
    mark();
  } catch (e) {
    editor.close();
    libraryError(e);
  } finally {
    lockEdit(false);
  }
}
$("createAvatar").onclick = () => editAvatar();
$("cancelEdit").onclick = $("cancelAvatar").onclick = () => editor.close();
editor.onclose = () => {
  stopVoice();
  draft = null;
  $("photo").value = "";
};
async function crop(source) {
  if (!source || $("choosePhoto").disabled) return;
  lockEdit(true);
  $("editError").textContent = "";
  let img;
  try {
    if (source.size > 32 * 1024 ** 2)
      throw Error(tr("Choose a photo up to 32 MB."));
    img = await createImageBitmap(source, { imageOrientation: "from-image" });
    const cover = Math.max(480 / img.width, 640 / img.height);
    const reopen = source === draft.source;
    const initial = reopen
      ? draft.view
      : {
          scale: cover,
          x: (480 - img.width * cover) / 2,
          y: (640 - img.height * cover) / 2,
        };
    const view = await framePhoto(img, initial, cover);
    if (!view) return;
    let center = [240, 288];
    if (reopen) {
      const ratio = view.scale / initial.scale;
      const x = Math.round(view.x + (draft.center[0] - initial.x) * ratio),
        y = Math.round(view.y + (draft.center[1] - initial.y) * ratio);
      if (x >= 0 && x < 480 && y >= 0 && y < 640) center = [x, y];
    }
    const photo = await new Promise((resolve) =>
      cropCanvas.toBlob(resolve, "image/png"),
    );
    if (!photo)
      throw Error(tr("Could not save the crop. Select the photo again."));
    Object.assign(draft, { photo, source, view, center });
    mouth.getContext("2d").drawImage(cropCanvas, 0, 0);
    mark();
    mouth.focus();
  } catch (e) {
    $("editError").textContent =
      e.name === "Error"
        ? e.message
        : tr("Could not read the photo. Choose another file.");
  } finally {
    img?.close();
    lockEdit(false);
  }
}
$("choosePhoto").onclick = $("uploadPrompt").onclick = () => $("photo").click();
$("photo").onchange = (e) => {
  crop(e.target.files[0]);
  e.target.value = "";
};
$("reframe").onclick = () => crop(draft.source);
$("photoArea").ondragover = (e) => e.preventDefault();
$("photoArea").ondrop = (e) => {
  e.preventDefault();
  crop(e.dataTransfer.files[0]);
};
$("avatarForm").onsubmit = async (e) => {
  e.preventDefault();
  if ($("saveAvatar").disabled) return;
  const { photo, source, item, view, center } = draft;
  const changedPhoto =
    !item ||
    photo !== draft.originalPhoto ||
    center.some((v, i) => v !== item.center[i]);
  const req = { action: "save", id: item?.id, rev: item?.rev, view, center };
  for (const [field, id] of Object.entries(detailFields))
    req[field] = $(id).value.trim();
  if (!photo || !req.name) {
    $("editError").textContent = !photo
      ? tr("Choose a photo first.")
      : tr("Enter a name.");
    return;
  }
  stopVoice();
  lockEdit(true);
  try {
    const key = await mutate(req, [source, photo]);
    editor.close();
    await reloadAfterChange(item ? selectedAvatar?.id : key);
    if (changedPhoto) {
      $("libraryStatus").textContent = libraryOnly
        ? tr(
            "Saved. The new photo and idle video will be prepared when you load the models.",
          )
        : tr(
            "Saved. Preparing the photo and idle video using cached data when available.",
          );
    }
  } catch (e) {
    $("editError").textContent = e.message;
  } finally {
    lockEdit(false);
  }
};
async function reloadAfterChange(id) {
  loading = true;
  refresh();
  try {
    await refreshLibrary(id);
  } catch (e) {
    libraryError(e);
  } finally {
    loading = false;
    refresh();
  }
}
function askDelete(item) {
  if (loading || current) return;
  removing = item;
  $("removeNote").textContent = tr(
    "Delete the photo and profile for “{0}”? This cannot be undone.",
    item.name,
  );
  $("removeAvatar").showModal();
}
$("cancelDelete").onclick = () => $("removeAvatar").close();
$("deleteAvatar").onclick = async () => {
  const { id, rev } = removing;
  $("deleteAvatar").disabled = true;
  try {
    await mutate({ action: "delete", id, rev });
    $("removeAvatar").close();
    await reloadAfterChange(selectedAvatar?.id);
  } catch (e) {
    $("removeNote").textContent = e.message;
  } finally {
    $("deleteAvatar").disabled = false;
  }
};
(async () => {
  let id;
  try {
    id =
      localStorage.getItem("sightar.avatar") ??
      localStorage.getItem("avatar.current");
  } catch {}
  try {
    await refreshVoices();
    await refreshLibrary(id);
  } catch (e) {
    libraryError(e);
  }
  await load();
})();

// The selected clip stays in this dialog until an explicit save.
const importBox = $("voiceImport");
let referenceAudio = null,
  refBytes = null,
  voiceTicket = 0,
  importPlayer = null,
  savingVoice = false;
function voiceRequest(payload, bytes) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket("ws://" + location.host + "/voice-import");
    const timeout = setTimeout(() => ws.close(), 45000);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      ws.send(JSON.stringify(payload));
      if (bytes) ws.send(bytes);
    };
    ws.onmessage = ({ data }) => {
      if (typeof data !== "string") return resolve(data);
      const msg = JSON.parse(data);
      if (msg.error) reject(Error(serviceText(msg.error)));
      else resolve(msg);
    };
    ws.onclose = () => {
      clearTimeout(timeout);
      reject(Error(tr("Connection lost. Please try again.")));
    };
  });
}
async function refreshVoices(select = $("voice").value) {
  voiceList = await (await fetchAsset("/voices")).json();
  renderVoiceOptions(select);
}
function renderVoiceOptions(select) {
  $("voice").replaceChildren();
  $("customRows").replaceChildren();
  $("customBank").hidden = !voiceList.some((v) => v.custom);
  for (const v of voiceList) {
    const option = new Option(
      (v.custom ? tr("Custom · {0}", v.name) : voiceLabel(v)) +
        (v.available ? "" : tr(" (not installed)")),
      v.key,
    );
    option.disabled = !v.available;
    $("voice").add(option);
    if (!v.custom) continue;
    const row = label("div", "", "customRow");

    const del = action(
      tr("Delete"),
      () => askVoiceDelete(v),
      "link removeVoiceButton",
    );
    const listen = action(
      tr("▷ Preview"),
      () => playStoredVoice(listen, v.key),
      "link",
    );
    listen.disabled = !v.available;
    const usage = label("span", "", "voiceUsage");
    usage.dataset.voice = v.key;
    row.append(label("strong", v.name), usage, listen, del);
    $("customRows").append(row);
  }
  voiceUsage();
  if (voiceList.some((v) => v.key === select)) $("voice").value = select;
}
function askVoiceDelete(v) {
  stopVoice();
  const dialog = $("removeVoice"),
    confirmButton = $("confirmVoiceDelete"),
    select = $("replacementVoice");
  const users = libraryItems.filter((item) => item.voice === v.key);
  const expected = Object.fromEntries(users.map((item) => [item.id, item.rev]));
  $("removeVoiceNote").textContent = tr(
    "Delete “{0}” and its saved recording and transcript?",
    v.name,
  );
  $("removeVoiceError").textContent = "";
  $("replaceVoice").hidden = !users.length;
  $("boundAvatars").textContent = tr(
    "Choose a new voice for {0} before deleting this one.",
    users.map((item) => item.name).join(", "),
  );
  select.replaceChildren(new Option(tr("Choose a voice"), ""));
  for (const alt of voiceList) {
    if (alt.key !== v.key && alt.available)
      select.add(new Option(voiceLabel(alt), alt.key));
  }
  select.onchange = () =>
    (confirmButton.disabled = !!users.length && !select.value);
  select.onchange();
  confirmButton.textContent = users.length
    ? tr("Replace and delete")
    : tr("Confirm deletion");
  $("cancelVoiceDelete").onclick = () => dialog.close();
  dialog.oncancel = (e) => {
    if (select.disabled) e.preventDefault();
  };
  confirmButton.onclick = async () => {
    if (users.length && !select.value) return;
    confirmButton.disabled =
      select.disabled =
      $("cancelVoiceDelete").disabled =
        true;
    try {
      await voiceRequest({
        action: "delete",
        key: v.key,
        expected,
        replacement: select.value,
      });
      dialog.close();
      await refreshVoices();
      if (users.length) await reloadAfterChange(selectedAvatar?.id);
      $("libraryStatus").textContent = tr("Voice deleted");
    } catch (e) {
      if (dialog.open) $("removeVoiceError").textContent = e.message;
      else libraryError(e);
    } finally {
      select.disabled = $("cancelVoiceDelete").disabled = false;
      select.onchange();
    }
  };
  dialog.showModal();
}

function stopSample() {
  if (importPlayer) {
    importPlayer.onended = null;
    importPlayer.stop();
    importPlayer.disconnect();
    importPlayer = null;
  }
  $("hearReference").textContent = tr("Play original");
  $("sampleVoice").textContent = tr("▷ Test voice");
}
function playClip(buffer, button) {
  stopSample();
  const node = (importPlayer = ctx.createBufferSource());
  node.buffer = buffer;
  node.connect(ctx.destination);
  node.onended = () => {
    if (importPlayer === node) stopSample();
  };
  button.textContent = tr("■ Stop");
  node.start();
}
function importStatus(text, error = false) {
  $("importStatus").textContent = text;
  $("importStatus").classList.toggle("error", error);
}
function syncImport() {
  const ready =
    !!refBytes &&
    !$("referenceText").disabled &&
    !!$("referenceText").value.trim();
  $("saveVoice").disabled =
    savingVoice || !ready || !$("voiceName").value.trim();
  $("sampleVoice").disabled =
    savingVoice || !ready || !$("sampleSentence").value.trim();
}
function openImport() {
  stopVoice();
  silence();
  stopSample();
  voiceTicket++;
  referenceAudio = null;
  refBytes = null;
  $("voiceFile").value = $("voiceName").value = $("referenceText").value = "";
  $("pickVoice").querySelector("span").textContent = tr(
    "Choose or drop a recording",
  );
  $("sampleSentence").value =
    editor.open && $("greeting").value.trim()
      ? $("greeting").value.trim().slice(0, 80)
      : tr("Hi, nice to meet you! What would you like to talk about today?");
  $("referenceText").disabled = true;
  $("clipSettings").hidden = true;
  importStatus("");
  syncImport();
  importBox.showModal();
}
$("uploadVoice").onclick = $("addVoice").onclick = openImport;
$("pickVoice").onclick = () => $("voiceFile").click();
$("closeImport").onclick = $("cancelImport").onclick = () => {
  if (!savingVoice) importBox.close();
};
importBox.oncancel = (e) => {
  if (savingVoice) e.preventDefault();
};
importBox.onclose = () => {
  voiceTicket++;
  stopSample();
  referenceAudio = refBytes = null;
  $("voiceFile").value = "";
};
function invalidateClip() {
  stopSample();
  voiceTicket++;
  refBytes = null;
  $("referenceText").value = "";
  $("referenceText").disabled = true;
  $("hearReference").disabled = true;
  syncImport();
}
async function transcribe() {
  if (!referenceAudio || savingVoice) return;
  invalidateClip();
  const ticket = voiceTicket;
  const length = referenceAudio.length;
  const start = clamp(
    Math.round(Number($("refStart").value) * 24000),
    0,
    length - 48000,
  );
  const count = clamp(
    Math.round(Number($("refDuration").value) * 24000),
    48000,
    Math.min(360000, length - start),
  );
  $("refStart").value = +(start / 24000).toFixed(3);
  $("refDuration").value = +(count / 24000).toFixed(3);
  refBytes = Int16Array.from(
    referenceAudio.subarray(start, start + count),
    (v) => Math.round(clamp(v, -1, 1) * 32767),
  );
  $("hearReference").disabled = false;
  importStatus(tr("Transcribing on this device…"));
  try {
    const { transcript } = await voiceRequest({ action: "asr" }, refBytes);
    if (ticket !== voiceTicket) return;
    $("referenceText").value = transcript;
    $("referenceText").disabled = false;
    importStatus(
      transcript
        ? tr("Check the transcript, then test the voice with a new sentence.")
        : tr(
            "No speech detected. Enter the transcript or select a different segment.",
          ),
    );
    syncImport();
  } catch (e) {
    if (ticket === voiceTicket) importStatus(e.message, true);
  }
}
async function readVoice(file) {
  if (!file || savingVoice) return;
  invalidateClip();
  referenceAudio = null;
  const ticket = voiceTicket;
  $("clipSettings").hidden = true;
  $("pickVoice").querySelector("span").textContent = file.name;
  importStatus(tr("Reading recording…"));
  try {
    if (file.size > 32 * 1024 ** 2)
      throw Error(tr("Recordings must be 32 MB or smaller."));
    const buffer = await new OfflineAudioContext(1, 1, 24000).decodeAudioData(
      await file.arrayBuffer(),
    );
    if (ticket !== voiceTicket) return;
    if (buffer.duration < 2 || buffer.duration > 180)
      throw Error(tr("Choose a recording between 2 seconds and 3 minutes."));
    referenceAudio = new Float32Array(buffer.length);
    for (let c = 0; c < buffer.numberOfChannels; c++) {
      const data = buffer.getChannelData(c);
      for (let i = 0; i < data.length; i++)
        referenceAudio[i] += data[i] / buffer.numberOfChannels;
    }
    $("voiceName").value = file.name.replace(/\.[^.]+$/, "").slice(0, 32);
    $("refStart").value = 0;
    $("refStart").max = buffer.duration - 2;
    $("refDuration").value = buffer.duration > 15 ? 8 : buffer.duration;
    $("clipSettings").hidden = false;
    await transcribe();
  } catch (e) {
    if (ticket === voiceTicket)
      importStatus(
        e.name === "Error"
          ? e.message
          : tr("Could not decode the recording. Try a WAV or MP3 file."),
        true,
      );
  }
}
$("voiceFile").onchange = (e) => {
  readVoice(e.target.files[0]);
  e.target.value = "";
};
$("pickVoice").ondragover = (e) => e.preventDefault();
$("pickVoice").ondrop = (e) => {
  e.preventDefault();
  readVoice(e.dataTransfer.files[0]);
};
for (const id of ["refStart", "refDuration"]) {
  $(id).oninput = () => {
    invalidateClip();
    importStatus(tr("The transcript will update when you finish editing."));
  };
  $(id).onchange = transcribe;
}

$("voiceName").oninput = syncImport;
$("referenceText").oninput = $("sampleSentence").oninput = () => {
  if (!$("referenceText").disabled) voiceTicket++;
  stopSample();
  syncImport();
};
$("hearReference").onclick = async () => {
  if (importPlayer) return stopSample();
  const ticket = $("referenceText").disabled ? voiceTicket : ++voiceTicket;
  await openAudio();
  if (!refBytes || ticket !== voiceTicket) return;
  const buffer = ctx.createBuffer(1, refBytes.length, 24000);
  buffer.copyToChannel(
    Float32Array.from(refBytes, (x) => x / 32768),
    0,
  );
  playClip(buffer, $("hearReference"));
};
async function processVoice(action) {
  if (importPlayer && action === "preview") return stopSample();
  stopSample();
  const ticket = ++voiceTicket;
  savingVoice = action === "save";
  if (savingVoice)
    for (const el of importBox.querySelectorAll("button,input,textarea"))
      el.disabled = true;
  $("sampleVoice").disabled = true;
  importStatus(
    savingVoice ? tr("Saving…") : tr("Generating the test sentence…"),
  );
  try {
    const payload = {
      action,
      transcript: $("referenceText").value.trim(),
      text: $("sampleSentence").value.trim(),
      name: $("voiceName").value.trim(),
    };
    if (!savingVoice) await openAudio();
    if (ticket !== voiceTicket) return;
    const result = await voiceRequest(payload, refBytes);
    if (ticket !== voiceTicket) return;
    if (action === "preview") {
      const buffer = await ctx.decodeAudioData(result);
      if (ticket !== voiceTicket) return;
      playClip(buffer, $("sampleVoice"));
      importStatus(
        tr("Preview uses this recording and the corrected transcript."),
      );
    } else {
      await refreshVoices(result.key);
      importBox.close();
      if (editor.open)
        stopVoice(tr("Voice saved. Click Save avatar to apply it."));
      else
        $("libraryStatus").textContent = tr(
          "Saved “{0}”. Select it when editing an avatar.",
          payload.name,
        );
    }
  } catch (e) {
    if (ticket === voiceTicket) importStatus(e.message, true);
  } finally {
    if (action === "save") {
      savingVoice = false;
      for (const el of importBox.querySelectorAll("button,input,textarea"))
        el.disabled = false;
    }
    syncImport();
  }
}
$("sampleVoice").onclick = () => processVoice("preview");
$("saveVoice").onclick = () => processVoice("save");
