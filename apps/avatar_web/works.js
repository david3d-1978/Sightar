"use strict";

const player = $("workPlayer");
const movie = player.querySelector("video");
$("closeWork").onclick = () => player.close();
player.onclose = () => {
  movie.pause();
  movie.removeAttribute("src");
  movie.load();
};

function workCard(item) {
  const card = $("workTemplate").content.firstElementChild.cloneNode(true);
  const base = "/work/" + item.id + "/";
  const src = base + "video.mp4";
  const date = new Date(item.created);
  const name = item.avatar + " · " + item.title;
  card.querySelector("img").src = base + "cover.jpg";
  card.querySelector("span").textContent = time(item.duration);
  card.querySelector("strong").textContent = item.avatar;
  const title = card.querySelector("p");
  title.title = title.textContent = item.title;
  card.querySelector("small").textContent =
    date.toLocaleString(uiLanguage, { hour12: false }) +
    " · " +
    (item.size / 1048576).toFixed(1) +
    " MB";
  const cover = card.querySelector(".workCover");
  cover.setAttribute("aria-label", tr("Play {0}", name));
  cover.onclick = () => {
    $("workName").textContent = name;
    movie.src = src;
    player.showModal();
    movie.play().catch(() => {});
  };
  const link = card.querySelector("a");
  link.href = src;
  link.download =
    item.avatar +
    "-" +
    item.title.replace(/\.[^.]+$/, "") +
    "-" +
    item.created +
    ".mp4";
  const remove = card.querySelector(".workBody button");
  remove.onclick = async () => {
    if (
      !confirm(
        tr("Delete “{0}” from this device? This cannot be undone.", name),
      )
    )
      return;
    remove.disabled = true;
    try {
      await new Promise((resolve, reject) => {
        const socket = new WebSocket("ws://" + location.host + "/remove-work");
        socket.onopen = () => socket.send(item.id);
        socket.onmessage = ({ data }) => (data === "ok" ? resolve() : reject());
        socket.onclose = reject;
      });
      await loadWorks();
    } catch {
      remove.disabled = false;
      $("worksInfo").textContent = tr(
        "Could not delete. Close any player using this file and try again.",
      );
    }
  };
  return card;
}
let workRequest = 0;
async function loadWorks() {
  const id = ++workRequest;
  const info = $("worksInfo");
  info.textContent = tr("Loading local videos…");
  try {
    const response = await fetch("/work-list", { cache: "no-store" });
    if (!response.ok) throw Error();
    const items = await response.json();
    if (id !== workRequest) return;
    $("workCards").replaceChildren(...items.map(workCard));
    info.textContent = items.length
      ? tr(
          "Videos: {0} · {1} MB · Local folder data/works",
          items.length,
          (items.reduce((sum, item) => sum + item.size, 0) / 1048576).toFixed(
            1,
          ),
        )
      : tr(
          "No videos yet. Completed Studio videos are saved locally in data/works.",
        );
  } catch {
    if (id === workRequest)
      info.textContent = tr("Could not load videos. Check the local service.");
  }
}
$("refreshWorks").onclick = loadWorks;
