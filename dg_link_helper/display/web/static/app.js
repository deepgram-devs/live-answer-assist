// dg-link-helper card page. Receives event JSON over a local WebSocket and renders it.
// Safety: all event text goes through textContent (never HTML); links are buttons that ask the
// local server to open the URL (it opens only links that were on an approved card); debug draft
// URLs are plain text, defanged, never clickable.
"use strict";

(function () {
  const MAX_ITEMS = 10;
  const MAX_TRANSCRIPT = 50;
  const SEE_THROUGH_DEFAULT = 35;
  const STORE_MODE = "dglh.mode";
  const STORE_OPACITY = "dglh.opacity";
  const RECONNECT_MS = [500, 1000, 2000, 5000];
  const CONTROL_RE = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g;

  const $ = (id) => document.getElementById(id);
  const token = new URLSearchParams(location.search).get("token") || "";
  let socket = null;
  let attempts = 0;
  let closedByUser = false;

  // ---------- helpers ----------

  function clean(text) {
    return String(text == null ? "" : text).replace(CONTROL_RE, "");
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = clean(text);
    return node;
  }

  function chip(text) {
    return el("span", "chip", text);
  }

  // Mirrors display/terminal.py defang(): an https URL becomes "hxxps://a[.]b/x".
  function defang(url) {
    const m = /^(?:([a-z][a-z0-9+.-]*):(\/\/)?)?([^\/?#]*)([\s\S]*)$/i.exec(clean(url));
    if (!m) return clean(url).replace(/:/g, "[:]").replace(/\./g, "[.]");
    let out = "";
    if (m[1] !== undefined) {
      const scheme = m[1].toLowerCase();
      out = (scheme === "http" || scheme === "https") ? "hxxp" + scheme.slice(4) + ":" : m[1] + "[:]";
      out += m[2] || "";
    }
    return out + m[3].replace(/\./g, "[.]") + m[4].split("://").join("[:]//");
  }

  function defangText(text) {
    return clean(text).replace(/\b(?:[a-z][a-z0-9+.-]*:\/\/|www\.|mailto:)\S+/gi, (m) => defang(m));
  }

  function host(url) {
    try { return new URL(url).host; } catch (e) { return ""; }
  }

  function seconds(ms) {
    return (Number(ms) / 1000).toFixed(1) + "s";
  }

  // ---------- status ----------

  function setStatus(message, state) {
    $("status").textContent = clean(message);
    const orb = $("orb");
    orb.classList.toggle("listening", state === "listening");
    orb.classList.toggle("error", state === "error");
  }

  // ---------- cards ----------

  function itemFor(id) {
    return document.querySelector('.item[data-id="' + CSS.escape(String(id)) + '"]');
  }

  function addItem(id) {
    const list = $("cards");
    $("empty").hidden = true;
    const item = el("article", "item");
    item.dataset.id = String(id);
    list.insertBefore(item, list.querySelector(".item"));
    const items = list.querySelectorAll(".item");
    items.forEach((node, i) => node.classList.toggle("older", i > 0));
    for (let i = MAX_ITEMS; i < items.length; i++) items[i].remove();
    return item;
  }

  function questionLine(text) {
    const p = el("p", "question");
    p.append(el("span", "q", "Q"), chip(text));
    return p;
  }

  function renderCard(card) {
    if (itemFor(card.id) && itemFor(card.id).querySelector(".card")) return;
    const item = itemFor(card.id) || addItem(card.id);
    const box = el("section", card.kind === "no_answer" ? "card no-answer" : "card");
    box.append(questionLine(card.question));
    const meta = el("div", "meta");
    if (card.kind === "no_answer") {
      // Only the question and the team: a no_answer card never has draft text or links.
      const p = el("p", "redirect");
      p.append(chip("No approved answer — ask: " + clean(card.ask)));
      box.append(p);
    } else {
      if (card.say) {
        const p = el("p", "say");
        p.append(chip(card.say));
        box.append(p);
      }
      const links = el("div", "links");
      (card.links || []).slice(0, 3).forEach((link) => {
        const button = el("button", "link");
        button.type = "button";
        button.append($("icon-link").content.cloneNode(true), el("span", "title", link.title));
        button.append(el("span", "host", host(link.url)));
        button.title = clean(link.url);
        button.addEventListener("click", () => send({ type: "open", url: link.url }));
        links.append(button);
      });
      if (links.childElementCount) box.append(links);
      meta.append(el("span", null, "confidence " + Number(card.confidence)));
    }
    meta.append(el("span", null, seconds(card.latency_ms)));
    box.append(meta);
    item.prepend(box);
  }

  function debugLine(label, text, className) {
    const p = el("p", className || null);
    p.append(el("span", "k", label), document.createTextNode(defangText(text)));
    return p;
  }

  function renderDebug(event) {
    const item = itemFor(event.id) || addItem(event.id);
    if (item.querySelector(".debug")) return;
    const box = el("section", "debug");
    box.append(el("h3", "label", "DEBUG — draft, not approved"));
    box.append(debugLine("Q", event.question));
    box.append(debugLine("Draft", event.draft_say || "(none)"));
    if ((event.draft_links || []).length) {
      const list = el("ul");
      event.draft_links.forEach((link) => {
        // Plain text, never a link. Rejected (not allowlisted) URLs are defanged and marked.
        const url = link.allowlisted ? clean(link.url) : defang(link.url);
        const title = link.allowlisted ? clean(link.title) : defangText(link.title);
        const li = el("li", null, title + " — " + url);
        if (!link.allowlisted) li.append(el("span", "rejected", "REJECTED"));
        list.append(li);
      });
      box.append(list);
    }
    const score = event.critic_score == null ? "—" : String(event.critic_score);
    const passes = event.critic_passes == null ? "—" : (event.critic_passes ? "yes" : "no");
    box.append(el("p", "score",
      "score " + score + " / threshold " + event.threshold + " · critic passes: " + passes));
    if ((event.failed_checks || []).length) {
      box.append(debugLine("Failed checks", event.failed_checks.join(", ")));
    }
    (event.guard_reasons || []).forEach((reason) => box.append(debugLine("Guard", reason)));
    const outcome = event.outcome + (event.reason ? " (" + event.reason + ")" : "");
    box.append(debugLine("Outcome", outcome));
    if (event.outcome === "no_answer") {
      box.append(el("p", "redirect", "No approved answer — ask: " + clean(event.ask)));
    }
    const timings = Object.entries(event.timings || {})
      .map(([name, ms]) => clean(name).replace(/_ms$/, "") + " " + Number(ms) + "ms");
    if (timings.length) box.append(el("p", "timings", timings.join(" · ")));
    item.append(box);
  }

  // ---------- transcript ----------

  function renderTranscript(event) {
    if (!event.is_final) return;
    const list = $("transcript-lines");
    const li = el("li", event.speaker === "customer" ? "customer" : "rep");
    li.append(el("span", "who", event.speaker === "customer" ? "Customer" : "You"));
    li.append(document.createTextNode(clean(event.text)));
    list.append(li);
    while (list.childElementCount > MAX_TRANSCRIPT) list.firstElementChild.remove();
    const pane = $("transcript");
    pane.scrollTop = pane.scrollHeight;
  }

  // ---------- socket ----------

  function reset() {
    document.querySelectorAll("#cards .item").forEach((node) => node.remove());
    $("empty").hidden = false;
    $("transcript-lines").replaceChildren();
  }

  function handle(data) {
    let event;
    try { event = JSON.parse(data); } catch (e) { return; }
    if (!event || event.v !== 1) return;
    if (event.type === "card") renderCard(event);
    else if (event.type === "debug") renderDebug(event);
    else if (event.type === "transcript") renderTranscript(event);
    else if (event.type === "status") setStatus(event.message, event.state);
  }

  function send(message) {
    if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
  }

  function connect() {
    if (closedByUser) return;
    const ws = new WebSocket("ws://" + location.host + "/ws?token=" + encodeURIComponent(token));
    socket = ws;
    ws.addEventListener("open", () => {
      attempts = 0;
      reset(); // the server replays its recent events on every connect
    });
    ws.addEventListener("message", (msg) => handle(msg.data));
    ws.addEventListener("close", () => {
      if (closedByUser) return;
      setStatus("disconnected", "stopped");
      const delay = RECONNECT_MS[Math.min(attempts, RECONNECT_MS.length - 1)];
      attempts += 1;
      setTimeout(connect, delay);
    });
  }

  // ---------- toolbar ----------

  function store(key, value) {
    try { localStorage.setItem(key, value); } catch (e) { /* storage off: not remembered */ }
  }

  function load(key) {
    try { return localStorage.getItem(key); } catch (e) { return null; }
  }

  function applyOpacity(percent) {
    const value = Math.min(100, Math.max(20, Number(percent) || SEE_THROUGH_DEFAULT));
    $("opacity").value = String(value);
    if (document.body.classList.contains("see-through")) {
      document.documentElement.style.setProperty("--panel-alpha", String(value / 100));
    }
    return value;
  }

  function setSeeThrough(on) {
    document.body.classList.toggle("see-through", on);
    $("btn-see-through").setAttribute("aria-pressed", String(on));
    $("opacity-wrap").hidden = !on;
    if (on) applyOpacity(load(STORE_OPACITY) || SEE_THROUGH_DEFAULT);
    else document.documentElement.style.setProperty("--panel-alpha", "1");
    store(STORE_MODE, on ? "see-through" : "solid");
  }

  function toggle(buttonId, apply) {
    const button = $(buttonId);
    const on = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", String(on));
    apply(on);
  }

  function init() {
    if (new URLSearchParams(location.search).get("ui") === "window") {
      document.documentElement.classList.add("window");
    }
    setSeeThrough(load(STORE_MODE) === "see-through");
    $("btn-see-through").addEventListener("click", () =>
      setSeeThrough(!document.body.classList.contains("see-through")));
    $("opacity").addEventListener("input", (e) => store(STORE_OPACITY, applyOpacity(e.target.value)));
    $("btn-transcript").addEventListener("click", () =>
      toggle("btn-transcript", (on) => { $("transcript").hidden = !on; }));
    $("btn-collapse").addEventListener("click", () =>
      toggle("btn-collapse", (on) => document.body.classList.toggle("collapsed", on)));
    $("btn-close").addEventListener("click", () => {
      send({ type: "close" });
      closedByUser = true;
      if (socket) socket.close();
      document.body.classList.add("closed");
      setStatus("closed", "stopped");
    });
    document.addEventListener("keydown", (e) => {
      if (e.metaKey && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "t") {
        e.preventDefault();
        setSeeThrough(!document.body.classList.contains("see-through"));
      }
    });
    connect();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
