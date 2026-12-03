// live-answer-assist card page. Receives event JSON over a local WebSocket and renders it.
// Safety: all event text goes through textContent (never HTML); links are buttons that ask the
// local server to open the URL (it opens only links that were on an approved card); debug draft
// URLs are plain text, defanged, never clickable.
// Home view (gear): settings from the server's "settings" message; changes are sent back as
// "settings_put" and checked again in Python (the page is never trusted).
// Keys (Home view): write-only. A key typed here is sent once ("key_set") and the field is
// cleared; the server only ever reports set / not set and where it comes from, never a value.
// Start screen: the server's "app" message (call state + status info) shows the start screen
// between calls; Start and Stop are sent as "start" / "stop" and guarded again in Python.
// When the call count changes, the last call's cards and transcript are cleared.
// Knowledge (Home view): docs status + "Refresh docs", your files (sent as base64 chunks over
// the WebSocket, knowledge only, never links) and added approved URLs. Python validates every
// file and URL again; URLs here are plain text, never clickable.
// Recent sessions (Home view): the server lists your session logs ("sessions") and sends one
// timeline as structured JSON ("session"). Drafts in a log are NOT approved: they are only
// asked for with "Show drafts", shown as plain text (URLs already defanged in Python), never
// clickable. A logged card link is a button only if Python found it on the current allowlist.
"use strict";

(function () {
  const MAX_ITEMS = 10;
  const MAX_TRANSCRIPT = 50;
  const SEE_THROUGH_DEFAULT = 35;
  const STORE_MODE = "live-answer-assist.mode";
  const STORE_OPACITY = "live-answer-assist.opacity";
  // Keys saved before the rename (dg-link-helper): read when the new key is absent, then copied.
  const LEGACY_STORE = { [STORE_MODE]: "dglh.mode", [STORE_OPACITY]: "dglh.opacity" };
  const RECONNECT_MS = [500, 1000, 2000, 5000];
  // After this many failed reconnects the app has stopped (each run uses a new port and token).
  const MAX_RECONNECTS = 6;
  const MODES = ["solid", "see-through"];
  const CONTROL_RE = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g;

  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  const token = params.get("token") || "";
  // The floating window (ui=window) has a close button and reports UI changes to Python.
  const inWindow = params.get("ui") === "window";
  let socket = null;
  let attempts = 0;
  let closedByUser = false;
  let settings = null; // the last "settings" message from the server (null: not offered)
  let keysError = "";
  let app = null; // the last "app" message (null: no start screen, cards only)
  let lastCall; // the call count seen since this connection opened (undefined: none yet)
  // "next call" settings are read again at every press of Start.
  const APPLIES_LABEL = { now: "applies now", next_call: "next Start" };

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

  // Mirrors display/terminal.py defang(): an https URL becomes "hxxps://a[.]b/x"; leading
  // whitespace and zero-width/format/bidi control chars are dropped and a protocol-relative
  // "//host" gets its host defanged too.
  function defang(url) {
    const text = clean(url).replace(
      /^[\s\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]+/, "");
    const m = /^(?:([a-z][a-z0-9+.-]*):)?([\/\\]{2,})?([^\/?#]*)([\s\S]*)$/i.exec(text);
    if (!m) return text.replace(/:/g, "[:]").replace(/\./g, "[.]");
    let out = "";
    if (m[1] !== undefined) {
      const scheme = m[1].toLowerCase();
      out = (scheme === "http" || scheme === "https") ? "hxxp" + scheme.slice(4) + ":" : m[1] + "[:]";
    }
    out += m[2] || "";
    return out + m[3].replace(/\./g, "[.]") + m[4].split("://").join("[:]//");
  }

  function defangText(text) {
    return clean(text).replace(/\b(?:[a-z][a-z0-9+.-]*:\/\/|www\.|mailto:)\S+/gi, (m) => defang(m));
  }

  function host(url) {
    try { return new URL(url).host; } catch (e) { return ""; }
  }

  // Mirrors events.py confidence_level_for(): older events have no confidence_level.
  function confidenceLevel(card) {
    const level = clean(card.confidence_level);
    if (["high", "medium", "low"].includes(level)) return level;
    const value = Number(card.confidence);
    return value >= 0.75 ? "high" : (value >= 0.45 ? "medium" : "low");
  }

  // "Medium · check PCI scope" (just "High" without a note). Callers defang it (plain text).
  function confidenceLabel(level, note) {
    const word = level.charAt(0).toUpperCase() + level.slice(1);
    const text = clean(note).trim();
    return text ? word + " · " + text : word;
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

  // Keep the newest MAX_ITEMS cards and, separately, the newest MAX_ITEMS debug-only panels
  // (no_card/error drafts), so --debug noise never pushes real cards out.
  function trimItems() {
    const kept = { card: 0, debugOnly: 0 };
    $("cards").querySelectorAll(".item").forEach((node, i) => {
      node.classList.toggle("older", i > 0);
      const kind = node.classList.contains("debug-only") ? "debugOnly" : "card";
      kept[kind] += 1;
      if (kept[kind] > MAX_ITEMS) node.remove();
    });
  }

  function addItem(id, debugOnly) {
    const list = $("cards");
    $("empty").hidden = true;
    const item = el("article", debugOnly ? "item debug-only" : "item");
    item.dataset.id = String(id);
    list.insertBefore(item, list.querySelector(".item"));
    trimItems();
    return item;
  }

  function questionLine(text) {
    const p = el("p", "question");
    p.append(el("span", "q", "Q"), chip(text));
    return p;
  }

  function renderCard(card) {
    if (itemFor(card.id) && itemFor(card.id).querySelector(".card")) return;
    const item = itemFor(card.id) || addItem(card.id, false);
    item.classList.remove("debug-only");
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
      meta.append(el("span", "confidence",
        defangText(confidenceLabel(confidenceLevel(card), card.confidence_note))));
    }
    meta.append(el("span", null, seconds(card.latency_ms)));
    // Reused from the answer cache (no new writer or critic call): a calm label, not a badge.
    if (card.cached === true && card.kind !== "no_answer") {
      meta.append(el("span", "cached", "cached"));
    }
    box.append(meta);
    item.prepend(box);
  }

  function debugLine(label, text, className) {
    const p = el("p", className || null);
    p.append(el("span", "k", label), document.createTextNode(defangText(text)));
    return p;
  }

  function renderDebug(event) {
    const hasCard = event.outcome === "card" || event.outcome === "no_answer";
    const existing = itemFor(event.id);
    // A draft for a card that is no longer shown would be an orphan panel: skip it.
    if (hasCard && !(existing && existing.querySelector(".card"))) return;
    const item = existing || addItem(event.id, true);
    if (item.querySelector(".debug")) return;
    const box = el("section", "debug");
    box.append(el("h3", "label", "DEBUG — draft, not approved"));
    box.append(debugLine("Q", event.question));
    box.append(debugLine("Draft", event.draft_say || "(none)"));
    // The writer's supporting quote (quote check): plain text, never on the card itself.
    if (event.quote) box.append(debugLine("Quote", event.quote));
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
    if (["high", "medium", "low"].includes(event.confidence_level)) {
      box.append(debugLine("Confidence",
        confidenceLabel(event.confidence_level, event.confidence_note)));
    }
    const score = event.critic_score == null ? "—" : String(event.critic_score);
    const passes = event.critic_passes == null ? "—" : (event.critic_passes ? "yes" : "no");
    box.append(el("p", "score",
      "score " + score + " / threshold " + event.threshold + " · critic passes: " + passes));
    if (event.cached === true) {
      box.append(el("p", "cached", "cached — reused approved card, no new draft or critic call"));
    }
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

  // ---------- start screen ----------

  function handleApp(message) {
    if (!message || typeof message.state !== "string") return;
    const calls = Number(message.calls) || 0;
    if (lastCall !== undefined && calls !== lastCall) {
      reset(); // a new call: the last call's cards and transcript go
      send({ type: "settings_get" }); // "This call" lines
    }
    lastCall = calls;
    app = message;
    renderStart();
  }

  function infoRow(list, label, text, className) {
    if (!text) return;
    list.append(el("dt", null, label), el("dd", className || null, text));
  }

  function renderStart() {
    const idle = app.state === "idle";
    const stopping = app.state === "stopping";
    document.body.classList.toggle("app-idle", idle);
    document.body.classList.toggle("app-running", !idle);
    $("start").hidden = !idle;
    $("btn-close").hidden = false; // quits the app (window and browser page)
    const stop = $("btn-stop");
    stop.hidden = idle;
    stop.disabled = stopping;
    stop.textContent = stopping ? "Stopping…" : "Stop";
    const info = (app.info && typeof app.info === "object") ? app.info : {};
    const missing = Array.isArray(info.keys_missing) ? info.keys_missing.map(clean) : [];
    $("btn-start").disabled = !idle || missing.length > 0;
    const error = clean(app.error || info.error || "");
    $("start-error").hidden = !error;
    $("start-error").textContent = error;
    $("start-notice").hidden = !app.notice;
    $("start-notice").textContent = clean(app.notice || "");
    $("start-keys").hidden = missing.length === 0;
    $("start-keys").textContent = missing.length
      ? "Missing API key: " + missing.join(", ") + ". Add it in Settings → Keys (the gear, top right), then press Start."
      : "";
    const list = $("start-info");
    list.replaceChildren();
    infoRow(list, "Package", info.package);
    infoRow(list, "FAQ", info.faq);
    infoRow(list, "", info.faq_warning, "warn");
    infoRow(list, "Docs", info.docs);
    infoRow(list, "", info.docs_warning, "warn");
    infoRow(list, "Knowledge", info.knowledge);
    if (Array.isArray(info.keys)) {
      infoRow(list, "Keys", info.keys.filter((k) => k.required || k.set)
        .map((k) => clean(k.label) + (k.set ? " set" : " not set")).join(" · "));
    }
    infoRow(list, "Audio", info.audio);
    infoRow(list, "Model", info.model);
    infoRow(list, "Strictness", info.strictness);
    infoRow(list, "Brief", info.brief);
    if (typeof info.debug === "boolean") infoRow(list, "Debug panel", info.debug ? "on" : "off");
    if (typeof info.session_log === "boolean") {
      infoRow(list, "Session log", info.session_log ? "on" : "off");
    }
    const overridden = Object.entries(info.overridden || {}).map(([, name]) => clean(name));
    if (overridden.length) infoRow(list, "Flags", "this run: " + overridden.join(", "));
    const last = { finished: "Last call ended.", stopped: "Last call stopped.",
      error: "Last call ended with an error." }[app.last] || "";
    $("start-last").textContent = last;
  }

  function handle(data) {
    let event;
    try { event = JSON.parse(data); } catch (e) { return; }
    if (!event || event.v !== 1) return;
    if (event.type === "card") renderCard(event);
    else if (event.type === "debug") renderDebug(event);
    else if (event.type === "transcript") renderTranscript(event);
    else if (event.type === "status") setStatus(event.message, event.state);
    else if (event.type === "settings") handleSettings(event);
    else if (event.type === "keys") renderKeys(event);
    else if (event.type === "app") handleApp(event);
    else if (event.type === "knowledge") renderKnowledge(event);
    else if (event.type === "sessions") renderSessions(event);
    else if (event.type === "session") renderSession(event);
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
      lastCall = undefined; // the server sends its call state first, then replays the call
      reset(); // the server replays its recent events on every connect
      send({ type: "settings_get" }); // no reply when this run offers no settings
      send({ type: "keys_get" });
      send({ type: "knowledge_get" });
    });
    ws.addEventListener("message", (msg) => handle(msg.data));
    ws.addEventListener("close", () => {
      if (closedByUser) return;
      if (attempts >= MAX_RECONNECTS) {
        setStatus("app stopped — reopen from the terminal", "stopped");
        document.body.classList.add("closed");
        return;
      }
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
    try {
      let value = localStorage.getItem(key);
      if (value === null && LEGACY_STORE[key]) {
        value = localStorage.getItem(LEGACY_STORE[key]);
        if (value !== null) localStorage.setItem(key, value);
      }
      return value;
    } catch (e) { return null; }
  }

  // Python keeps the window's last see-through choice across runs (each run is a new origin,
  // so localStorage alone can't) and passes it back in the URL.
  function sendPrefs() {
    if (!inWindow) return;
    const mode = document.body.classList.contains("see-through") ? "see-through" : "solid";
    send({ type: "prefs", mode: mode, opacity: Number($("opacity").value) });
  }

  function initialMode() {
    const stored = load(STORE_MODE);
    if (MODES.includes(stored)) return stored;
    return MODES.includes(params.get("mode")) ? params.get("mode") : "solid";
  }

  function applyOpacity(percent) {
    const value = Math.min(100, Math.max(20, Math.round(Number(percent)) || SEE_THROUGH_DEFAULT));
    $("opacity").value = String(value);
    if (document.body.classList.contains("see-through")) {
      document.documentElement.style.setProperty("--panel-alpha", String(value / 100));
    }
    return value;
  }

  // Save the look for later runs: the window reports "prefs" (Python mirrors it into the
  // settings file); a browser page writes the settings directly.
  function persistLook() {
    if (inWindow) { sendPrefs(); return; }
    if (!settings) return;
    const mode = document.body.classList.contains("see-through") ? "see-through" : "solid";
    sendSettings({ window_mode: mode, window_opacity: Number($("opacity").value) });
  }

  function setSeeThrough(on, persist) {
    document.body.classList.toggle("see-through", on);
    $("btn-see-through").setAttribute("aria-pressed", String(on));
    $("opacity-wrap").hidden = !on;
    if (on) applyOpacity(load(STORE_OPACITY) || params.get("opacity") || SEE_THROUGH_DEFAULT);
    else document.documentElement.style.setProperty("--panel-alpha", "1");
    store(STORE_MODE, on ? "see-through" : "solid");
    if (persist !== false) persistLook();
  }

  // ---------- home (settings) ----------

  function sendSettings(values) {
    send({ type: "settings_put", values: values });
  }

  function setHome(open) {
    document.body.classList.toggle("home-open", open);
    $("home").hidden = !open;
    $("btn-home").setAttribute("aria-pressed", String(open));
    if (open) {
      send({ type: "settings_get" });
      send({ type: "keys_get" });
      send({ type: "knowledge_get" });
      send({ type: "sessions_list" }); // no reply when this run offers no session list
    }
  }

  // The saved window look applies now: take it from the settings file (each run is a new page
  // origin, so localStorage alone forgets it). Never sends anything back.
  function applyLookFrom(values) {
    if (!values || !MODES.includes(values.window_mode)) return;
    const opacity = Number(values.window_opacity);
    if (opacity >= 20 && opacity <= 100) {
      store(STORE_OPACITY, String(opacity));
      $("opacity").value = String(opacity);
    }
    setSeeThrough(values.window_mode === "see-through", false);
  }

  function handleSettings(message) {
    if (!message || typeof message.values !== "object" || message.values === null) return;
    const first = settings === null;
    settings = message;
    $("btn-home").hidden = false;
    if (first || !message.error) applyLookFrom(message.values);
    $("home-error").hidden = !message.error;
    $("home-error").textContent = clean(message.error || "");
    $("home-path").textContent = message.path ? "Saved in " + clean(message.path) : "";
    renderHome();
  }

  function setting(title, key) {
    const box = el("section", "setting");
    const head = el("div", "setting-head");
    head.append(el("h3", null, title));
    const applies = (settings.applies || {})[key];
    if (APPLIES_LABEL[applies]) {
      head.append(el("span", applies === "now" ? "applies now" : "applies", APPLIES_LABEL[applies]));
    }
    box.append(head);
    const override = (settings.overridden || {})[key];
    if (override) box.append(el("p", "hint override", "Overridden this run by " + override));
    return box;
  }

  function choice(type, name, value, label, checked, onChange) {
    const wrap = el("label", "choice");
    const input = document.createElement("input");
    input.type = type;
    input.name = name;
    input.value = value;
    input.checked = checked;
    input.addEventListener("change", () => onChange(input));
    wrap.append(input, el("span", null, label));
    return wrap;
  }

  // With nothing saved, the option that applies anyway (the package's own value or the
  // built-in default) is marked "default".
  function radios(box, key, options, current) {
    const fallback = current == null ? (settings.defaults || {})[key] : null;
    options.forEach((opt) => {
      const row = choice("radio", "set-" + key, opt.value, opt.label, current === opt.value,
        (input) => { if (input.checked) sendSettings({ [key]: opt.value }); });
      if (fallback && fallback === opt.value) row.append(el("span", "default", "default"));
      box.append(row);
    });
  }

  function toggleRow(box, key, label, current) {
    box.append(choice("checkbox", "set-" + key, "on", label, current === true,
      (input) => sendSettings({ [key]: input.checked })));
  }

  function renderHome() {
    const values = settings.values || {};
    const options = settings.options || {};
    const now = settings.current || {};
    const out = [];

    const model = setting("Model", "model_preset");
    radios(model, "model_preset", options.model_preset || [], values.model_preset);
    if (now.writer_model) {
      model.append(el("p", "hint", "This call: writer " + now.writer_model + " · critic " +
        now.critic_model));
    }
    out.push(model);

    const strict = setting("Strictness", "strictness");
    radios(strict, "strictness", (options.strictness || []).map((o) =>
      ({ value: o.value, label: o.label + " (critic score ≥ " + o.min_score + ")" })),
      values.strictness);
    if (now.min_score != null) strict.append(el("p", "hint", "This call: critic score ≥ " + now.min_score));
    out.push(strict);

    const debug = setting("Debug panel", "debug");
    toggleRow(debug, "debug", "Show drafts and critic scores (testing only)", values.debug);
    out.push(debug);

    const pkg = setting("Package and audience", "package");
    const packages = settings.packages || [];
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Knowledge package");
    const chosen = values.package || now.package || "";
    packages.forEach((p) => {
      const option = el("option", null, p.name + (p.audience ? " — " + p.audience : ""));
      option.value = p.name;
      option.selected = p.name === chosen;
      select.append(option);
    });
    select.addEventListener("change", () => sendSettings({ package: select.value }));
    pkg.append(select);
    const info = packages.find((p) => p.name === chosen);
    if (info) {
      if (info.description) pkg.append(el("p", "hint", info.description));
      pkg.append(el("p", "hint", "No-answer cards route to:"));
      const teams = el("ul", "teams");
      (info.teams || []).forEach((team) => {
        const li = el("li", null, team);
        if (team === info.default_team) li.append(el("span", "default", "default"));
        teams.append(li);
      });
      pkg.append(teams);
    }
    if (now.package) pkg.append(el("p", "hint", "This call: " + now.package));
    out.push(pkg);

    const look = setting("Window look", "window_mode");
    const mode = document.body.classList.contains("see-through") ? "see-through" : "solid";
    [["solid", "Solid"], ["see-through", "See-through"]].forEach(([value, label]) =>
      look.append(choice("radio", "set-window_mode", value, label, mode === value, (input) => {
        if (input.checked) setSeeThrough(value === "see-through");
      })));
    const range = options.window_opacity || { min: 20, max: 100 };
    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = String(range.min);
    slider.max = String(range.max);
    slider.step = "5";
    slider.value = $("opacity").value;
    slider.setAttribute("aria-label", "See-through opacity");
    slider.addEventListener("input", () => {
      store(STORE_OPACITY, String(applyOpacity(slider.value)));
    });
    slider.addEventListener("change", persistLook);
    look.append(slider, el("p", "hint", "Opacity applies in See-through mode (⌘T toggles)."));
    out.push(look);

    const session = setting("Session log", "session_log");
    toggleRow(session, "session_log", "Save each call locally for review (transcript, cards)",
      values.session_log);
    if (now.session_log != null) {
      session.append(el("p", "hint", "This call: " + (now.session_log ? "on" : "off")));
    }
    out.push(session);

    $("home-sections").replaceChildren(...out);
  }

  // ---------- home (keys) ----------

  function keySource(key) {
    if (key.source === "env") return "Set by environment variable " + key.name + " (Keychain value unused)";
    if (key.source === "keychain") return "Set (Keychain)";
    return "Not set";
  }

  function keyRow(key, available) {
    const row = el("div", "key-row");
    const head = el("div", "key-head");
    head.append(el("span", "key-label", key.label), el("span", "key-state" + (key.set ? " set" : ""),
      keySource(key)));
    row.append(head);
    if (!available) return row;
    const form = el("form", "key-form");
    const input = document.createElement("input");
    input.type = "password";
    input.autocomplete = "off";
    input.spellcheck = false;
    input.placeholder = key.in_keychain ? "Replace key" : "Paste key";
    input.setAttribute("aria-label", key.label + " key");
    const save = el("button", "text-btn", "Save");
    save.type = "submit";
    form.append(input, save);
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const value = input.value;
      input.value = ""; // never kept on the page
      if (value) send({ type: "key_set", name: key.name, value: value });
    });
    if (key.in_keychain) {
      const clear = el("button", "text-btn", "Clear");
      clear.type = "button";
      clear.addEventListener("click", () => send({ type: "key_clear", name: key.name }));
      form.append(clear);
    }
    row.append(form);
    return row;
  }

  function renderKeys(message) {
    if (!message || !Array.isArray(message.keys)) return;
    keysError = clean(message.error || "");
    const box = el("section", "setting");
    const head = el("div", "setting-head");
    head.append(el("h3", null, "Keys"), el("span", "applies", APPLIES_LABEL.next_call));
    box.append(head);
    if (keysError) box.append(el("p", "home-error", keysError));
    message.keys.forEach((key) => box.append(keyRow(key, message.available === true)));
    box.append(el("p", "hint", message.available
      ? "Stored in your macOS login Keychain. A key saved now is used from the next Start. " +
        "Environment variables win over the Keychain."
      : "Keychain not available on this system: set the environment variables instead."));
    $("home-keys").replaceChildren(box);
    $("home-keys").hidden = false;
  }

  // ---------- home (knowledge) ----------

  let uploading = false;

  function kib(bytes) {
    const n = Number(bytes) || 0;
    return n >= 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1024)) + " KB";
  }

  function knowledgeSection(title) {
    const box = el("section", "setting");
    const head = el("div", "setting-head");
    head.append(el("h3", null, title), el("span", "applies", APPLIES_LABEL.next_call));
    box.append(head);
    return box;
  }

  function removeRow(label, sub, onRemove) {
    const li = el("li");
    const name = el("span", "kn-name", label);
    if (sub) name.append(el("span", "host", sub));
    const remove = el("button", "text-btn", "Remove");
    remove.type = "button";
    remove.addEventListener("click", () => { remove.disabled = true; onRemove(); });
    li.append(name, remove);
    return li;
  }

  function toBase64(bytes) {
    let binary = "";
    for (let i = 0; i < bytes.length; i += 8192) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    }
    return btoa(binary);
  }

  // One upload at a time: numbered base64 chunks; Python checks name, size and content.
  async function upload(file, chunkBytes, maxBytes) {
    if (uploading || !file) return;
    if (file.size > maxBytes) { knowledgeNotice("", "The file is over " + kib(maxBytes) + "."); return; }
    uploading = true;
    knowledgeNotice("Uploading " + file.name + "…", "");
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const id = Math.random().toString(36).slice(2, 12) || "u";
      const step = Math.max(1024, Number(chunkBytes) || 196608);
      let seq = 0;
      for (let at = 0; at < bytes.length || seq === 0; at += step) {
        const part = bytes.subarray(at, Math.min(at + step, bytes.length));
        const msg = { type: "upload_chunk", upload: id, seq: seq, data: toBase64(part),
          last: at + step >= bytes.length };
        if (seq === 0) { msg.name = file.name; msg.size = bytes.length; }
        send(msg);
        seq += 1;
        if (msg.last) break;
      }
    } catch (e) {
      knowledgeNotice("", "Could not read the file.");
    } finally {
      uploading = false;
    }
  }

  function knowledgeNotice(notice, error) {
    const box = $("home-knowledge");
    let line = box.querySelector(".kn-status");
    if (!line) return;
    line.className = "kn-status " + (error ? "home-error" : "kn-notice");
    line.textContent = clean(error || notice);
    line.hidden = !(error || notice);
  }

  function renderKnowledge(message) {
    if (!message || message.unavailable) {
      if (message && message.error) knowledgeNotice("", message.error);
      return;
    }
    const out = [];
    const status = el("p", "kn-status", "");
    status.hidden = true;
    out.push(status);

    const docs = (message.docs && typeof message.docs === "object") ? message.docs : {};
    const docsBox = knowledgeSection("Public docs");
    if (docs.error) docsBox.append(el("p", "home-error", docs.error));
    if (docs.pages != null) {
      docsBox.append(el("p", "hint", Number(docs.pages) + " docs pages, " + Number(docs.cached) +
        " cached · cache " + clean(docs.version) + (docs.date ? " from " + clean(docs.date) : "")));
    }
    if (docs.running) docsBox.append(el("p", "hint", "Checking for changed pages…"));
    if (docs.checked) {
      const changed = docs.changed == null ? "" : Number(docs.changed) === 0
        ? " · no pages changed"
        : " · " + Number(docs.changed) + (Number(docs.changed) === 1 ? " page" : " pages") + " changed";
      docsBox.append(el("p", "hint", "Last checked " + clean(docs.checked) + changed +
        (docs.docs_from ? " · docs from " + clean(docs.docs_from) : "")));
    } else {
      docsBox.append(el("p", "hint", "Not checked yet"));
    }
    if (docs.check_error && !docs.running) {
      docsBox.append(el("p", "home-error", "Last check failed: " + defangText(docs.check_error)));
    }
    if (docs.last) {
      docsBox.append(el("p", "hint", "Last result: " + defangText(docs.last) +
        (docs.last_at ? " (" + clean(docs.last_at) + ")" : "")));
    }
    const docsActions = el("div", "kn-actions");
    const refresh = el("button", "text-btn", docs.running ? "Checking…" : "Refresh docs");
    refresh.type = "button";
    refresh.disabled = Boolean(docs.running);
    refresh.addEventListener("click", () => { refresh.disabled = true; send({ type: "docs_refresh" }); });
    docsActions.append(refresh);
    docsBox.append(docsActions, el("p", "hint",
      "Runs in the background; a running call keeps its docs. The docs are also checked at " +
      "every app launch, and at each Start (skipped if the last full check is under an hour old)."));
    out.push(docsBox);

    // Internal FAQ (T66): status of faq.json and "Sync FAQ now" (Python reads Notion with the
    // read-only token; the page only ever sees status lines, never the token or FAQ rows).
    const faq = (message.faq && typeof message.faq === "object") ? message.faq : {};
    if (faq.available || faq.version || faq.faq_error || faq.error) {
      const faqBox = knowledgeSection("Internal FAQ" + (faq.package ? " (" + clean(faq.package) + ")" : ""));
      if (faq.error) faqBox.append(el("p", "home-error", defangText(faq.error)));
      if (faq.version) {
        faqBox.append(el("p", "hint", "Version " + clean(faq.version) + " · " + Number(faq.row_count) +
          " rows · synced " + clean(faq.synced_at) + " (" + clean(faq.age) + ")"));
      } else if (faq.faq_error) {
        faqBox.append(el("p", "hint", "FAQ unavailable (" + clean(faq.faq_error) + "): docs only."));
      }
      if (faq.warning) faqBox.append(el("p", "hint override", faq.warning));
      if (faq.last) {
        faqBox.append(el("p", faq.last_ok ? "hint" : "home-error", "Last sync: " + defangText(faq.last) +
          (faq.last_at ? " (" + clean(faq.last_at) + ")" : "")));
      }
      if (faq.available) {
        const faqActions = el("div", "kn-actions");
        const sync = el("button", "text-btn", faq.running ? "Syncing…" : "Sync FAQ now");
        sync.type = "button";
        sync.disabled = Boolean(faq.running || faq.disabled);
        sync.addEventListener("click", () => { sync.disabled = true; send({ type: "faq_sync" }); });
        faqActions.append(sync);
        faqBox.append(faqActions);
        if (faq.disabled) faqBox.append(el("p", "hint override", faq.disabled));
        faqBox.append(el("p", "hint",
          "Reads Verified rows from Notion with your read-only Notion token, in the background. " +
          "Knowledge only: cards never link the FAQ."));
      }
      out.push(faqBox);
    }

    const limits = message.limits || {};
    const filesBox = knowledgeSection("Your files" + (message.package ? " (" + clean(message.package) + ")" : ""));
    if (message.package_error) filesBox.append(el("p", "home-error", message.package_error));
    const files = el("ul", "kn-list");
    (message.files || []).forEach((f) => files.append(removeRow(f.shown, kib(f.bytes),
      () => send({ type: "file_remove", name: f.name }))));
    if (files.childElementCount) filesBox.append(files);
    else filesBox.append(el("p", "hint", "No files yet."));
    const input = document.createElement("input");
    input.type = "file";
    input.className = "kn-file";
    input.accept = message.pdf_available ? ".pdf,.md,.markdown,.txt" : ".md,.markdown,.txt";
    input.setAttribute("aria-label", "Add a file");
    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      input.value = "";
      upload(file, message.chunk_bytes, Number(limits.max_upload_bytes) || 10485760);
    });
    const fileActions = el("div", "kn-actions");
    fileActions.append(input);
    filesBox.append(fileActions);
    if (message.pdf_message) filesBox.append(el("p", "hint override", message.pdf_message));
    filesBox.append(el("p", "hint", "PDF, Markdown or text, up to " +
      kib(limits.max_upload_bytes || 10485760) + ". Knowledge only: cards never link these files; " +
      "links inside them are hidden."));
    out.push(filesBox);

    const urlsBox = knowledgeSection("Approved URLs you added");
    const urls = el("ul", "kn-list");
    (message.urls || []).forEach((u) => urls.append(removeRow(u.title, u.url,
      () => send({ type: "url_remove", url: u.url }))));
    if (urls.childElementCount) urlsBox.append(urls);
    else urlsBox.append(el("p", "hint", "None yet."));
    const form = el("form", "kn-form");
    // A re-render (e.g. a docs status update) keeps what is being typed, unless just sent.
    const typed = message.notice ? null : $("home-knowledge").querySelector("form");
    const url = document.createElement("input");
    url.type = "url";
    url.placeholder = "Page URL on " + ((limits.hosts || [])[1] ? clean(limits.hosts[1]) : "deepgram.com");
    url.setAttribute("aria-label", "Page URL");
    const title = document.createElement("input");
    title.type = "text";
    title.placeholder = "Title (optional)";
    title.setAttribute("aria-label", "Page title");
    const add = el("button", "text-btn", "Add URL");
    add.type = "submit";
    if (typed) {
      url.value = typed.querySelector('input[type="url"]').value;
      title.value = typed.querySelector('input[type="text"]').value;
    }
    form.append(url, title, add);
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (!url.value.trim()) return;
      add.disabled = true;
      knowledgeNotice("Checking the page…", "");
      send({ type: "url_add", url: url.value.trim(), title: title.value.trim() || null });
    });
    urlsBox.append(form, el("p", "hint", "Only https pages on " +
      (limits.hosts || []).map(clean).join(", ") + ". The page is fetched once to check it."));
    out.push(urlsBox);

    $("home-knowledge").replaceChildren(...out);
    $("home-knowledge").hidden = false;
    knowledgeNotice(message.notice || "", message.error || "");
  }

  // ---------- home (recent sessions) ----------

  let viewing = ""; // the session file shown below the list ("" = none)
  let showDrafts = false; // drafts are asked for again only after "Show drafts"
  let showStatus = false;
  let confirmDelete = ""; // the file whose Delete was pressed once

  function sessionsNotice(notice, error) {
    const line = $("home-sessions").querySelector(".sv-status-line");
    if (!line) return;
    line.className = "sv-status-line " + (error ? "home-error" : "kn-notice");
    line.textContent = clean(error || notice);
    line.hidden = !(error || notice);
  }

  function plural(n, word) {
    const count = Number(n) || 0;
    return count + " " + word + (count === 1 ? "" : "s");
  }

  function sessionSummary(s) {
    return [s.duration, plural(s.cards, "card"), plural(s.redirects, "redirect"),
      plural(s.customer_turns, "customer turn"), s.package].filter(Boolean).map(clean).join(" · ");
  }

  function sessionRow(s) {
    const li = el("li");
    const open = el("button", "sv-open");
    open.type = "button";
    open.append(el("span", "sv-when", s.started_local || s.name));
    open.append(el("span", "host", s.unreadable ? "can't read this file" : sessionSummary(s)));
    open.dataset.name = clean(s.name);
    open.setAttribute("aria-pressed", String(viewing === s.name));
    open.addEventListener("click", () => {
      viewing = clean(s.name);
      showDrafts = false; // every newly opened session starts without drafts
      send({ type: "session_get", name: s.name, drafts: false });
    });
    const remove = el("button", "text-btn", confirmDelete === s.name ? "Delete for good?" : "Delete");
    remove.type = "button";
    remove.addEventListener("click", () => {
      if (confirmDelete !== s.name) {
        confirmDelete = s.name;
        remove.textContent = "Delete for good?";
        return;
      }
      confirmDelete = "";
      remove.disabled = true;
      if (viewing === s.name) closeSession();
      send({ type: "session_delete", name: s.name });
    });
    li.append(open, remove);
    return li;
  }

  function renderSessions(message) {
    if (!message) return;
    const box = $("home-sessions");
    const listBox = el("section", "setting");
    const head = el("div", "setting-head");
    head.append(el("h3", null, "Recent sessions"), el("span", "applies", "local only"));
    listBox.append(head);
    const status = el("p", "sv-status-line", "");
    status.hidden = true;
    listBox.append(status);
    const actions = el("div", "kn-actions");
    const refresh = el("button", "text-btn", "Refresh");
    refresh.type = "button";
    refresh.addEventListener("click", () => send({ type: "sessions_list" }));
    const folder = el("button", "text-btn", "Open folder");
    folder.type = "button";
    folder.title = message.open_folder ? "Show the session logs in Finder" : "macOS only";
    folder.addEventListener("click", () => send({ type: "sessions_open_folder" }));
    actions.append(refresh, folder);
    const sessions = Array.isArray(message.sessions) ? message.sessions : [];
    const list = el("ul", "kn-list sv-list");
    sessions.forEach((s) => { if (s && typeof s === "object") list.append(sessionRow(s)); });
    if (list.childElementCount) listBox.append(list);
    else listBox.append(el("p", "hint", "No session logs yet. Turn on Session log in " +
      "Settings; each call is then saved on this Mac for 30 days."));
    if (Number(message.more) > 0) {
      listBox.append(el("p", "hint", Number(message.more) + " older not listed (Open folder)."));
    }
    listBox.append(actions);
    if (message.folder) listBox.append(el("p", "hint", "Folder: " + clean(message.folder)));
    const view = box.querySelector(".sv-view") || el("section", "setting sv-view");
    if (!viewing) view.hidden = true;
    box.replaceChildren(listBox, view);
    box.hidden = false;
    sessionsNotice(message.notice || "", message.error || "");
  }

  function closeSession() {
    viewing = "";
    showDrafts = false;
    const view = $("home-sessions").querySelector(".sv-view");
    if (view) { view.replaceChildren(); view.hidden = true; }
    $("home-sessions").querySelectorAll(".sv-open").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }

  function checkbox(label, checked, onChange) {
    const wrap = el("label", "choice");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = checked;
    input.addEventListener("change", () => onChange(input.checked));
    wrap.append(input, el("span", null, label));
    return wrap;
  }

  function sessionLink(link) {
    if (link.approved === true) {
      // On the current allowlist (checked in Python); Python checks again before opening.
      const button = el("button", "link");
      button.type = "button";
      button.append($("icon-link").content.cloneNode(true), el("span", "title", link.title));
      button.append(el("span", "host", host(link.url)));
      button.title = clean(link.url);
      button.addEventListener("click", () => send({ type: "open", url: link.url }));
      return button;
    }
    // Not on the allowlist now: plain text (Python already defanged the URL).
    return el("p", "sv-plain", clean(link.title) + " — " + clean(link.url) + " (not approved now)");
  }

  function draftPanel(draft) {
    const box = el("section", "debug");
    box.append(el("h3", "label", "DRAFT — not approved"));
    box.append(debugLine("Draft", draft.say || "(none)"));
    if (draft.quote) box.append(debugLine("Quote", draft.quote));
    if ((draft.links || []).length) {
      const list = el("ul");
      draft.links.forEach((link) => {
        // Plain text, never a link; Python defanged rejected URLs.
        const li = el("li", null, clean(link.title) + " — " + clean(link.url));
        if (link.rejected) li.append(el("span", "rejected", "REJECTED"));
        list.append(li);
      });
      box.append(list);
    }
    (draft.guard_reasons || []).forEach((reason) => box.append(debugLine("Guard", reason)));
    if (draft.reason) box.append(debugLine("Reason", draft.reason));
    if (draft.confidence) box.append(debugLine("Draft confidence", draft.confidence));
    return box;
  }

  function sessionCard(entry) {
    const li = el("li", "sv-entry");
    li.append(el("span", "sv-at", entry.at));
    const box = el("section", entry.card === "no_answer" ? "card no-answer" : "card");
    if (!entry.card) box.classList.add("sv-nocard");
    box.append(questionLine(entry.question));
    if (entry.card === "answer") {
      if (entry.say) {
        const p = el("p", "say");
        p.append(chip(entry.say));
        box.append(p);
      }
      const links = el("div", "links");
      (entry.links || []).slice(0, 3).forEach((link) => links.append(sessionLink(link)));
      if (links.childElementCount) box.append(links);
    } else if (entry.card === "no_answer") {
      const p = el("p", "redirect");
      p.append(chip("No approved answer — ask: " + clean(entry.ask) +
        (entry.reason ? " (" + clean(entry.reason) + ")" : "")));
      box.append(p);
    } else {
      box.append(el("p", "hint", "No card"));
    }
    const facts = el("div", "sv-facts");
    if (entry.outcome) facts.append(el("p", null, "Outcome: " + clean(entry.outcome)));
    if (entry.score != null && entry.outcome) {
      facts.append(el("p", null, "score " + clean(entry.score) + " / threshold " +
        clean(entry.threshold) + " · critic passes: " + clean(entry.critic_passes)));
    }
    if ((entry.failed_checks || []).length) {
      facts.append(el("p", null, "Failed checks: " + entry.failed_checks.map(clean).join(", ")));
    }
    if (entry.timings) facts.append(el("p", "timings", entry.timings));
    if (facts.childElementCount) box.append(facts);
    const meta = el("div", "meta");
    if (entry.confidence) meta.append(el("span", "confidence", entry.confidence));
    if (entry.latency) meta.append(el("span", null, entry.latency));
    if (entry.cached === true) meta.append(el("span", "cached", "cached"));
    if (meta.childElementCount) box.append(meta);
    li.append(box);
    if (entry.draft && typeof entry.draft === "object") li.append(draftPanel(entry.draft));
    return li;
  }

  function sessionEntry(entry) {
    if (entry.kind === "transcript") {
      const li = el("li", "sv-entry sv-turn " + (entry.speaker === "customer" ? "customer" : "rep"));
      li.append(el("span", "sv-at", entry.at));
      li.append(el("span", "who", entry.speaker === "customer" ? "Customer" : "You"));
      li.append(document.createTextNode(clean(entry.text)));
      return li;
    }
    if (entry.kind === "status") {
      const error = entry.state === "error";
      const li = el("li", "sv-entry sv-statusline" + (error ? " error" : ""));
      li.append(el("span", "sv-at", entry.at));
      li.append(el("span", "who", error ? "Error" : "Status"));
      li.append(document.createTextNode(clean(entry.message)));
      return li;
    }
    if (entry.kind === "card") return sessionCard(entry);
    return null;
  }

  function renderSession(message) {
    const box = $("home-sessions");
    const view = box.querySelector(".sv-view");
    if (!view || !message) return;
    // Only the reply to what is asked for now: the session being viewed, with drafts exactly
    // as the checkbox says (a late drafts reply must never show drafts after unticking).
    if (!viewing || clean(message.name) !== viewing) return;
    if (Boolean(message.drafts) !== showDrafts) return;
    if (message.error) {
      view.replaceChildren(el("p", "home-error", message.error));
      view.hidden = false;
      return;
    }
    const summary = message.summary || {};
    const head = el("div", "setting-head");
    head.append(el("h3", null, clean(summary.started_local || message.name)));
    const close = el("button", "text-btn", "Close");
    close.type = "button";
    close.addEventListener("click", closeSession);
    head.append(close);
    const out = [head, el("p", "hint", sessionSummary(summary))];
    (message.header || []).forEach((line) => out.push(el("p", "hint", line)));
    const toggles = el("div", "kn-actions");
    toggles.append(checkbox("Show drafts (not approved)", showDrafts, (on) => {
      showDrafts = on;
      send({ type: "session_get", name: viewing, drafts: on });
    }));
    toggles.append(checkbox("Show status lines", showStatus, (on) => {
      showStatus = on;
      view.classList.toggle("sv-show-status", on);
    }));
    out.push(toggles);
    if (message.drafts) {
      out.push(el("p", "hint override",
        "Drafts were NOT approved: never read them to a customer. Links in drafts are text only."));
    }
    if (message.truncated) out.push(el("p", "hint override", "Long session: only the first part is shown."));
    if (Number(message.skipped) > 0) {
      out.push(el("p", "hint", Number(message.skipped) + " unreadable line(s) skipped."));
    }
    if (Number(message.bad_entries) > 0) {
      out.push(el("p", "hint", Number(message.bad_entries) + " malformed entry(ies) skipped."));
    }
    const list = el("ol", "sv-timeline");
    (message.entries || []).forEach((entry) => {
      if (!entry || typeof entry !== "object") return;
      const node = sessionEntry(entry);
      if (node) list.append(node);
    });
    if (list.childElementCount) out.push(list);
    else out.push(el("p", "hint", "Nothing in this session yet."));
    view.replaceChildren(...out);
    view.classList.toggle("sv-show-status", showStatus);
    view.hidden = false;
    box.querySelectorAll(".sv-open").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.name === viewing)));
  }

  function toggle(buttonId, apply) {
    const button = $(buttonId);
    const on = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", String(on));
    apply(on);
  }

  function init() {
    if (inWindow) document.documentElement.classList.add("window");
    // The browser page gets a close button once the server offers the start screen (closing
    // the tab doesn't stop the app); the window always has one.
    $("btn-close").hidden = !inWindow;
    $("btn-start").addEventListener("click", () => {
      $("btn-start").disabled = true; // until the server's next "app" message
      send({ type: "start" });
    });
    $("btn-stop").addEventListener("click", () => {
      $("btn-stop").disabled = true;
      send({ type: "stop" });
    });
    setSeeThrough(initialMode() === "see-through", false);
    $("btn-see-through").addEventListener("click", () =>
      setSeeThrough(!document.body.classList.contains("see-through")));
    $("opacity").addEventListener("input", (e) => store(STORE_OPACITY, applyOpacity(e.target.value)));
    $("opacity").addEventListener("change", persistLook);
    $("btn-home").addEventListener("click", () =>
      setHome(!document.body.classList.contains("home-open")));
    $("btn-home-done").addEventListener("click", () => setHome(false));
    $("btn-transcript").addEventListener("click", () =>
      toggle("btn-transcript", (on) => { $("transcript").hidden = !on; }));
    $("btn-collapse").addEventListener("click", () =>
      toggle("btn-collapse", (on) => {
        document.body.classList.toggle("collapsed", on);
        if (inWindow) send({ type: "collapse", collapsed: on });
      }));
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
