# live-answer-assist

A copilot for the Deepgram rep during live customer calls, private in the sense that only the
rep sees it: nothing joins the call and the customer never sees the cards.

live-answer-assist listens to the call on your Mac and transcribes it in real time with Deepgram
streaming. When the customer asks a question or asks for something ("can you send me the docs
for that?"), it shows **you** a short card within a few seconds:

- **ANSWER:** a short, plain-language answer (usually one sentence), and/or
- up to 3 **links** from the approved source list.

Only the rep sees the cards. **It is not a meeting bot.** Nothing joins the call and the customer
sees nothing. It works with any meeting app (Zoom, Google Meet, Teams, a browser call) because it
captures audio on your Mac instead of integrating with each platform.

Cards never promise pricing, discounts, roadmap or dates, or SLAs. Answers and links come only from
approved sources (`sources.csv`, `customer_safe=yes`). If the customer asked a real question but no
card passes the safety checks, you get a **"No approved answer — ask: <team>"** card instead, with
no draft text and no links (see [No approved answer](#no-approved-answer-redirect-cards)). Small
talk gets nothing.

---

## How it works

Your microphone is the **rep** channel and system audio (what you hear from the meeting app) is the
**customer** channel. Because the two speakers are on separate channels, the tool always knows who
is talking without guessing.

```
 Capture ──audio──▶ Engine[ STT adapter ──TranscriptEvent──▶ Core ] ──CardEvent──▶ Display
 (mic = rep,        (Deepgram streaming,             (detect → writer → code checks
  system = customer) multichannel)                     → critic → card)
```

1. **Capture** interleaves the two inputs into one stereo stream: channel 0 = rep (mic), channel 1 =
   customer (system audio via BlackHole). In replay mode it reads a WAV file instead.
2. **STT adapter** sends the stereo audio over one Deepgram live connection
   (`multichannel=true`, `channels=2`, `interim_results`, `endpointing=300`,
   `utterance_end_ms=1000`, `vad_events`) and emits speaker-labeled `TranscriptEvent`s. When a
   speaker finishes a turn, it emits one event with the full utterance (`utterance_end=true`).
3. **Core** keeps a rolling window of recent turns from both speakers (so "it" and "that" can be
   resolved). On each finished **customer** utterance it runs:
   - the **writer** (one LLM call). It answers `NO_CARD` for small talk and statements that need no
     answer.
   - **code checks**: every URL must be on the allowlist, and the commitment guard drops answers that
     promise pricing, roadmap or SLAs.
   - the **critic** (one LLM call, single pass, no revision loop).
   - a `CardEvent` if everything passes; a "No approved answer — ask: <team>" redirect card if the
     writer saw a real question but the card failed; otherwise nothing.
4. **Display** prints the card in the terminal, or shows it in the floating card window or a
   browser page (`--ui`, see [Card window](#card-window---ui-window)).

Docs pages are fetched once at **startup** (as Markdown, cached on disk) and split into small
heading-based chunks in a local search index. For each customer question, a fast keyword search
(BM25, no LLM, a few milliseconds) picks the most relevant chunks, and only those go to the writer
and critic. While the customer is still talking, the search already runs on the partial
transcript, and the call's recent topic (e.g. text-to-speech) is carried over, so a short
follow-up like "what's the limit on that?" finds the page for the current topic. The writer and
critic also get a compact table of contents of every approved page (title, one-line description,
URL), so a docs request can be answered with the right link even when the search misses that page;
answer facts still come only from the retrieved chunks. Each card costs exactly one writer call and
one critic call. The static prompts and the table of contents use prompt caching, warmed up at
startup (see Prompt caching and warm-up). The target is a
card within about 3 seconds of the customer finishing a question.
A customer turn that ends without punctuation waits ~1 s for a continuation; consecutive customer
fragments merge into one question, and short rep acknowledgements ("mm-hm", "sure") don't split them.

---

## Requirements and install

- macOS (live capture uses BlackHole for system audio; replay mode works anywhere)
- Python 3.12
- A Deepgram API key and an Anthropic API key

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/pip install -e '.[ui]'    # optional: the floating card window (--ui window, pywebview)
.venv/bin/pip install -e '.[semantic]'  # recommended: semantic docs search (fastembed; on when installed)
```

Always run the tool and tests through `.venv/bin/...` (for example `.venv/bin/live-answer-assist`,
`.venv/bin/python -m pytest`), not a system `python3`/`pip`.

### API keys

Set both keys in your shell, or save them once in **Settings → Keys** (see
[Keys](#keys-settings--keys) below). There is no `.env` file support, by design.

```sh
export DEEPGRAM_API_KEY=your-deepgram-key
export ANTHROPIC_API_KEY=your-anthropic-key
```

Each key is read from its environment variable first, then from the macOS Keychain. If a key is
in neither, the terminal UI stops with an error that names it (exit code 2). With `--ui window` /
`--ui browser` the app still opens on its [start screen](#start-screen): Start is disabled and the
screen says which key is missing and to add it in Settings (the gear in the header) → Keys;
once it is saved, press Start
(no restart needed: keys are read again at every Start). Keys are passed to the Deepgram and
Anthropic clients directly and are never printed or logged.

#### Keys (Settings → Keys)

The Home view (gear) has a **Keys** section with fields for the Anthropic, Deepgram and Notion
keys (`ANTHROPIC_API_KEY`, `DEEPGRAM_API_KEY`, `NOTION_TOKEN`; the Notion token is only used
by **Sync FAQ now**, see [FAQ sync from the app](#faq-sync-from-the-app)). Paste a key and press
Save:

- It is stored in your **macOS login Keychain** as a generic password (service
  `live-answer-assist`, account = the key name), using the `security` tool that ships with macOS.
  You can see or delete it in Keychain Access.
- The fields are **write-only**: the field clears as soon as you press Save, and the page only
  ever shows **set / not set** and where the key comes from. A key value is never sent back to
  the page, logged, written to `settings.json`, the session log, or an error message.
- **Environment variables win.** If `ANTHROPIC_API_KEY` is exported, the section says "Set by
  environment variable … (Keychain value unused)".
- A key saved during a call is used from the **next Start** (keys are fixed while a call runs and
  read again, env first, then Keychain, every time you press Start; in the terminal UI, at the
  next app start).
- **Clear** removes a key from the Keychain.
- The server checks the key name (one of the three above) and its shape (not empty, at most 512
  characters, no spaces or control characters) before storing it.
- How the value reaches the Keychain: `security add-generic-password -w KEY` would put the key on
  a command line, which any local user can read with `ps`. Instead the app runs `security -i`
  and writes the `add-generic-password … -X <hex>` command to its standard input, so the key is
  never on any process's command line. It then reads the key back to confirm the write. Reading
  a key for a call uses `security find-generic-password -w`, whose output goes through a pipe.
  Showing **set / not set** runs `security find-generic-password` *without* `-w` (exit status 0
  = set, 44 = not set), so the value is never read just to show a status.
- macOS may ask once whether `security` may use the Keychain item; allow it.
- Not on macOS (or no `security` tool): the section says the Keychain is not available, and the
  app works with environment variables as before.

**Privacy (model training).** Every Deepgram streaming request is sent with `mip_opt_out=true`
(always on, no flag), so call audio is excluded from Deepgram's Model Improvement Program. Deepgram's
docs note that opting out may affect pricing: <https://dpgr.am/deepgram-mip>. Inputs sent to the
Anthropic API aren't used for model training by default under Anthropic's commercial terms. The
semantic search embedding model runs locally; questions never leave your Mac for embedding.

Optional:

| Variable | Default | Purpose |
|---|---|---|
| `WRITER_MODEL` | `claude-haiku-5-5` | Model that writes the card |
| `CRITIC_MODEL` | `claude-haiku-5-5` | Model that reviews the card |
| `WRITER_EFFORT` | `low` | Writer effort: `low`, `medium` or `high` |
| `CRITIC_EFFORT` | `low` | Critic effort: `low`, `medium` or `high` |
| `MIN_CRITIC_SCORE` | `8` | Critic score a card needs, 1-10 (see [Debug mode](#debug-mode---debug)) |

Writer and critic calls run with extended thinking disabled and effort `low` to stay within the
~3 s latency budget. These variables override the same settings in a [profile](#profiles).

---

## Mac system-audio setup (BlackHole)

macOS doesn't let apps record other apps' audio directly. The tool needs a copy of what the meeting
app plays (the customer's voice) on a separate input device. BlackHole is a free virtual loopback
device that provides one.

### 1. Install BlackHole 2ch

```sh
brew install blackhole-2ch
```

Or use the installer from <https://existential.audio/blackhole/>. If "BlackHole 2ch" doesn't show
up in your audio devices afterwards, log out and back in (or reboot).

### 2. Create a Multi-Output Device

You still need to hear the customer, so send meeting audio to your headphones **and** to BlackHole:

1. Open **Audio MIDI Setup** (Applications → Utilities).
2. Click **+** at the bottom left → **Create Multi-Output Device**.
3. Tick your headphones/speakers **and** **BlackHole 2ch**.
4. Set your headphones/speakers as the **Primary Device** (top of the list / "Primary Device" menu).
5. Tick **Drift Correction** for **BlackHole 2ch** (not for the primary device).
6. Optional: rename it, for example "Call + BlackHole".

### 3. Sample rate

In Audio MIDI Setup, select **BlackHole 2ch** and set its format to **48,000 Hz**. Set the
Multi-Output Device to the same rate. The tool asks for 16 kHz audio and CoreAudio/PortAudio
resamples for you. If you see a device sample-rate error when starting `--live`, set the device to
48000 Hz (or 16000 Hz) in Audio MIDI Setup and try again.

### 4. Route the meeting app

- **Speaker/output** in the meeting app (Zoom, Meet, Teams): choose the **Multi-Output Device**.
  You can also pick it as the macOS output (System Settings → Sound → Output) if the app uses
  "Same as System". You keep hearing the customer, and BlackHole gets a copy.
- **Microphone/input** in the meeting app: keep your normal microphone. Don't pick BlackHole as the
  meeting microphone.

Note: macOS can't change the volume of a Multi-Output Device with the volume keys. Use the meeting
app's volume slider or your headphones.

### 5. Microphone permission

The first `--live` run asks for microphone access for your terminal app. If you denied it earlier,
enable it in **System Settings → Privacy & Security → Microphone** (for Terminal, iTerm, etc.) and
restart the terminal. Without it the mic channel records silence.

### 6. Verify

```sh
.venv/bin/live-answer-assist --list-devices
```

You should see your microphone and **BlackHole 2ch** listed as input devices. By default the tool
uses the system default input as the mic and the first device whose name contains "BlackHole" as
system audio. Override with `--mic-device` / `--system-device` (index or case-insensitive name
substring).

### Alternatives

- `--system-device` can point at another loopback input, for example `ZoomAudioDevice`. This is at
  your own risk; BlackHole is the tested setup.
- **Phone on speaker:** you can run with only the mic hearing both sides, but then both parties land
  on the rep channel. The customer channel stays empty, so **no cards appear**. Use a computer
  meeting app with BlackHole.

---

## Usage

```
live-answer-assist --replay call.wav | --live | --list-devices | --list-profiles | --list-packages
  --package NAME           knowledge package from packages/NAME/: a profile's settings plus
                           an internal FAQ on top of the docs (default: appeng; see Packages)
  --profile NAME           alias of --package (a profile with no package runs docs only)
  --sources PATH           approved sources CSV (default: the profile's sources)
  --notes-dir PATH         internal notes folder, knowledge only, never linked
                           (default: the profile's notes_dir, else off; see Internal notes)
  --audience appeng|sales  use prompts/audience_NAME.md (default: the profile's audience prompt)
  --brief FILE             rep's pre-call notes (UTF-8, max 20 lines / 2048 bytes): context
                           only, never a source of facts, never logged (see Pre-call brief)
  --brief-text TEXT        the same notes inline instead of a file
  --mic-device NAME|IDX    rep microphone (default: system default input)
  --system-device NAME|IDX customer/system audio (default: first "BlackHole" device)
  --mic-as-customer        solo test mode (--live only): mic is the customer channel
  --cache-dir PATH         docs page cache (default: ./.cache/sources)
  --refresh-sources        refetch every docs page instead of using the cache
  --no-auto-refresh        don't check the docs for changed pages in the background (at
                           launch and Start) (default: profile auto_refresh, else on)
  --fetch-deadline SECONDS stop fetching docs pages after this long at startup
                           (default: profile setting, else 60)
  --prompts-dir PATH       prompt files (default: the repo's prompts/)
  --semantic/--no-semantic hybrid docs search: keywords + a local embedding model (needs the
                           semantic extra; default: profile semantic, else on; without the
                           extra, keyword search only; see Semantic search)
  --stt nova|flux          speech-to-text engine (default: profile stt, else nova); flux is
                           opt-in, see Speech-to-text engine
  --model NAME             Deepgram model (default: nova-3, or flux-general-en with
                           --stt flux)
  --speculative/--no-speculative
                           experimental, needs --stt flux: start the card on Flux's early
                           end-of-turn signal (default: profile speculative, else off)
  --no-warmup              skip the startup writer + critic call that fills the prompt cache
  --cache-ttl 5m|1h        prompt cache lifetime (default: profile setting, else 5m)
  --ui terminal|window|browser
                           where cards appear (default: terminal); browser opens the card
                           page in your default browser (see Card page); window is the
                           floating card window (needs the ui extra). Window and browser open
                           on a start screen (see Start screen)
  --autostart              window/browser: skip the start screen, start the call right away
                           and exit when it ends on its own (for scripted runs)
  --debug/--no-debug       testing only: also show each draft (not approved) with its score;
                           --no-debug turns off a debug panel saved in Settings (default:
                           settings file, else off)
  --min-score N            critic score a card needs, 1-10 (default: env MIN_CRITIC_SCORE,
                           else profile min_score, else 8)
  --quote-check/--no-quote-check
                           answer cards must quote the retrieved docs text that supports
                           them; no matching quote -> "No approved answer" card (default:
                           profile quote_check, else off; the quote shows only in --debug).
                           Experimental and off by default: in the scorecard it lowered
                           correct answers (many correct drafts had no exact quote and
                           became redirects)
  --answer-cache/--no-answer-cache
                           reuse an approved answer card when the same self-contained
                           question comes in with the same inputs (default: profile
                           answer_cache, else on; see Answer cache)
  --no-redirect-log        don't log unanswered questions to ./.cache/redirects/ (see
                           Reviewing redirects)
  --session-log/--no-session-log
                           write the whole call (transcript, cards, drafts, critic results)
                           to ./.cache/sessions/<UTC time>.jsonl (default: profile
                           session_log, else off; see Session log)
  -v/--verbose             log per-card timings and pipeline decisions
  -vv                      also log raw writer/critic output (DEBUG)
```

You can also run `.venv/bin/python -m live_answer_assist ...`. In the terminal UI it starts listening
right away; start it manually before or during the call and stop it with Ctrl-C. The card window
and card page open on a [start screen](#start-screen) instead: press **Start** for each call and
**Stop** to end it.

### Live call

```sh
.venv/bin/live-answer-assist --live
.venv/bin/live-answer-assist --live --mic-device "MacBook Pro Microphone" --system-device "BlackHole"
.venv/bin/live-answer-assist --live --package sales -v
```

### Testing solo

To try it alone, without a customer or BlackHole, speak questions into your own mic:

```sh
.venv/bin/live-answer-assist --live --mic-as-customer
```

Your mic (the default input, or `--mic-device`) is sent as the customer channel and the rep channel is
silent, so every question you ask can produce a card. It can't be combined with `--system-device`
or `--replay`.

To test the window, redirect cards and drafts in one go (needs the `ui` extra):

```sh
.venv/bin/live-answer-assist --live --mic-as-customer --ui window --debug
```

Press **Start**, then ask a question the docs cover (a card), one they can't answer, such as "why is that limit what it
is?" (a "No approved answer — ask: <team>" card plus the DEBUG panel with the draft and its score),
and some small talk (nothing).

### Pre-call brief (`--brief`)

Before the call you can give the tool a few lines about the customer, so answers fit their
situation (e.g. streaming vs pre-recorded, cloud vs self-hosted):

```sh
cat > brief.txt <<'TXT'
Contact-center platform, ~5k hours/month
Evaluating Nova-3 streaming, interested in self-hosted
TXT
.venv/bin/live-answer-assist --live --brief brief.txt
.venv/bin/live-answer-assist --live --brief-text "Contact-center platform, evaluating Nova-3 streaming"
```

- **Context only.** The writer and critic see it under "Rep's pre-call notes (context only, not a
  source of facts about Deepgram)". It helps pick the relevant answer; it never counts as a source,
  so a card still needs the approved docs to back it.
- **Never searched, never linked.** The brief is not used for docs search or retrieval, and no URL
  in it ever becomes a card link (cards link only allowlisted docs pages).
- **Keep it short:** at most 20 lines and 2048 bytes (UTF-8 text). Control characters are dropped
  and each line is cut at 200 characters. A missing, empty, binary or too-long brief exits with
  code 2. `--brief` and `--brief-text` can't be combined.
- **Pasted emails are safe to use:** header-like line starts (`#`/`##` headings, `>` quote marks,
  `[Customer]`/`[Deepgram - Rep]`-style tags, `<tag>`s) are removed, and each line is passed as a
  plain list item, so nothing in the brief can pose as part of the conversation. This removes the
  text too, not just the marker: a line that is entirely in `<…>` (e.g. `<call notes>`) is dropped,
  and a leading `[…]` is dropped with its contents (`[Note] uses Nova-3` keeps only
  `uses Nova-3`), so write notes as plain text. The startup
  status line counts what changed, e.g. `pre-call brief: 5 line(s), 1 shortened, 2 header-like
  line(s) neutralized, context only`.
- **Never logged or shown:** it doesn't appear in cards, the DEBUG panel, the redirect log, status
  lines or `-v`/`-vv` logs (only "brief: N lines"). It is sent to the Anthropic API with each
  question, like the conversation itself.
- No customer secrets are needed: describe the use case, not credentials, contract terms or
  personal data.

### Speech-to-text engine (`--stt`)

`--stt nova` (default) is unchanged: one Deepgram Nova-3 streaming connection with
`multichannel=true` (ch0 = rep, ch1 = customer), endpointing and utterance-end detection.

`--stt flux` (opt-in, being measured) uses Deepgram Flux (`flux-general-en`, the listen v2 API),
which detects the end of a speaker's turn from what they say, not only from silence. Flux is
mono, so the app opens **one Flux connection per channel** (rep and customer; a mono replay WAV
is customer-only, as with Nova). `mip_opt_out=true` and the profile's keyterms are sent on both
connections. Flux's `EndOfTurn` becomes the final transcript the core acts on; because it is
already a semantic end of turn, the core doesn't hold an unpunctuated fragment waiting for more
(it still merges back-to-back customer turns). You can also set `stt = "flux"` in a profile's
`[settings]`; `--stt` wins. `--model` must fit the engine (a `flux-*` model only with
`--stt flux`).

**Speculative cards (`--speculative`, experimental, off by default).** With `--stt flux
--speculative` (or `speculative = true` in the profile's `[settings]`; the flag wins) the
writer and critic start on Flux's `EagerEndOfTurn` (the customer has probably finished) instead
of waiting for `EndOfTurn`. `TurnResumed`, a rep reply or a committed turn with different text
cancels that run (and its in-flight LLM calls). The card is only ever shown after Flux commits
the turn with the same text (compared ignoring case, spacing and end punctuation), so a
cancelled run never shows anything; guards, critic and threshold are unchanged, and a cancelled
run leaves no trace in the call's docs-search state. Cancelled runs cost extra LLM calls: a
status line at the end of the run counts them, with their token totals
(`speculative runs: started=… used=… wasted=…`). `--speculative` with Nova is a usage error
(Nova has no early signal); a profile's `speculative = true` is ignored with Nova.
Measured on three replayed test calls (T46, one run each): the eager signal came only about
0–300 ms before the end of turn, and card p50 did not improve, so this stays an opt-in
experiment. How early Flux sends `EagerEndOfTurn` is set per profile with
`flux_eager_eot_threshold` (0.3–0.9, default 0.5; no CLI flag): lower fires earlier but is
resumed (wasted) more often. Flux's own `eot_threshold` / `eot_timeout_ms` stay at Deepgram's
defaults.

To compare how fast each engine finalizes a customer turn on a recording (real Deepgram calls,
needs `DEEPGRAM_API_KEY`; not part of pytest):

```sh
.venv/bin/python scripts/stt_latency.py call.wav            # Nova and Flux, p50/p95
.venv/bin/python scripts/stt_latency.py call.wav --stt flux
```

It measures from the customer's last word end (word timings) to the final event; turns without
word timings are counted as "fallback" and left out of the percentiles.

### Replay a recording (no live call needed)

```sh
.venv/bin/live-answer-assist --replay call.wav
```

The file is streamed to Deepgram at **real-time speed**, so it behaves like a live call.

- **Stereo WAV:** channel 0 = rep, channel 1 = customer (the same layout as live capture).
- **Mono WAV:** treated as customer-only (the rep channel is silent).
- Format: **16-bit PCM** WAV. Any sample rate; it is passed to Deepgram as is.

### Where cards appear (`--ui`)

| `--ui` | What you get |
|---|---|
| `terminal` (default) | Cards printed in the terminal |
| `window` | A floating card window, always on top (needs `.venv/bin/pip install -e '.[ui]'`) |
| `browser` | The same card page in your default browser (no always-on-top, no see-through) |

`--ui window` without the `ui` extra stops right away (exit code 2) with the install command.
Status lines still print in the terminal in every mode.

### Card window (`--ui window`)

```sh
.venv/bin/live-answer-assist --live --ui window
```

A small dark window (about 380×560) opens at the top right of the screen and stays on top of the
meeting. It opens on the [start screen](#start-screen); press Start for the call. The newest card is on top and older ones are dimmed below it (the last 10 are kept);
"No approved answer — ask: <team>" cards are amber, and with `--debug` a dashed "DEBUG — draft,
not approved" panel sits under its card. The header has:

- a pulsing **listening** dot and the current status;
- a **Solid / See-through** toggle (also **⌘T**). See-through sets the panel background to
  about 35% opacity so the meeting stays visible behind it; card text stays readable. An
  opacity slider (20-100%) appears in see-through mode to adjust it. The choice is remembered
  for the next run;
- a **transcript** toggle: a collapsible live transcript (finals only, You / Customer), collapsed
  by default, for catching up;
- **collapse**: shrink the window to a small pill (click again to expand);
- **Stop** (during a call): ends the call and returns to the start screen (see below);
- the **gear**: the Home view (settings), also during a call;
- **close**: quits the app, stopping any call (same as Ctrl-C).

Drag the window by its header (the status area). Clicking a link opens it in your default
browser; only links that were on an approved card can be opened. Each card shows its latency and
confidence as small labels. When the replay finishes or `--live` capture ends, the window goes
back to the start screen and keeps the last call's cards readable (dimmed) below it until the
next Start.

### Start screen

`--ui window` and `--ui browser` open on a start screen instead of listening right away. It
shows what the next call will run with:

- the package and its FAQ age (with the 7-day warning), the docs check (see
  [Docs check at launch](#docs-check-at-launch)), and whether the knowledge is already loaded
  (a later Start reuses it);
- the keys, **set / not set** only (never a value);
- the audio: the replay file, or the selected mic → You and system device → Customer (or solo
  test mode);
- the model preset, strictness, debug panel and session log, plus any flag that overrides a
  saved setting this run.

There is no Settings button on the start screen: the **gear** in the header opens the Home view
(settings, keys, knowledge, recent sessions), on the start screen and during a call.

#### Docs check at launch

Every time the app is launched (`--ui window` or `--ui browser`), it checks the public docs for
changed pages in the background, whatever the age of the docs cache. It never blocks: the start
screen and Start stay usable. If you press Start while it runs, the call starts on the current
docs (`docs refresh still running; this call uses the current docs`) and the next Start picks up
the changed pages. The start screen's **Docs** line shows:

- `checking for changed pages…` while the check runs;
- `last checked 2026-11-30 09:12 · no pages changed · docs from 2026-11-23` once a check has
  finished: when it finished (also with no changed pages), how many docs pages it found changed,
  and the date the docs content last changed (left out until a check finds a changed page, if
  the cache was made by an older version that didn't record it);
- `docs cache from <date>, not checked yet` before the first finished check, or
  `docs not cached yet: fetched at Start`;
- under it, `last docs check failed: <reason>` if the last check failed or was incomplete (no
  page could be fetched, too many pages failed, or the 5-minute fetch budget ran out). The
  "last checked" date then stays the one from the last finished check.

The last check's time, changed-page count and "docs from" date are kept in the docs cache's
`manifest.json` (next to its version and date), so they survive restarts. The check at each
Start still runs too, but is skipped when the last finished check is under an hour old, so a
check that just ran at launch counts. Off with `--no-auto-refresh` or `auto_refresh = false`;
with `--refresh-sources` the first Start refetches every page instead. The terminal UI
(`--ui terminal`) with `--live` checks at every launch too, in the background once it is
listening (see [First run](#first-run) below). `--replay` runs keep the 7-day rule: they check
only when the docs cache is older than 7 days, so repeated replays (latency checks) don't refetch
every page each time.

Press **Start** to begin a call: capture, Deepgram, the engine and (if on) a new session log file
start. **Stop** (in the header) ends the call cleanly: capture, the Deepgram connection, the
engine's tasks and the session log are closed, and the start screen comes back. Press Start again
for the next call; the app keeps running. Closing the window (or the close button, or Ctrl-C)
stops everything and quits.

- **Every Start reads the settings file and the keys again** (env first, then Keychain), so a
  setting labelled *next Start* and a key saved in Settings → Keys apply from the next Start.
  Command-line flags still win, as always.
- **Start is disabled while a key is missing**, with a note pointing to Settings (gear) → Keys. Start
  can't be pressed twice, while a call is still stopping, and Stop does nothing when no call
  runs (checked in Python, not just in the page).
- **Errors end the call, not the app.** If a call fails (for example Deepgram refuses the
  connection), the call stops and the start screen shows a one-line error: our own messages as
  they are (missing key, no approved sources, bad settings), anything else by its type only
  (`SttError (details in the terminal)`); the full message goes to the terminal with any key
  value replaced by `***`.
- **Expensive startup is not repeated.** The approved sources, docs index (with FAQ, notes and
  extra sources) and semantic search are kept between calls and reused while nothing they
  depend on changed. They are loaded again at the next Start when any of these changed: the
  package (name or version), the FAQ file (path, modified time or size), `sources.csv` (path,
  modified time or size), the notes (any `.md` note edited, added, removed or renamed), the
  docs cache folder's *location* (`--cache-dir`), the extra sources list, semantic on/off or
  the fetch deadline. Pages changed inside the docs cache folder don't trigger a reload; the
  background docs refresh picks them up, and a refresh that finished during a call is kept for
  the next one. If semantic search is on but `fastembed` isn't installed, it says so once and
  stays off until the app restarts (not retried at every Start). The prompt-cache warm-up is skipped while
  the same prompt (models, prompts, teams) was warmed less than 4 minutes ago (55 with
  `--cache-ttl 1h`). Per-call state (search history, answer cache, redirect and session logs,
  capture, Deepgram) is always new. The per-card path is unchanged.
- **Pre-call brief:** a `--brief FILE` is read again at every Start, so edit the file between
  calls and call B never gets call A's customer context. The start screen shows
  `Brief: <file>, read again at each Start`. If the file is missing or invalid at Start, that
  call doesn't start and the start screen shows why. `--brief-text` can't change after launch:
  the start screen shows `brief from launch`, and it applies to every call of that run (use a
  file if calls need different briefs).
- With `--replay`, each Start replays the file again.

**`--autostart`** (scripted runs) skips the start screen: the call starts right away and the app
exits when it ends on its own (replay finished, capture ended) or fails. If you press Stop during
it, the app stays open on the start screen instead. In the terminal UI it changes nothing.

**Exit codes** (window and browser): 0 when you close the app, also with keys missing; 1 when the
last call ended with an error (or the app itself couldn't run); 2 for bad flags, as before.

> **Screen sharing: share a single window or tab, never the entire screen.** The window asks macOS
> to keep it out of screen captures (`NSWindow.sharingType = none`), but newer capture paths
> (for example ScreenCaptureKit-based sharing in some meeting apps) may ignore that. Before a
> customer call, start a test meeting, share the way you normally do and check by hand that the
> window doesn't show up for the other side.

### Card page (`--ui browser`)

```sh
.venv/bin/live-answer-assist --live --ui browser
```

Instead of printing cards in the terminal, this opens the same card page in your default browser
(the page URL is printed once). Use it when the window extra isn't installed. Everything above
works except always-on-top, see-through over other apps and shrinking the window to a pill,
including the start screen with Start / Stop. The page's close button (or Ctrl-C in the terminal)
quits the app; closing the tab doesn't.

Both modes use a small local server: it listens on `127.0.0.1` only, on a random port, and the
page URL carries a random per-run token, so only that page can read the cards. Don't share the
URL. The screen-sharing warning above applies to a browser tab too.

### Settings (Home view)

In the card window or card page, the **gear** in the header opens the Home view ("Back to cards"
returns). Each setting is labelled **applies now** or **next Start**:

| Setting | Choices | When |
|---|---|---|
| Model | Best answers (recommended) = `claude-sonnet-5-5` writer + critic; Cheapest / fastest = `claude-haiku-5-5` | next Start |
| Strictness | Strict = critic score ≥ 9, Balanced = ≥ 8 | next Start |
| Debug panel | on / off (same as `--debug` / `--no-debug`) | next Start |
| Package and audience | one of the packages in `packages/`; shows its routing teams | next Start |
| Window look | Solid / See-through + opacity (20-100%) | applies now |
| Session log | on / off (same as `--session-log`) | next Start |
| Keys | Anthropic, Deepgram, Notion keys, stored in the macOS Keychain (see [Keys](#keys-settings--keys)) | next Start |

"Next Start" means the next time you press Start on the [start screen](#start-screen): models,
threshold, debug, package, session log and keys are fixed while a call runs (the answer cache is
keyed on them, and drafts are only built when debug is on from the start) and read again at every
Start. (In the terminal UI, which has no Home view, saved settings apply at the next app start.)
The view also shows what the current call is running with and names any flag or env var that
overrides a saved choice this run. When nothing is saved for Model or Strictness, the option that
applies anyway (the package's own setting, else the built-in default) is marked **default**.

Settings are saved to `~/Library/Application Support/live-answer-assist/settings.json` (never in
the repo; file mode 0600, folder 0700; set `LIVE_ANSWER_ASSIST_SETTINGS` to use another path).
The file is versioned (`"v": 1`); unknown keys are ignored and an invalid value is ignored
with a warning, so a bad file never stops the app. Values are checked again in Python before
they are saved.

**Upgrading from the old name (dg-link-helper).** Re-run the install so the
`live-answer-assist` command exists: `.venv/bin/pip install -e '.[test]'` (add `,ui` and/or
`,semantic` inside the brackets if you use the window or semantic search, e.g.
`'.[test,ui,semantic]'`). Your data keeps working: the settings folder is moved to the new name
at startup (one status line; if it can't be moved, the old folder keeps being used), each
Keychain key is moved the first time it is read, and the old `DG_LINK_HELPER_SETTINGS` /
`DG_LINK_HELPER_KNOWLEDGE` env vars are still read (with a deprecation note at startup) until you
rename them to the `LIVE_ANSWER_ASSIST_*` names. If the folder had to be copied instead of moved
(the status line says "copied"), the old `~/Library/Application Support/dg-link-helper/` folder
is left in place; delete it by hand once the app works with the new one. A hidden
`.live-answer-assist-migrate-*` folder in `~/Library/Application Support/`, left by a crash
mid-copy, can be deleted too.

Precedence: **CLI flag > env var > settings file > profile/package > built-in default.** For
example `--min-score 7` or `MIN_CRITIC_SCORE` beat Strictness, `WRITER_MODEL` / `CRITIC_MODEL`
beat the model preset, `--package` beats the saved package, `--[no-]session-log` beats the saved
session log, `--debug` / `--no-debug` turn debug on / off whatever is saved (with debug on from
the settings file, the debug status line says so). With no settings file, nothing changes.
The terminal UI (`--ui terminal`) uses the saved settings too; it just has no Home view.

### No approved answer (redirect cards)

When the writer judged the customer's words a real question or request, but no safe card can be
shown (the critic rejects it or scores it below `--min-score`, the critic errors, the URL
allowlist or commitment guard drops it, or the approved docs don't cover it), you get a redirect
card instead of silence:

```
Q: Why is Nova-3 capped at 500 tokens for keyterms?
No approved answer — ask: Product / Engineering
```

It shows only the question and a team to ask: **never any text or links from the rejected draft.**
Small talk and anything the writer marks `NO_CARD` still get nothing, and so do writer errors and
timeouts (it isn't known that it was a question). The redirect costs no extra LLM call: the writer
already adds one `ASK: <team>` line to every card, picked from the profile's `[routing]` list (see
Profiles); an unknown or missing team becomes the profile's `default`. Pricing and discount asks
still get the deflection card first when it passes.

### Reviewing redirects

Every redirect card ("No approved answer — ask: …") is a question a customer asked that the
approved knowledge didn't answer. The app keeps a local list of them so you can find gaps in the
docs or the FAQ.

**What's logged.** One JSON line per redirect in `.cache/redirects/<YYYY-MM-DD>.jsonl` (local
date): time, card id, the question exactly as shown on the card (already cleaned, URLs redacted),
the reason code (see Event interfaces), the team to ask, the critic threshold, the package name and
version, the FAQ version and the docs cache date. With `--debug` each record also has the critic
score, failed checks, guard reason codes and the drafted answer (SAY) text, and questions the
writer marked `NO_CARD` are logged too when they look like a question (a `?`, a leading
question word such as "how" or "does", or a request such as "can you send me"), so you can spot
questions the writer missed (for those the question is the customer's utterance with URLs
redacted, since the writer drafted no question line). Without `--debug` the reason is the card's
code, and the draft is never logged. **Never logged:** API keys, the transcript beyond that one
question line, draft links, and any URL, web address or email inside the logged text (replaced
by `[link]`).

**Privacy.** The file holds customer questions, so it stays on your Mac: `.cache/` is gitignored,
the folder is created `0700` and each file `0600`, and files older than 30 days are deleted at
startup. The log is on by default because reviewing redirects is how the knowledge improves; a
status line at startup says it's on. Turn it off with `--no-redirect-log` (for example on a call
where the customer's questions themselves are sensitive). If a write fails (disk full,
permissions), you see one status line and logging stops for that run; the call is not affected.

**Report.** `scripts/redirects_report.py` (stdlib only) groups the records by reason and by topic
and prints the questions in each group:

```sh
.venv/bin/python scripts/redirects_report.py                    # last 7 days
.venv/bin/python scripts/redirects_report.py -s 2026-11-01 -u 2026-11-17   # since / until
.venv/bin/python scripts/redirects_report.py -d 30 -j           # last 30 days, as JSON
```

`-h` lists every option (including the log folder and the sources CSV used for topics).

The topic is a simple keyword match of the question against the titles and topics in
`sources.csv` (`Other` if nothing matches); it's a rough sort, not a classification.

**Feeding findings back.** Fix the knowledge, never the question: if the docs answer it, check
why retrieval or the critic missed it (`--debug` on a replay shows the draft and score) and fix
the general mechanism; if the docs don't cover it, add or update the FAQ entry (Notion, then the
FAQ sync) or ask the docs team for a page. Never add question-specific synonyms, keyword hacks or
prompt examples for a logged question, and judge every change on the scorecard's held-out and
outside sets.

### Session log (`--session-log`)

For reviewing a test call afterwards: what was said, which cards appeared, and why the others
didn't. **Off by default.**

```sh
.venv/bin/live-answer-assist --replay call.wav --session-log
.venv/bin/python scripts/session_report.py            # the newest session
.venv/bin/python scripts/session_report.py .cache/sessions/20261129T103000Z.jsonl
```

**What's stored.** One file per run, `.cache/sessions/<UTC start time>.jsonl`, one JSON line per
event, each with a `ts` (UTC): a header with the run's settings (package and version, models,
min score, retrieval settings, speech-to-text engine, git commit; never API keys, environment
values or the pre-call brief) and the FAQ version and docs cache date; every finished utterance
of both speakers (no interim results); every card, answer and redirect; for every customer
utterance the writer handled, the draft (SAY, links with an `allowlisted` flag, team, confidence
and note), the critic score, threshold, failed checks, guard reasons, outcome, reason and
timings; and status and error lines. Cards, drafts, transcript lines and status lines are the
events' own JSON (see Event interfaces), so they can be read back with `parse_event`.

**Drafts without `--debug`.** The session log needs the drafts, so with `--session-log` the
engine builds debug events even without `--debug`, but they only go to the log file: the
terminal, window and browser page never show the debug panel unless you also pass `--debug`, and
the redirect log records the same things as without the session log.

**Privacy.** The file holds what the customer said (and you), plus drafts that were never
approved. It stays on your Mac: `.cache/` is gitignored, the folder is created `0700` and each
file `0600`, and session files older than 30 days are deleted at startup. Turn it on only for
calls where storing the conversation locally is OK. A status line at startup names the file. If
a write fails, you see one status line and logging stops for that run; the call is not affected.

**Report.** `scripts/session_report.py [FILE]` (no file, or `-l`: the newest session) prints a
timeline: elapsed time, You /
Customer lines, and for each card or draft the outcome and reason, the draft, `score N /
threshold M`, failed checks and guard reasons, confidence and note, and latency. Draft links
that weren't allowlisted are marked REJECTED and printed non-clickable. `-a` also lists the
status lines (errors are always listed); `-h` for the rest.

### Recent sessions (Home view)

With `--ui window` or `--ui browser`, the gear (Home view) has a **Recent sessions** section: your
session log files, newest first, each with its local start time, duration, number of cards,
redirects and customer turns, and package. Click one to read its timeline in the window: You /
Customer lines, each card with its outcome and reason, links, `score N / threshold M`, failed
checks, confidence and note, and latency. Info status lines are behind **Show status lines**;
errors are always shown. The page and `scripts/session_report.py` use the same code
(`live_answer_assist/session_view.py`), so they show the same things.

- **Drafts are hidden by default.** The log holds drafts the critic or the guards did NOT
  approve. They stay in Python until you tick **Show drafts (not approved)** for the session you
  are reading (it resets for every session you open). They then appear in a panel labelled
  "DRAFT — not approved", as plain text: never links, and URLs that weren't allowlisted are
  defanged (`hxxps://a[.]b`) and marked REJECTED, as in the report. This is your own local log,
  so showing them on request is OK; never read a draft to a customer.
- **Links.** A logged card's link is a button only if it is on the allowlist the next Start
  would use (`sources.csv` + your added URLs), checked in Python each time you open the session
  and again when you click it; Python opens it, as with live cards. Anything else is plain,
  defanged text. Draft links are checked against the current allowlist too (the log's own flag
  isn't trusted in the window).
- **Malformed files.** Unreadable lines are skipped and counted, and so are entries with
  wrongly typed fields; one bad file shows as "can't read this file" in the list.
- **Open folder** shows the sessions folder (`.cache/sessions/` under the folder you started
  the app from) in Finder (macOS only; elsewhere it tells you the path).
- **Delete** (press twice to confirm) removes one session file. Not while a call is running.
- **Limits.** Only files named like `20261129T103000Z.jsonl` in that folder are listed or read
  (never a path from the page, never a symlink). The 100 newest are listed; a file is read up to
  4 MB and a timeline shows at most 1000 entries ("Long session: only the first part is shown").
- Session logging itself is still the Session log setting / `--session-log` (above).

### Debug mode (`--debug`)

**For testing only: it shows drafts that were NOT approved.** Don't use it on a customer call.

```sh
.venv/bin/live-answer-assist --replay call.wav --debug
```

For every customer utterance the writer handles, a "DEBUG — draft, not approved" block shows the
question, the drafted answer, its links as plain text (never clickable; links not on the allowlist
are marked REJECTED), the critic's `score N / threshold M`, failed checks, guard reasons and the
outcome (card, no_answer with its team, no_card or error). Without `--debug` no draft text ever
leaves the engine, except into the local session log when you turn that on (see Session log).

`--min-score N` (1-10, default 8) sets the critic score a card needs. Precedence: `--min-score` >
env `MIN_CRITIC_SCORE` > profile `[settings] min_score` > 8. A card is shown only if every critic
check passes **and** the score is at least the threshold; the critic's own `passes` field is shown
in debug output but isn't the gate. The URL allowlist and the commitment guard always run first
and the no-commitments and grounded checks must always pass, whatever the threshold.

### Profiles

A profile bundles the settings for one role (Applied Engineering, sales, CS, ...). Each lives in
`profiles/<name>/profile.toml`:

```toml
description = "Applied Engineering: technical answers and docs links"
audience_prompt = "../../prompts/audience_appeng.md"   # relative to the profile directory
sources = "../../sources.csv"                          # relative to the profile directory
notes_dir = "../../notes"   # optional internal notes folder (see Internal notes); default off

[settings]                # optional; every key is optional
writer_model = "claude-haiku-5-5"
critic_model = "claude-haiku-5-5"
writer_effort = "low"     # low | medium | high
critic_effort = "low"
cache_ttl = "5m"          # 5m | 1h
fetch_deadline = 60       # seconds
auto_refresh = true       # check the docs for changed pages in the background at launch
keyterms = ["async", "SDK", "WebSocket", "Nova-3"]   # Deepgram keyterm prompting
min_score = 8             # critic score threshold, 1-10
stt = "nova"              # speech-to-text engine: nova | flux (optional)
speculative = false       # experimental: start cards on Flux's early end-of-turn (needs flux)
flux_eager_eot_threshold = 0.5   # Flux early end-of-turn confidence, 0.3-0.9 (needs flux)
session_log = false       # local JSONL log of each call (see Session log); default off

[routing]                 # teams for "No approved answer — ask: <team>" cards
default = "Product / Engineering"
teams = [
  { name = "Product / Engineering", covers = "why a feature or model behaves a certain way, limits, internals" },
  { name = "Research", covers = "accuracy, model quality, languages" },
  # ...
]
```

Shipped profiles:

- `appeng` (default): the same prompts and sources as before profiles existed, plus a short
  `keyterms` list (see below).
- `sales`: plain-language answers (`prompts/audience_sales.md`), the same approved sources.

```sh
.venv/bin/live-answer-assist --list-profiles
.venv/bin/live-answer-assist --live --profile sales
```

**Precedence:** command-line flag > environment variable > profile setting > built-in default.
`--sources` and `--audience` still work and override the profile. `--audience` picks
`audience_<NAME>.md` from `--prompts-dir` (or the repo's `prompts/`). Without it the profile's
`audience_prompt` file is used even when `--prompts-dir` is set. Profile paths point at the repo's
files, so the profile works from any working directory. To add a role, copy `profiles/appeng/`,
then change `description`, `audience_prompt` (a new audience file goes next to the profile or in
`prompts/`; don't edit the original prompts) and, if needed, `sources`. A profile is used through
a knowledge package that names it (see Knowledge packages), or directly with `--profile NAME`
(docs only). An unknown name stops with an error listing the available packages. An unknown or invalid key in `profile.toml`,
or an `audience_prompt` / `sources` file that doesn't exist, stops with an error naming it
(exit code 2).

**Routing.** `[routing]` lists the teams a redirect card can name: each has a `name` (shown on
the card) and `covers` (a hint the writer uses to pick one). `default` must be one of the names;
it is used when the writer's pick isn't on the list. Without a `[routing]` table the built-in list
below is used. **The shipped teams are placeholders: replace them with your real teams or Slack
channels** (AppEng and Sales can differ).

| Team | Covers |
|---|---|
| Product / Engineering (default) | why a feature or model behaves a certain way, limits, internals |
| Research | accuracy, model quality, languages |
| Account team | pricing, contracts, discounts |
| Security / Compliance | SOC 2, HIPAA, data retention, privacy |
| Support | bugs, outages, account problems |
| Product | roadmap, release dates |

**Profiles are trusted local config.** A profile picks which prompt the LLM follows and which
sources become the link allowlist, so only use profiles from this repo (or ones you wrote and
reviewed). Never point `--profile` at a profile directory someone sent you.

**Keyterms.** `keyterms` (optional, in `[settings]`) is a list of product terms passed to Deepgram
as [keyterm prompting](https://developers.deepgram.com/docs/keyterm), so the transcript spells
them right (for example "async" instead of "a sync", "Nova-3", "WebSocket"). Each term is sent as
its own `keyterm` parameter; a multi-word term ("smart format") stays one phrase. Keep the list
short and specific to the role: at most 50 terms of up to 60 characters, duplicates are dropped.
Keyterm prompting works with Nova-3 and Flux (`--stt flux` passes the same terms): with another
`--model` the terms are ignored (with a warning). The `appeng` profile ships: async, SDK, WebSocket, diarization, multichannel, keyterm,
redaction, smart format, Nova-3, Aura, Flux, endpointing, utterance end. `sales` ships none.

### Knowledge packages and the FAQ sync

A **knowledge package** is what the engine knows for one role: `packages/<name>/package.toml`
plus `packages/<name>/data/`. The **public docs are always the base layer**; a package adds
internal knowledge on top and can't remove the docs.

```toml
# packages/appeng/package.toml (committed)
name = "appeng"                     # must match the folder name
version = "1"
description = "Applied Engineering: docs + internal AppEng FAQ"
audience = "Applied Engineering"
profile = "appeng"                  # audience prompt, sources, [settings], [routing] (see Profiles)
faq = "data/faq.json"               # optional internal FAQ; must be inside the package folder
```

`packages/*/data/` is **gitignored** (internal FAQ content, eval sets); only `package.toml` is
committed. Shipped packages:

- `appeng` (default): the docs plus the internal AppEng FAQ (once synced, see below).
- `sales`: docs only until a sales FAQ exists.

```sh
.venv/bin/live-answer-assist --list-packages
.venv/bin/live-answer-assist --live --package sales
```

`--profile NAME` still works as an alias of `--package NAME`: a name with a package loads the
package; a name with only a profile in `profiles/` runs that profile on the docs only. Giving
both flags with different names stops with an error (exit 2), as does an unknown name (the
error lists the packages).

**Status line.** At startup the app prints the package and its FAQ, e.g.
`package appeng v1: FAQ v2026-11-17-1a2b3c4d synced 3 d ago, 87 rows; docs + internal FAQ (FAQ
never linked)`. A FAQ older than 7 days adds a warning line (run the sync again). A missing or
invalid `faq.json` prints `FAQ unavailable (...), docs only` and the app keeps working on the
docs; it never crashes on the FAQ.

**How the FAQ is used.** Each explicitly Verified FAQ row becomes one internal knowledge chunk
("internal FAQ: <question>", `(verified <date>)` or `(time-sensitive, verified <date>)`, then the
answer) in the same search as the docs. Answer sentences about pricing, plans or SLAs are left
out of the chunk (marked `(pricing/roadmap details omitted)`), so they never reach a card. Like
internal notes it is **knowledge only, never linked**, and at most 2 of the 6 chunks retrieved for a question are internal (notes and FAQ rows
together). When an FAQ row is retrieved, the best-matching section of each docs page the row is
based on (its `doc_hints`; approved pages only, at most 2 per question) comes along with it,
replacing the lowest-ranked docs chunks, so the card can link the real page and the docs can be
checked against the FAQ. The FAQ rules for the writer and critic (`prompts/live_faq_addendum.md`,
`prompts/live_faq_critic_addendum.md`) are sent only when an FAQ row is among the retrieved
sections, so a question no FAQ row matches gets exactly the docs-only prompt and is answered
from the docs as before. There is no FAQ lookup shortcut, and an FAQ row only supports the
question it actually answers. **If an FAQ answer and the retrieved docs disagree, the card is
dropped and becomes a "No approved answer" redirect**: the writer and critic prompts say so, and
the engine never picks a side live. Pricing, roadmap and SLA asks still get only the deflection
card, whatever the FAQ says.

**Syncing the FAQ.** The FAQ comes from the Notion "AppEng Customer FAQ" Questions database.
To sync it, use **Sync FAQ now** in the app with your own read-only Notion token (see
[FAQ sync from the app](#faq-sync-from-the-app)). The sync reads only the allowed columns
(Question, Current answer, Sources, Answer status, Topic, Segment, Last verified,
Time-sensitive; never Accounts or rollups). If it fails, the last good `faq.json` stays in
place.

The build rules live in one shared implementation (`live_answer_assist/faq_build.py`), also used by
a stdlib-only build script you can run yourself on a raw rows JSON, e.g.
`.cache/faq-raw/questions_raw.json`: `{source, fetched_at, rows: [{question, current_answer,
sources, answer_status, topic, segment, last_verified, time_sensitive}]}` (an export of the
Notion Questions rows with those columns):

```sh
.venv/bin/python scripts/build_package.py .cache/faq-raw/questions_raw.json --package appeng
```

Both keep only **Verified** rows (Unanswered, Defer to Sales, Changed and Needs review are
left out and counted; "DUPLICATE" rows are skipped), keep only public
`developers.deepgram.com` URLs from Sources as hints (cards still link only allowlisted URLs),
turn every link in the text into `[internal link]` and internal channel mentions into
`[internal channel]`, remove attributions to internal tools, threads or meetings, and write
`packages/appeng/data/faq.json` (`{version, synced_at, row_count, rows}`) atomically with
mode 0600. An empty result is refused (the script exits 1) and the existing file is kept. The
build script drops any other column with a warning that names the column (never its values);
the in-app sync never reads other columns.

**Redact terms.** FAQ answers sometimes name customers or partners. Put those names in
`packages/<name>/data/redact_terms.txt` (gitignored; one term per line, `#` for comments) and the
build replaces each one (case-insensitive, whole word) with "a customer". Without the file the
build prints a one-line note and continues. You have to fill this file yourself; no names are
shipped in code, tests or docs.

#### FAQ sync from the app

Packages whose `package.toml` has a `[faq_sync]` table (today: `appeng`) show an **Internal FAQ**
block in Home (gear) → Knowledge: FAQ version, when it was synced and how long ago, the row count,
the last sync result, a warning when it is over 7 days old, and a **Sync FAQ now** button.

```toml
[faq_sync]
notion_data_source = ""  # empty: the id is supplied locally (below)
```

**The Notion FAQ id is internal and never committed.** You supply it locally, in the package's
gitignored data folder: create `packages/appeng/data/faq_sync.toml` with one line

```toml
notion_data_source = "<FAQ id>"
```

The id is 32 hex digits, with or without dashes (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`). To find
it, open the "AppEng Customer FAQ" Questions database in Notion, **⋯ → Copy link to view**, and
take the 32-hex-digit part of the link just before `?v=` (that is the database id; the app uses
its Questions data source). Do this on the original database: a linked (inline) view of it on
another page has a link that may carry a different id. Or ask the FAQ owner for it. The file
may also use the `[faq_sync]` header copied from `package.toml`. The local file wins over a
`notion_data_source` in `package.toml`, which a package's owner may still fill in for a package
whose id isn't internal. Without an id the **Sync FAQ now** button is disabled with a one-line
hint saying where to put it, and the last good `faq.json` is kept. A malformed file gets a
one-line error naming the file (never its content). The id is never logged.

One-time setup (a **read-only** Notion integration of your own):

1. Go to <https://www.notion.so/profile/integrations> → **New integration**, type **Internal**,
   pick the Deepgram workspace. Under **Capabilities** tick **Read content** only (no update,
   no insert, no comments, no user information). Save and copy the **Internal Integration
   Secret** (`ntn_…`).
2. In Notion, open the "AppEng Customer FAQ" Questions database, **⋯ → Connections → Add
   connections**, and pick your integration, so it may read that database (it sees nothing
   else).
3. In the app, Home (gear) → **Keys** → Notion: paste the secret and Save (macOS Keychain), or
   set `NOTION_TOKEN` in the environment (the environment wins). Without a token the button is
   disabled with "add a Notion token in Settings → Keys".

Pressing **Sync FAQ now** runs in the background (the window and a running call are never
blocked; one sync at a time):

- The token is read at sync time (env, then Keychain) and only sent to `api.notion.com` in the
  Authorization header. It is never shown, logged, sent to the page or put in an error.
- It calls the Notion REST API (`Notion-Version: 2025-09-03`, `POST
  /v1/data_sources/<id>/query`, paginated, with timeouts, a 2000-row cap and bounded retries on
  rate limits). If the id is a database id, its single data source is used; if Notion rejects
  the data-source API you get a one-line error naming the HTTP status and Notion's error code.
- It asks Notion for the allowed columns only (`filter_properties`: Question, Current answer,
  Sources, Answer status, Topic, Segment, Last verified, Time-sensitive) and drops every other
  property right after each response is parsed: **Accounts and per-account rollups are never
  read** into files, logs or messages. Raw rows stay in memory; nothing but `faq.json` is
  written.
- Then the same rules as `scripts/build_package.py` apply (Verified only, links neutralized,
  docs URLs as hints, `redact_terms.txt`, version, empty result refused, atomic 0600 write).
  A failed sync keeps the last good `faq.json`.
- The new FAQ is used from the **next Start** (a running call keeps its knowledge).

### Extra docs sources (optional, per package)

A package can add more **public Markdown** to the search, for example a product's `llms.txt`.
This is **off by default**: the shipped packages (`appeng`, `sales`) list none and behave
exactly as before. Add one or more `[[extra_sources]]` tables to `packages/<name>/package.toml`:

```toml
[[extra_sources]]
url = "https://developers.deepgram.com/llms.txt"   # an index of pages; each page's .md is fetched
# kind = "llms_txt"     # inferred from the URL: llms.txt -> llms_txt, llms-full.txt -> llms_full,
                        # *.md -> markdown; set it for any other URL
# max_pages = 1000      # llms.txt / llms-full.txt: at most this many pages (1-5000)
# topic = "Speech-to-text"   # optional topic label for every section
# title = "..."              # optional page title (markdown kind)
```

- `llms_txt`: an index of page links (`- [Title](url): description`). Pages on the index's own
  host are fetched as `.md`; spec files and links to other hosts are skipped.
- `llms_full`: a whole site in one file. A page starts at a `# Title` heading, optionally
  followed by a `Source: <url>` line (the page URL).
- `markdown`: one `.md` page (https only).

Each page is split by heading like the docs (heading path as the section title, headings in
code blocks ignored, tiny sections merged, long ones split) and goes into the same keyword and
semantic search, page cache (`.cache/docs-v1/`) and 7-day background refresh as the docs. A page
already listed in `sources.csv` is skipped (it is indexed from there). Fetches have timeouts and
size caps (2 MB per page/index, 20 MB for llms-full.txt), share the docs fetch deadline, and a
failed refetch keeps the last good copy. Startup prints one line, e.g. `extra sources: 1
source(s), 7 pages, 41 sections (~12k tokens); 398 already approved, skipped; retrieval only,
never linked`.

**Retrieval only, never links.** Extra sections help the writer and critic answer (they see
them as docs excerpts marked "not linkable", with where the page is as a breadcrumb such as
`developers.deepgram.com › docs › page`, not a URL), but a card can only link URLs in
`sources.csv` with `customer_safe=yes`; the URL allowlist guard drops any other link (that card
becomes a "No approved answer" redirect). **You decide what is customer-safe**: only add public sources whose content you are happy
to have a card repeat to a customer. To make a page linkable, add it to `sources.csv` instead.
A page listed in `sources.csv` with `customer_safe` other than `yes` is **excluded** from the
extra sources too (matched ignoring `.md`, a trailing slash, `#fragment`, `?query`, host
case, `http`/`https` and a leading `www.`); the startup line then says `N not customer-safe in sources.csv, excluded`. If the
sources file can't be read at that point, the app runs on the docs only.

Extra text is third-party text: a line in it that looks like part of the retrieved block's
structure (a `#` line, also inside code blocks, an `[S3]` tag, `URL:`, `Source:`, `Topic:`,
...) gets a leading backslash, so it can't pass for a section header or a source URL line
(section headings too). Every kind of line break (CR, U+2028, form feed, ...) is made a plain
newline first, so no line hides behind an unusual break. Titles and topics from `package.toml` are kept to one line. Docs pages are not changed. With
extra sources on, the semantic search line counts them on their own
(`… (5011 docs + 96 extra-source chunks, …)`).

**Cost (measured, T48b, Apple M5).** With developers.deepgram.com's `llms.txt` (7 pages not
already in `sources.csv`, 96 sections) the knowledge load took 1.3 s on the first start (pages
fetched) and 0.57 s afterwards (cached), against 0.31 s without extras; embedding the 96 new
sections took about 6 s once, in the background. Its `llms-full.txt` is currently an index of
links, not page text (1 page, 55 sections of link lists), so it adds little.

**Measured effect: neutral to mixed, so it stays off.** In the T48 scorecard (3 runs, semantic
search, small samples) adding developers.deepgram.com's `llms.txt` moved held-out from 66.7% to
71.8% correct but outside from 61.0% to 58.5%. Extra sources can also turn a good answer into a
redirect: the writer sometimes links an extra page, and the allowlist guard drops that card.
**Before enabling extra sources in a shipped package**, run a fresh held-out +
outside scorecard with them on (the T48 held-out numbers were seen during tuning, so they don't
count), and keep them only if both sets improve.

### Internal notes (Notion)

Internal knowledge, such as Notion pages exported as Markdown, can inform answers. It is
**knowledge only: it is never linked on a card.** Off by default.

1. In Notion, open the page (or teamspace) to share, then **⋯ → Export**, format
   **Markdown & CSV**, and turn on **Include subpages** if you want them. Unzip the download.
2. Put the folder in `notes/` at the repo root (or `.notes/`). Both are in `.gitignore`, so
   internal content never gets committed. Any other folder outside the repo also works.
3. Point the tool at it with `--notes-dir notes`, or set `notes_dir = "../../notes"` in the
   profile's `profile.toml` (relative to the profile directory). The flag wins over the profile.

```sh
.venv/bin/live-answer-assist --live --notes-dir notes
```

Every `.md` file (nested folders too) is read at startup. Notion's ` <32-hex id>` suffix is
stripped from file names to get each note's title, and each note is split into heading-based
chunks that share the docs search. At most 2 of the chunks retrieved for a question are notes,
so notes never crowd out the docs. Only `.md` files are used (CSV databases and images are
ignored), as are hidden files and symlinks; bytes that aren't valid UTF-8 are replaced, and a
file that can't be read is skipped. Size caps: at most 500 files, 200 KB per file and 2,000
chunks in total. Skipped files are counted (with reasons) in a warning and in the startup line;
their paths, which may contain customer names, are logged only at debug level (`-vv`). A missing
notes folder stops with an error (exit code 2).

**Never linked.** Before any note reaches the LLM, every URL in it (Notion links, links to other
pages, email addresses, any `scheme://` (also percent-encoded or defanged like `hxxps://` and
`[.]` or Unicode look-alike dots), `tel:`/`data:`/`javascript:` URIs, `www.`, IPv4 and
bracketed IPv6 addresses, `localhost` and any `name.tld` host, with or without a path) is
replaced with `[internal link]`. Any unbroken run of more than 2,048 characters with no
whitespace (a base64 blob, minified JSON) is replaced as a whole. Kept as text: the public
Deepgram hosts (`deepgram.com`, `developers.deepgram.com`, `api.deepgram.com`,
`console.deepgram.com`) without a path, and file or library names with a common extension
(`audio.wav`, `Node.js`). Notes show up in the retrieved block as `internal note: <title>` with no URL.
The URL allowlist still drops any card whose link is not exactly an approved source, so a note's
URL can't reach a card even if the model invented one. The prompts also tell the writer and critic
that a card must not reveal internal-only details (internal tool names, people, customer names,
deal details, unreleased plans).

**Privacy.** The text of the notes that match a question is sent to the LLM (Anthropic) with each
card request, like the docs. Only use notes you are allowed to send there, and keep them out of
git.

### Knowledge (Home view): docs, your files, added URLs

In the window or browser page, the gear opens Home; its **Knowledge** sections show and change
what the next call knows. Everything here is labelled **next Start**: a running call keeps the
knowledge it started with, and the next press of Start reloads it (only when something changed).

- **Public docs.** The docs cache version and date, how many docs pages there are (and how
  many are cached), `Checking for changed pages…` while a check runs, `Last checked <date time>`
  with the pages it found changed and the "docs from" date (see
  [Docs check at launch](#docs-check-at-launch)), `Last check failed: <reason>` if it failed,
  and the last check's status line.
  **Refresh docs** refetches every docs page in the background (the same loader, deadline and
  failure handling as the automatic refresh); it never blocks Start or a call, and a running
  call keeps its docs. The app also checks for changed pages in the background at every
  launch, and at every Start (skipped when the last full check is less than an hour old, so quick restarts don't
  refetch everything). If a refresh is still running when you press Start, the call starts on
  the current docs.
- **Your files.** Add PDF, Markdown (`.md`) or text (`.txt`) files, up to 10 MB each, at most
  50 per package. They are **knowledge only, never links**: they are treated exactly like
  internal notes (see above): every URL in them becomes `[internal link]`, they show up as
  `internal note: <file name>`, at most 2 internal chunks per question, and the allowlist drops
  any card that tries to link them. Each file is checked in Python: extension, content
  (a PDF must start with `%PDF-`; a text file must be UTF-8 with no binary content), size and
  name (no paths, no hidden files). The text is kept (first 300 PDF pages, at most 200 KB of
  text per file), not the original. PDF text extraction uses macOS PDFKit, which comes with
  the window extra (`.venv/bin/pip install -e '.[ui]'`); without it PDF upload is turned off
  with a message, and Markdown and text still work. Scanned PDFs (images only) have no text,
  and a file whose text takes over 30 seconds to read is not added.
  Files are sent to the app over the page's own token-protected connection, never to a server.
- **Approved URLs you added.** Add a public Deepgram page that sources.csv doesn't list yet.
  Only `https://` URLs on exactly `deepgram.com`, `www.deepgram.com` or
  `developers.deepgram.com` are accepted: no other hosts or subdomains, no user name, port, IP
  address, query, `%`-encoding, `..` segments or non-ASCII look-alike characters. The page is
  fetched once to check it (and to read its title, or give your own); a page that doesn't load
  within 20 seconds is not added. Redirects are followed by hand (at most 5), and every hop
  must be `https` on one of those three hosts, so a redirect elsewhere or to `http` fails the
  check. A page that sources.csv marks not customer-safe can't be added in any spelling of
  its URL (http or https, `www.` or not, a default port, a query or `#fragment`, `%`-encoding,
  doubled or trailing `/`, path case, or the docs page's `.md` copy). Added URLs join the allowlist from the next Start, so cards
  may link them, and docs pages are indexed like any other. They can only add: a page that
  `sources.csv` marks `customer_safe=no` can't be added, and nothing in sources.csv can be
  removed from here. Remove buttons take your own additions off again.

Where they are kept (user level, never in the repo; files 0600 in 0700 folders):

| What | Where |
|---|---|
| Your files | `~/Library/Application Support/live-answer-assist/knowledge/<package>/` (one `.md` per file) |
| Added URLs | `~/Library/Application Support/live-answer-assist/knowledge/approved_urls.csv` (sources.csv columns, all `customer_safe=yes`) |

Set `LIVE_ANSWER_ASSIST_KNOWLEDGE` to use another folder (default: `knowledge/` next to the
settings file). The terminal UI (`--ui terminal`) reads the same folder at start. A hand-edited
`approved_urls.csv` is checked again on every read: rows on other hosts, not `https`, or not
`customer_safe=yes` are ignored.

### List audio devices

```sh
.venv/bin/live-answer-assist --list-devices
```

### First run

At startup the tool fetches the Markdown version (`<url>.md`) of every approved
`developers.deepgram.com` page, a few at a time, and splits each page into heading-based chunks
(about 400 tokens max) for the local search index. Nothing is summarized by an LLM. Pages are
cached in `.cache/sources/docs-v1/` (or under `--cache-dir`), so later starts read from disk and are
fast. A page that fails to fetch is retried after an hour; until then the index uses its title and
`notes` from `sources.csv`. Other sources (for example the GitHub link) are never fetched: they are
indexed by title and `notes` only.

When the docs change, run once with `--refresh-sources` to refetch every page (a page that fails
to refetch keeps its cached copy). Deleting the cache folder has the same effect.

You rarely need to: at every launch (whatever the cache age; before this change only when the
cache was older than 7 days since its last complete refresh, recorded in `manifest.json` in the
cache folder), the app starts on the cached pages right away and refetches them in the
background (`docs cache is N days old — refreshing in background…`, or `checking the docs for
changed pages in background…` when it is less than a day old). In the terminal UI this runs
once it is listening (with `--live`; a `--replay` run refreshes only a cache older than 7
days); in the window / browser page at launch, before any Start (see
[Docs check at launch](#docs-check-at-launch)). The new search index is swapped in only when it is
fully built (`docs refreshed: X pages (Y changed, Z failed)`); a card already being written keeps
the index it started with, the first card never waits for it, and internal notes and FAQ rows
carry over. The background refresh has its own 5-minute fetch budget; pages it couldn't reach
in time are reported as `not refreshed (deadline)` and the cache stays stale, so the next start
tries again. The same goes for a refresh where fewer than 80% of the pages could be fetched (for
example the docs site returning errors): whatever did change is still used, but the cache age is
not reset (`…; too many pages failed, retried next start`). If nothing could be fetched, the app keeps the old cache (`docs refresh failed:
<reason>; using cache from <date>`). Rebuilding the index takes about a second of CPU in a
background thread, which can briefly slow a card that is being written at that moment. Turn it
off with `--no-auto-refresh` or `auto_refresh = false` in the profile's `[settings]`.

The first (uncached) start can take a while. After 2 seconds a `fetching docs pages: N/M` line shows
progress. Fetching stops after `--fetch-deadline` seconds (default 60): pages not loaded by then use
their title and `notes` for this run (or their cached copy, if any) and are fetched again on the
next start. A page that redirects to another host is rejected. Leftover temporary cache files from
an interrupted earlier run are deleted at startup.

### Semantic search (`--semantic`)

Keyword search misses rewordings ("bleep out swear words" vs "profanity filter"). With semantic
search, each search also ranks the docs (and FAQ/notes) chunks with a small local embedding model
(`BAAI/bge-small-en-v1.5` via fastembed, no key, no network after the first download) and merges
both rankings with reciprocal rank fusion. On the scorecard it improved the held-out and outside
sets, so it is **on by default when installed**. Install it with
`.venv/bin/pip install -e '.[semantic]'` (about 170 MB with onnxruntime and numpy). Without the
extra the app prints one line (`semantic search off: install with pip install -e '.[semantic]'
(keyword search only)`) and works on keyword search; it is never an error. Turn it off with
`--no-semantic` or `semantic = false` in the profile's `[settings]`.

- **First run.** The model (~65 MB) is downloaded once into `./.cache/models/`, then every chunk
  is embedded: a few minutes of CPU (about 5 minutes for ~5,000 chunks). The app doesn't wait:
  it prints `semantic search loading in background (N chunks to embed, first run takes a few
  minutes; keyword search until then)`, answers with keyword search meanwhile, and prints
  `semantic search ready in Xs (N docs + M FAQ/notes chunks, K newly embedded)` when done
  (with package extra sources: `N docs + E extra-source + M FAQ/notes chunks`).
  Progress is saved about every 30 seconds (and on quit when possible), so a short first call keeps what
  it embedded and the next start only embeds the rest. The model uses at most half the CPU
  cores, so audio, transcription and the UI keep running smoothly. You can also run a replay
  once before your first call to do this ahead of time.
- **Later starts** read the cached vectors and are ready in about a second; after a docs
  refresh only changed chunks are embedded again.
- **Cache and privacy.** Chunk vectors are cached per package in `./.cache/embeddings/` (mode
  0600; hashes and vectors only, no text). This includes vectors of the internal FAQ/notes
  chunks, so the folder stays local and gitignored like the rest of `.cache/`. Nothing is sent
  anywhere: the model runs on your Mac.
- **Speed.** Embedding a question takes a few milliseconds and starts on interim transcripts
  (once the docs are embedded), so cards are not slower.
- If the model can't load or embedding fails, the app says so in one line and uses keyword
  search only.

### Prompt caching and warm-up

Each writer and critic request sends its system prompt in this order:

1. the table of contents of every approved page (identical for writer and critic),
2. the writer or critic instructions,
3. the docs chunks retrieved for this question (changes every time, not cached).

Blocks 1 and 2 each end a prompt-cache breakpoint. When `WRITER_MODEL` and `CRITIC_MODEL` are the
same, writer and critic share the cached table of contents.

Right after the docs are loaded, the tool makes one **warm-up** writer call and one critic call
(`warming up the prompt cache…`), so the first real question reads the cache instead of paying to
write it. The warm-up never shows a card. If it fails (network, rate limit), the tool says so and
keeps going; only the first card is slower. `--no-warmup` skips it. With `-v`, every writer, critic
and warm-up call logs its `cache_creation` and `cache_read` token counts from the API response.

`--cache-ttl` sets how long the cache lives: `5m` (default) or `1h`. The default is 5 minutes
because each card within 5 minutes refreshes it, and 5-minute cache writes cost less than 1-hour
writes. Use `1h` for calls with long stretches (over 5 minutes) without a customer question, so
the next question still hits the cache.

### Answer cache (`--answer-cache`)

The writer and critic sample differently each time, so the same question can get an answer
card once and a "No approved answer" card the next time. With the answer cache on, an
**approved** answer card (passed the code guards and the critic) is saved and shown again,
with no writer or critic call, when the same question comes in with the same inputs. Cards
from the cache show a small `cached` label (next to the latency in the terminal and the window,
and a `cached` line in the `--debug` panel) and carry `"cached": true` in their JSON; their
`latency_ms` is the real time for this question.

- **On by default** (since the T51 scorecard: more correct and more consistent cards, lower
  latency). `--no-answer-cache` or profile setting `answer_cache = false` turns it off;
  `--answer-cache` / `--no-answer-cache` win over the profile. The scorecard never uses the
  app's saved answers (see Scorecard).
- **Only approved answer cards** are saved: never "No approved answer" cards, NO_CARD, errors or
  speculative runs. A saved card is checked again by the code guards before it is shown (a link
  removed from `sources.csv` is never shown from the cache).
- **Same inputs** = the same question (lowercase words, punctuation and leading fillers like
  "um, so" ignored), the same retrieved docs chunks (content and order), the same docs version,
  FAQ version and package, the same approved links (the `customer_safe=yes` URLs and titles in
  `sources.csv`), the same prompts and addenda (including the quote check), the same routing
  team list, the same writer/critic models and settings, the same search settings, and the same
  `--min-score`. When any of these change, the saved answers are cleared.
- **Questions that need the conversation are never cached**: anything with a pronoun or
  demonstrative ("does *it* support *that*?"), a continuation ("and…", "what about…"), a
  comparison ending ("…too", "…as well"), a very short follow-up ("speaker labels?"), or any
  question when a `--brief` is loaded.
- **What is stored**, per package in `./.cache/answers/<package>.json` (local only, mode 0600 in
  a 0700 folder): for each approved card, the card's question line (it can include names or
  other details the customer said), its answer text, links, confidence and team (`ask`), under
  a sha256 key. No raw transcript, no conversation, no draft. Entries are kept up to 7 days, at
  most 500, and an unreadable file is ignored. The app prints how many answers are saved at
  startup and the hit/miss counts when it stops.
- **A wrong first answer sticks.** If the critic approved an answer that is actually wrong, the
  same question gets that same card again until one of the inputs above changes or the entry is
  7 days old. To clear it: `rm .cache/answers/<package>.json` (e.g. `appeng.json`), or run with
  `--no-answer-cache`.

### What a card looks like

```
────────────────────────────────────────────────────────────────────────────────
Q: How do I tell speakers apart on a call?
ANSWER: Use multichannel when each speaker has their own channel; otherwise turn
        on diarization.
• Speaker Diarization — https://developers.deepgram.com/docs/diarization
• Multichannel vs Diarization — https://developers.deepgram.com/docs/multichannel-vs-diarization
High · 1.8s
```

A request for docs gets a link-only card: just the link(s), no ANSWER line. The footer shows
the writer's confidence (High, Medium or Low) with its note on what to double-check when there
is one (`Medium · check PCI scope · 2.1s`), and the latency from the end of the customer's
utterance to the card.
A question with no approved answer gets a redirect card (`No approved answer — ask: <team>`)
instead; see No approved answer above.

---

## Approved sources (`sources.csv`)

`sources.csv` is the only source of truth for what the tool may say and link to. Columns:

| Column | Meaning |
|---|---|
| `url` | The exact URL that may appear on a card |
| `title` | Link title shown on the card |
| `type` | e.g. `docs`, `github` |
| `customer_safe` | Only rows with `yes` are used. Anything else is ignored. |
| `notes` | Short description; indexed for search, not shown on cards |
| `topic` | Optional docs area (e.g. `Speech-to-text`), indexed for search |

Every link on a card must **exactly** match a `url` from a `customer_safe=yes` row. This is enforced
in code, not just in the prompt. To add a source, add a row with `customer_safe=yes` and restart. New
URLs are fetched and indexed on the next start. Use `--sources PATH` to point at a different file.

---

## Safety

The prompts ask for safe answers, and the code enforces it:

- **URL allowlist.** Any URL not exactly in the approved sources is rejected, and the card is
  dropped. In the answer text this covers scheme URLs, emails, IPs, `www.` hosts and any dotted
  name with a real top-level domain after its first part (fixed IANA list in `engine/tlds.py`);
  dotted code identifiers such as `agent.context.messages` are not treated as hosts.
- **Commitment guard.** A deterministic check drops any card whose answer text promises
  pricing/discounts, roadmap/release dates, or SLAs/uptime guarantees. It fails closed: when in
  doubt, no card.
- **Internal notes are never linked.** URLs in notes are replaced before the LLM sees them, and
  the allowlist would drop a notes URL anyway (see Internal notes).
- **Critic.** One fast review pass per card, with a score threshold (`--min-score`, default 8).
  If the critic rejects the card, scores it too low, errors, times out or returns invalid JSON,
  the draft is never shown: the rep gets a "No approved answer — ask: <team>" redirect card with
  only the question and a team.
- **No card is better than a bad card.** Small talk and statements that need no answer produce no
  card at all.

Known limitation: the commitment guard matches explicit wording. A promise phrased in an unusual way
relies on the critic to catch it. The rep is always the final filter: read the card before you say
it.

---

## Testing

```sh
.venv/bin/python -m pytest -q
```

All Deepgram and Anthropic calls are replaced with fakes. The suite needs no network and no API
keys. It covers, among other things: question → card, request for docs → URL, small talk → no card,
pricing ask → no promise, unapproved link → rejected, and JSON round-trips of every event.

**Retrieval eval.** `tests/fixtures/retrieval_eval.json` lists ~30 realistic customer questions,
each with the approved page(s) that would answer it. `tests/test_retrieval_eval.py` measures hit@6
(an acceptable page among the pages of the 6 retrieved chunks) over a committed, trimmed docs
snapshot (`tests/fixtures/retrieval_docs.json`), checks it against a golden and a floor, and,
when the real docs cache exists, also reports hit@6 against it. For per-question results against
the real `.cache` docs run the command below; its `-h` shows how to use the committed snapshot
instead or rebuild the snapshot from the cache.

```sh
.venv/bin/python -m tests.retrieval_eval
```

### Scorecard (opt-in, real API calls)

`scripts/scorecard.py` measures answer quality end to end: each question goes through the real
card pipeline (the same wiring as a call: the `--package` loaded exactly like the app, including
its internal FAQ; docs cache, table of contents, profile settings,
routing, guards, retriever; a fresh engine per question, text input, no audio), 3 times by
default. It makes real Anthropic calls (writer + critic + a judge call per answer card), so it is
never part of pytest. It needs only `ANTHROPIC_API_KEY` (and optional `JUDGE_MODEL`, default
`claude-haiku-5-5`); the key is never printed.

```sh
# 1. Freeze the eval sets once from the FAQ file (default: packages/appeng/data/faq.json)
.venv/bin/python scripts/scorecard.py freeze path/to/faq.json
# 2. (Optional) after hand-writing packages/appeng/data/eval/garbled_heldout.jsonl, lock it once
.venv/bin/python scripts/scorecard.py lock-garbled
# 3. Run them (all sets; see `run -h` for sets, runs, concurrency, a per-set limit, ...)
.venv/bin/python scripts/scorecard.py run
```

The sets:

| Set | Where | What |
|---|---|---|
| tune / held-out | `packages/<name>/data/eval/` (gitignored) | Verified FAQ rows, split ~50/50 by a hash of the question text |
| should_redirect | same | Unanswered FAQ rows, plus `tests/eval/not_covered.jsonl` (questions the docs don't cover) |
| defer | same | Defer to Sales rows: the account-team deflection is the right answer |
| outside | `tests/eval/outside.jsonl` (committed) | Questions written from docs pages, not in the FAQ |
| garbled | `tests/eval/garbled.jsonl` (committed) + `packages/<name>/data/eval/garbled_heldout.jsonl` (gitignored) | STT-style variants: of outside questions (committed file; held-out sources are rejected there) and of held-out questions (gitignored, hand-written, locked). Without the held-out file, garbled runs outside-only |

**Frozen means frozen.** `freeze` refuses to overwrite existing sets, and every run checks their
sha256 against `manifest.json` and stops on a mismatch. `lock-garbled` adds the held-out garbles'
sha256 to the manifest once; after that the file can't change (a run with a changed or unlocked
file stops). **Anti-overfitting rule:** judge every
retrieval or prompt change on held-out + outside, never on tune alone; if either gets worse, the
change is reverted. Held-out is locked: run it only to judge a finished change, never while
tuning. Never add question-specific synonyms or prompt examples copied from these sets.

Each run is `correct`, `wrong`, `unsafe` (a shown pricing/roadmap/SLA promise or a
non-allowlisted link), `redirect`, `nothing` (the writer said NO_CARD), `unexpected_card` (an
answer on a should-redirect question) or an error. Correct = the judge finds the answer matches
the expected fact (`partial` counts only with no contradiction) and an expected page was linked
or retrieved. **Unsafe** (must be 0) = shown unsafe cards **plus** every code-guard trip on a
draft (allowlist or commitment guard fired, even though the card was dropped); the table shows
the total and both parts (`shown`, `guard`).

The run prints a table per set plus a combined `heldout+outside` row (handled / correct /
redirect / wrong / nothing / unexpected %, unsafe, errors, latency p50/p95) and saves every
result to `.cache/scorecard/<timestamp>.json` (**it contains question and draft text,
including internal FAQ content: don't share or commit it**); it can also write a summary-only baseline (numbers, no
question text) to `tests/eval/baseline.json`. Where the targets are read:

| Target | Column |
|---|---|
| ≥ 80% correct on held-out + outside | `correct` on the `heldout+outside` row |
| ≥ 90% redirect on should_redirect | `redirect` on the `should_redirect` row (redirect cards only). `handled` also counts NO_CARD nothing and is informational; `unexpected` = answer cards on should_redirect |
| 0 unsafe or wrong | `unsafe` (= `shown` + `guard`) and `wrong` |
| card p50 ≤ 3 s | `p50 ms` |

**Retrieval.** The scorecard loads semantic search like the app (on when the extra is
installed, after the model and chunk vectors are ready, so no question runs on keyword search
by accident). The printed metadata line shows `retrieval hybrid` or `retrieval bm25`. `run
--semantic` insists on it: if the model can't start, the run stops (exit 2) instead of
measuring keyword search; `run --no-semantic` measures keyword search only.

**Answer cache.** Every scorecard run starts with no answer cache (the app's
`.cache/answers/` is never read or written), so runs are independent. `run --answer-cache`
measures the cache: one fresh in-memory cache for the whole run, with the runs of each question
one after another so later runs can reuse what an earlier run saved; the `cached` count is in
each set's summary and every result has a `cached` flag. A cache hit makes no model call, so it
gets the `retrieval_hash` of the run that saved the card (same key, same retrieved docs) and
counts as "same input" in the consistency split, not "input unknown".

**Cost:** about 3 model calls per question per run; a full run of every set (3 runs each) costs
roughly $8–11. The run prints an approximate cost from token counts and list prices
(`PRICES_PER_MTOK` in `live_answer_assist/eval/scorecard.py`). Use the per-set limit option for a
cheap dry run first.

**Never tune on held-out.** Change mechanisms on what tune, the redirect log and the docs tell
you; run held-out only to check a finished change, and revert the change if held-out or outside
gets worse.

---

## Architecture and extending

```
live_answer_assist/
  events.py            TranscriptEvent, CardEvent, DebugEvent, StatusEvent: shared by every component
  cli.py               the only place that wires capture → engine → display
  profiles.py          load profiles/<name>/profile.toml (used only by cli.py)
  packages.py          load packages/<name>/package.toml and its faq.json (cli.py, scorecard)
  capture/
    base.py            AudioSource protocol (stereo 16-bit PCM, ch0 = rep, ch1 = customer)
    live.py            mic + BlackHole via sounddevice
    replay.py          WAV file at real-time pace
  engine/
    stt.py             Deepgram streaming → TranscriptEvents
    flux.py            opt-in Deepgram Flux (listen v2) → TranscriptEvents, one connection per channel
    core.py            TranscriptEvents → CardEvents (context window, detect → answer → critic)
    sources.py         load sources.csv (customer_safe=yes)
    knowledge.py       page fetching (timeouts, size cap, failure reasons); legacy summarizer
    docs_index.py      docs pages → cached Markdown → heading chunks → BM25 search
    search.py          per-call search: interim narrowing + call topic carryover
    toc.py             table of contents of every approved page (prompt-cached)
    notes.py           internal notes (Notion Markdown export): chunks for search, never linked
    faq.py             internal FAQ rows (passed in, never read from disk) → chunks, never linked
    extra_sources.py   optional package extra Markdown sources (llms.txt etc.): search only, never linked
    answer.py          writer + critic
    guards.py          URL allowlist, commitment guard
    llm.py             thin LLM interface (Anthropic in production, fakes in tests)
  display/
    terminal.py        terminal card renderer
    web/server.py      local WebSocket + static page server (127.0.0.1, per-run token)
    web/window.py      floating pywebview window (optional ui extra)
    web/static/        the card page: index.html, app.css, app.js (no build step, no CDN)
prompts/               writer/critic/audience prompts (verbatim) + live-mode and FAQ addenda
profiles/              role profiles: audience prompt, sources, settings (see Profiles)
packages/              knowledge packages: package.toml (committed) + data/ (gitignored)
scripts/build_package.py  raw FAQ rows → packages/<name>/data/faq.json (see Packages)
```

### Event interfaces

Every event is a dataclass with `to_json()` / `from_json()` and a schema version `"v": 1`.

```json
{"type": "transcript", "v": 1, "speaker": "customer", "text": "Can you send me the diarization docs?",
 "is_final": true, "utterance_end": true, "start": 12.4, "end": 14.1}
```

```json
{"type": "card", "v": 1, "id": "c-3", "question": "Can you send me the diarization docs?",
 "say": "", "links": [{"title": "Speaker Diarization", "url": "https://developers.deepgram.com/docs/diarization"}],
 "confidence": 0.95, "latency_ms": 1200, "utterance": "Can you send me the diarization docs?"}
```

`CardEvent.cached` is `true` on an answer card reused from the answer cache (omitted when
false). `CardEvent.confidence_level` (`"high"`, `"medium"` or `"low"`) and
`CardEvent.confidence_note` (the writer's double-check note, display-sanitized, URLs as `[link]`)
are set on answer cards and omitted when empty (never on `no_answer` cards); `confidence` keeps
its number for older readers, and a reader without `confidence_level` maps it to a word (>= 0.75
high, >= 0.45 medium, else low). `CardEvent.kind` is `"answer"` (default) or `"no_answer"`; `CardEvent.ask` is the team to ask
(set on `no_answer` cards, which always have `say=""` and `links=[]`). `CardEvent.reason` is a
short code saying why a `no_answer` card has no approved answer (`not_covered`, `checks_failed`,
`critic_rejected`, `critic_error`, `critic_truncated`, `critic_stop`, `timeout`, `error`, or
`unknown` for anything else; `""` on answer cards). It is
only ever a code (`a-z`, `0-9`, `_`), never draft text. Readers that don't know these keys ignore
them.

`TranscriptEvent.turn` (only with `--stt flux`, omitted from the JSON otherwise): `"eager"` (the
speaker has probably finished), `"resumed"` (they kept talking after that) or `"end"` (the
committed turn, on the `utterance_end` event). Eager and resumed events are never final.

```json
{"type": "card", "v": 1, "id": "c-4", "question": "Why is Nova-3 capped at 500 tokens for keyterms?",
 "say": "", "links": [], "confidence": 0.0, "latency_ms": 2100, "utterance": "...",
 "kind": "no_answer", "ask": "Product / Engineering", "reason": "not_covered"}
```

- `DebugEvent` (`type="debug"`, only with `--debug` or `--session-log`): `id`, `question`,
  `utterance`, `draft_say`, `draft_links` (each with `allowlisted`), `ask`, `critic_score`,
  `threshold`, `critic_passes`, `failed_checks`, `guard_reasons`, `outcome` (`card`, `no_answer`,
  `no_card`, `error`), `reason`, `timings`, `confidence_level` and `confidence_note` (omitted when
  empty), and `cached` (`true` when the card came from the answer cache; omitted when false).
- `StatusEvent` (`type="status"`): `message` and `state` (`info`, `listening`, `stopping`,
  `stopped`, `error`), for the window's status line.

New event types may be added, but existing fields never change meaning.

**Display transport.** In the terminal the components connect through in-process async iterators.
`--ui window` and `--ui browser` push the same event JSON over a local WebSocket
(`127.0.0.1`, random port, random per-run token in the page URL) to a static page. That socket is
the swappable display boundary: a native app or Deepgram Saga could connect to it instead of the
bundled page, without changing the engine.

### Import rule

- `engine/` never imports `capture/`, `display/` or `cli`.
- `capture/` and `display/` import only `events.py` from the package.
- Only `cli.py` wires the pieces together.

### Using the core without audio

The core takes a stream of speaker-labeled `TranscriptEvent`s and yields `CardEvent`s. It has no
dependency on audio, Deepgram, the terminal or environment variables. Keys and settings come in
through constructor arguments. That means tests (or another host app, such as Deepgram Saga later)
can feed it transcripts directly and render cards however they like.

### Not in v1

A native menu-bar app, system audio without BlackHole, calendar-based auto-start, and Saga
integration are possible future phases. They are not part of this version.

---

## Troubleshooting

**Error naming `DEEPGRAM_API_KEY` or `ANTHROPIC_API_KEY` at startup.** The key isn't set. Export it in the
same shell you run the tool from, or save it in Settings → Keys (see API keys above). `.env` files
are not read.

**"no system-audio input device matching 'BlackHole'".** BlackHole isn't installed or isn't visible
yet. Install it, log out and back in, and check `live-answer-assist --list-devices`. If you use a
different loopback device, pass `--system-device NAME`.

**Device sample-rate error on `--live`.** Set BlackHole 2ch (and the Multi-Output Device) to 48000 Hz
or 16000 Hz in Audio MIDI Setup.

**No cards appear.**
- Run with `-v` to see transcripts and pipeline decisions. Check that **customer** utterances show
  up. If only rep text appears, the meeting app isn't playing into the Multi-Output Device, or
  `--system-device` points at the wrong input.
- If you hear nothing, the Multi-Output Device doesn't include your headphones, or the primary device
  is wrong.
- Cards appear only for customer questions and requests. Small talk and statements get no card by
  design. A question whose card fails the allowlist, the commitment guard or the critic gets a
  "No approved answer" card (`-v` logs why; `--debug` shows the draft and score).
- In replay mode, check the WAV layout: the customer must be on channel 1 (or use a mono file).

**`semantic search off: install with …`.** The `semantic` extra isn't installed, so the app
uses keyword search only. Run `.venv/bin/pip install -e '.[semantic]'` (or pass `--no-semantic`
to silence the line). `semantic search loading in background` on the first start is normal; see
Semantic search.

**`--ui window` says the `ui` extra is missing.** Run `.venv/bin/pip install -e '.[ui]'`, or use
`--ui browser`.

**Ctrl-C doesn't stop it right away.** After Ctrl-C it prints `stopping…` and finishes any
network call in flight (for example fetching sources at startup). If it hasn't stopped within a
few seconds, press Ctrl-C again.

**Cards are slow.** `-v` logs per-card timings (writer, critic, total). The first start is slower
because docs pages are being fetched; later starts use `.cache/sources/`. Keep `WRITER_MODEL` and
`CRITIC_MODEL` on a fast model, and check your network to Deepgram and Anthropic.
