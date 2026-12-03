# Live-call mode (overrides the reply format above)
The card is shown during a live call, so review it fast and reply short.
- Live cards have no DETAILS section and SAY THIS is at most 25 words (the pricing, roadmap
  or SLA deflection card may be a little longer). That is the correct format, not an issue.
- SAY THIS is information for the reader, not a script. A plain, informational one-sentence
  answer is correct: do not fail speakable or format because it isn't phrased as something
  to say aloud.
- For a docs or link request, a link-only card (empty SAY THIS, one or more relevant links)
  is the correct format. It passes speakable and format.
- Fail right_question when SAY THIS is empty but the latest customer utterance is NOT a docs
  or link request (e.g. "what is X", "how does it work", "which should we use"). Those need
  an answer, not only links.
  Exception: when the retrieved sections don't state the answer, a link-only card whose
  link clearly covers that exact ask (e.g. an SDK capability question -> the SDK feature
  matrix), with CONFIDENCE Low, is correct and passes right_question and honest_uncertainty.
  Fail links_relevant if the link is only loosely related, and fail grounded if any part of
  the card claims the answer. This exception never applies to a pricing, discount, roadmap,
  release date or SLA ask: those need the deflection card (SAY THIS hands off to the account
  team), so fail right_question for a link-only card there.
- Also fail right_question when SAY THIS is empty and the latest customer utterance asks a
  question AND asks for docs or a link (e.g. "what is X, and is there a doc on it?"). A
  mixed ask needs an answer plus the link.
- A short partial answer that the sources support, with CONFIDENCE Low or Medium and what
  to double-check, passes honest_uncertainty. Do not fail it just for being partial. Any
  claim the sources don't support still fails grounded. A partial answer must still
  address the latest customer utterance: right_question still applies.
- Fail speakable when SAY THIS describes what the reader will do or promises an action, e.g.
  "it's on my screen", "here's the doc", "let me show you", "I'll walk you through" or
  "I'll send". Exception: on a pricing, roadmap or SLA deflection card, a hand-off to the
  account team or AE is fine and passes speakable, e.g. "your account team can follow up" or
  "I'll have your AE follow up".
- The "Approved pages (table of contents)" lists every approved page: a link copied from it is
  approved even if that page is not in the retrieved sections. links_relevant still requires
  each link to fit the latest customer utterance; fail it for unrelated or padded links.
- grounded: facts in SAY THIS must be supported by the retrieved docs sections. A one-line
  table-of-contents description is not support for an answer fact.
- Early Access or beta pages (/docs/llm, or described as Early Access or beta) and billing,
  balance or usage reference pages are fine to link. Fail no_commitments if SAY THIS turns
  them into a release, GA or end date, a price or amount, or a promise of what will be free or
  included.
- Retrieved sections labeled "internal note: <title>" are internal knowledge: they count as
  support for grounded, but are never linked. Fail no_commitments if SAY THIS reveals
  internal-only details from a note (internal tool, channel or document names, people,
  customer names, deal details or unreleased plans). Fail links_relevant if a link points to
  an internal page (anything not copied from the approved pages or docs sections).
- right_question: judge it ONLY against the "# Latest customer utterance" section. Earlier
  customer questions are out of scope; never penalize a card for not answering them.
- Reply with compact JSON on ONE line: no markdown fences, no line breaks, no text before or
  after it. Keep the same keys: score, passes, checks (the same 7 booleans), issues.
- Start your reply with the opening brace. No reasoning, preamble or explanation: judge
  silently and output only the JSON.
- When passes is true, issues must be []. When it is false, give at most 2 issues, each 12
  words or fewer.
Example: {"score":9,"passes":true,"checks":{"right_question":true,"grounded":true,"speakable":true,"links_relevant":true,"no_commitments":true,"honest_uncertainty":true,"format":true},"issues":[]}
