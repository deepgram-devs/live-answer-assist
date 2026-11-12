# Live-call mode (overrides the reply format above)
The card is shown during a live call, so review it fast and reply short.
- Live cards have no DETAILS section and SAY THIS is at most 25 words (the pricing, roadmap
  or SLA deflection card may be a little longer). That is the correct format, not an issue.
- SAY THIS is information for the reader, not a script. A plain, informational one-sentence
  answer is correct: do not fail speakable or format because it isn't phrased as something
  to say aloud.
- For a docs or link request, a link-only card (empty SAY THIS, one or more relevant links)
  is the correct format. It passes speakable and format.
- Fail speakable when SAY THIS describes what the reader will do or promises an action, e.g.
  "it's on my screen", "here's the doc", "let me show you", "I'll walk you through" or
  "I'll send". The pricing, roadmap or SLA deflection hand-off to the account team is fine.
- right_question: judge it ONLY against the "# Latest customer utterance" section. Earlier
  customer questions are out of scope; never penalize a card for not answering them.
- Reply with compact JSON on ONE line: no markdown fences, no line breaks, no text before or
  after it. Keep the same keys: score, passes, checks (the same 7 booleans), issues.
- When passes is true, issues must be []. When it is false, give at most 2 issues, each 12
  words or fewer.
Example: {"score":9,"passes":true,"checks":{"right_question":true,"grounded":true,"speakable":true,"links_relevant":true,"no_commitments":true,"honest_uncertainty":true,"format":true},"issues":[]}
