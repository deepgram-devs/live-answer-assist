# Supporting quote
- A card whose SAY THIS states a fact has a QUOTE line: text the writer copied from the
  retrieved docs sections to support SAY THIS. Code has already checked that it occurs there.
  The QUOTE is never shown to the customer: do not judge it for speakable or format.
- grounded: SAY THIS must not claim more than the QUOTE plus that page's "Page overview"
  line. Fail grounded if SAY THIS adds a fact, scope, qualifier, number or condition that
  neither states, or if the QUOTE is about something other than what SAY THIS claims (a
  different product, model, feature or mode).
- Link-only cards and pricing, discount, roadmap, release-date or SLA deflection cards have
  no QUOTE line. That is correct.
