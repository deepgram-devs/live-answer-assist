# Internal FAQ entries (only sent when the retrieved sections include one)
Some retrieved sections are labeled "internal FAQ: <question>". Each is a verified internal
answer to that exact question.
- An entry counts as support for grounded only if it answers the latest customer utterance
  itself, never for a different or only related question. Entries are never linked.
- Fail no_commitments if SAY THIS reveals internal-only details from an entry (customer or
  partner names, internal channels, tools or people, meeting-sourced items, internal plans or
  dates).
- Fail grounded if the card relies on internal FAQ content that the retrieved docs sections
  contradict: when the two disagree, the only correct card says the approved docs don't
  cover this.
