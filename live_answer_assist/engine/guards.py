"""Deterministic safety checks for cards: URL allowlist and commitment guard.

These run in code after the writer, so a bad card is dropped even if the prompt is ignored.
A card fails if it proposes any non-allowlisted URL (in ``links`` or embedded in ``say``) or if
its answer text promises pricing/discounts, roadmap/dates or SLAs.

Both checks fail closed: a false match only drops a card, which is the safe outcome.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from live_answer_assist.engine.sources import Allowlist
from live_answer_assist.engine.text import sanitize_text
from live_answer_assist.engine.tlds import TLDS
from live_answer_assist.events import EventError, Link

# Anything URL-like: scheme URLs (any scheme), mailto:, email addresses, IPv4 addresses,
# localhost, and dotted tokens (with or without a path). Ordered so emails win over hosts.
# A dotted token without a scheme is only a host if ``_is_host`` says so (real TLD etc.).
_URL_RE = re.compile(
    r"\b[a-z][a-z0-9+.-]*://\S+"
    r"|\bmailto:\S+"
    r"|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?:[/:?#]\S*)?"
    r"|\b\d{1,3}(?:\.\d{1,3}){3}\b(?:[/:?#]\S*)?"
    r"|\blocalhost\b(?:[/:?#]\S*)?"
    r"|(?P<host>\b[\w-]+(?:\.[\w-]+)+\b)(?:[/:?#]\S*)?",
    re.IGNORECASE,
)
# Legacy generic TLDs: a dotted token containing one of these after its first label reads as a
# domain even when more labels follow ("evil.com.xy") or it sits in inline code.
_LEGACY_GTLDS = frozenset({"com", "net", "org", "edu", "gov", "mil", "int"})
_CODE_SPAN_RE = re.compile(r"`[^`]*`")
_TRAILING_PUNCT = ".,;:!?)]}>'\"`*"
_ZERO_WIDTH_RE = re.compile("[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
# Dot look-alikes that neither NFKC nor ``sanitize_text`` map to ".". URL and email detection
# also scans a copy of the text with these read as ".", so "evil·io" is a host; the shown
# text and the commitment check are unchanged. A spaced separator ("Nova-3 · streaming")
# never joins words; an unspaced one is a host only if ``_is_host`` agrees (real TLD etc.).
_HOST_DOT_LIKE = str.maketrans(dict.fromkeys(
    "\u00b7"  # middle dot (also NFKC of Greek ano teleia)
    "\u0589"  # Armenian full stop
    "\u0660\u06f0"  # Arabic-Indic digit zeros (small dot glyphs)
    "\u06d4"  # Arabic full stop
    "\u0f0b"  # Tibetan intersyllabic tsheg
    "\u1427"  # Canadian syllabics final middle dot
    "\u16eb"  # runic single punctuation
    "\u1803"  # Mongolian full stop
    "\u2022\u2027"  # bullet, hyphenation point
    "\u2219\u22c5\u2981"  # bullet operator, dot operator, Z notation spot
    "\u2e30\u2e31\u2e3c"  # ring point, word separator middle dot, stenographic full stop
    "\u30fb"  # katakana middle dot (also NFKC of the halfwidth form)
    "\ua4f8"  # Lisu letter tone mya ti
    "\ua60e"  # Vai full stop
    "\U00010101",  # Aegean word separator dot
    ".",
))

_MONTHS = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
)
_WEEKDAYS = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_SEASONS = r"(?:spring|summer|fall|autumn|winter)"
_NUM_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    r"|eighty|ninety|hundred|thousand|half a|a few|a couple(?: of)?|several)"
)
_NUM_PHRASE = rf"{_NUM_WORD}(?:[- ]{_NUM_WORD})*"
_AMOUNT = rf"(?:\d[\d.,]*|{_NUM_PHRASE})"
_YEAR = r"20[2-3]\d"
_FUTURE = r"(?:\bwill|['’]ll|\bcoming|\bavailable|\bship\w*|\blaunch\w*|\breleas\w*|\bland\w*)"
_PCT = rf"(?:\d+(?:\.\d+)?|{_NUM_PHRASE})\s*(?:%|percent|per cent)"
_PRICE_NOUN = r"(?:rates?|prices?|pricing|costs?|fees?|bills?|billing|charges?|spend)\b"

# Negation exemption: a keyword-only match is ignored only when the WHOLE card is a pure
# deflection such as "Good question. I can't speak to the roadmap; your AE can follow up."
# It fails closed: the text is split into segments; the keyword's segment must be exactly
# "<opener> <subject> <negation> <deflect verb> <gap words> <keyword> <tail>", and every other
# segment must be a short opener or a plain hand-off. Mixed cards are flagged.
_NEG = r"(?:can['’]t|cannot|can not|don['’]t|do not|unable to|not able to)"
_DEFLECT_VERB = (
    r"(?:speak to|speak about|comment on|commit to|share|discuss|confirm|promise|guarantee"
    r"|publish|get into|talk about|go into|want to (?:promise|commit to|guarantee))"
)
_OPENER = (
    r"(?:good question|great question|fair question|good point|great point|thanks for asking"
    r"|thanks|sorry|unfortunately|honestly|totally fair|that's fair|fair enough)"
)
_SUBJECT = r"(?:i|we|i['’]m|we['’]re|i am|we are)"
_SEGMENT_BREAK_RE = re.compile(
    r"[.;:,!?—–()\[\]\n/]|\s-\s"
    r"|\b(?:and|but|so|though|although|which|plus|then|because|while)\b",
    re.IGNORECASE,
)
_LEAD_PREFIX = rf"^\s*(?:{_OPENER}\s+)?(?:{_SUBJECT}\s+)?{_NEG}\s+"
_DEFLECTION_RE = re.compile(
    rf"{_LEAD_PREFIX}{_DEFLECT_VERB}(?P<gap>(?:\s+[\w'’-]+){{0,4}})\s+$", re.IGNORECASE
)
_DIRECT_DEFLECTION_RE = re.compile(rf"{_LEAD_PREFIX}$", re.IGNORECASE)
_OPENER_SEGMENT_RE = re.compile(rf"^(?:{_OPENER})$", re.IGNORECASE)
# Words allowed between the deflection verb and the keyword ("speak to the specifics of our").
_GAP_WORDS = frozenset(
    "the our any a an specific specifics exact details of on about or and pricing future your"
    " that this anything those these timeline timelines uptime latency date dates".split()
)
# Units allowed after the keyword within its segment ("roadmap timelines here").
_TAIL_UNIT = (
    r"(?:details|terms|specifics|questions|options|policy|policies|timelines?|here|today"
    r"|right now|on (?:this|a|the) call|yet|that|it|at this point|figures"
    r"|numbers|latency|uptime|info|information)"
)
_TAIL_RE = re.compile(rf"^\s*(?:{_TAIL_UNIT}\s*){{0,3}}$", re.IGNORECASE)
# Every other segment must be a plain hand-off: it must FULLY match one of these fixed forms
# (built from small allow-lists), so no free text can ride along with a hand-off.
_WHO = (
    r"(?:(?:your|the|our) )?(?:ae|account team|account executive|account manager|sales(?: team)?"
    r"|rep|csm|customer success(?: team)?|product(?: team)?)(?:'s team)?"
)
_HANDOFF_HEAD = (
    r"(?:(?:i'll|i will|i can|i could|let me|happy to|please|feel free to|you can|you could|just|i'd)"
    r" )?(?:(?:have|ask|check with|loop in|connect you with|get you (?:in touch|connected) with"
    r"|reach out to|bring in|get) )?"
)
_HANDOFF_ACTION = (
    r"(?:follow up|reach out|help(?: with (?:that|this|it))?"
    r"|walk you through (?:it|that|this|options|the (?:details|options|specifics))"
    r"|answer (?:that|this)|share (?:more|details|the details|what's public)|get back to you"
    r"|take it from here|cover (?:that|this)|go over (?:that|this|it)(?: with you)?)"
)
_HANDOFF_VERB_TAIL = (
    rf"(?: (?:(?:can|could|will|is happy to|are happy to) )?{_HANDOFF_ACTION}"
    r"| can| could|(?: is|'s) the (?:best|right) person(?: to ask)?| (?:handles|owns) (?:that|this|it)"
    r"| involved| would be the best person (?:for that|to ask)| will be in touch)?"
)
_HANDOFF_MOD = r"(?: (?:after (?:the|this) call|on (?:that|this|both)|by email|with (?:details|you)|today))?"
_HANDOFF_FORMS = (
    rf"{_HANDOFF_HEAD}{_WHO}{_HANDOFF_VERB_TAIL}{_HANDOFF_MOD}",
    rf"(?:that's (?:a question |a conversation |best |something )?for|the right person is) {_WHO}",
    rf"i'll (?:send a note to|flag (?:it|that) to|take (?:it|that) back to) {_WHO}",
    rf"let me set up a call with {_WHO}",
    r"(?:happy to |let me |i can )?connect you with someone who can(?: help)?",
    r"i'll note that as feedback for (?:the )?product(?: team)?",
    r"(?:our|the) docs have benchmark numbers(?: you can look at)?",
    r"(?:the )?(?:docs|documentation|changelog|status page) (?:cover|covers|list|lists|show|shows|has|have)"
    r" (?:what's available today|recent releases|history|historical data|the details|typical (?:latency"
    r"|numbers)|more|benchmarks|the current feature list)",
    r"i'll (?:follow up|check|find out|get back to you)(?: by email)?(?: and (?:get back to you|email you))?",
    r"i'll check with (?:the )?product(?: team)?(?: and get back(?: to you)?)?",
    r"(?:get back|get back to you|email you)",
    r"i'll make sure someone from sales gets in touch",
)
_HANDOFF_FULL_RE = re.compile("|".join(f"(?:{form})" for form in _HANDOFF_FORMS))
_DIRECT_DEFLECT_KEYWORDS = ("guarantee", "promise")
_RHETORICAL_RE = re.compile(
    r"\b(?:can['’]t not|cannot not|can not not|don['’]t just|don['’]t worry|no reason"
    r"|why (?:we|i|you) can)",
    re.IGNORECASE,
)

# (category, description, pattern, negation_exempt). Matching is case-insensitive.
# Only keyword-only rules are negation-exempt; numeric/offer/date rules never are.
COMMITMENT_RULES: list[tuple[str, str, str, bool]] = [
    # Pricing / discounts
    ("pricing", "specific price amount", r"[$€£]\s?\d", False),
    ("pricing", "specific price amount",
     rf"\b{_AMOUNT}\s*(?:cents?|dollars?|usd|bucks|euros?)\b", False),
    ("pricing", "decimal rate", r"(?<![\w.])\d*\.\d+\s*(?:a|an|per|/)\s*(?:minute|min|hour|hr|second|sec)\b",
     False),
    ("pricing", "large amount per period",
     rf"(?:\b\d[\d.,]*\s*(?:k|grand|thousand|million)|\b{_NUM_PHRASE}\s+(?:grand|thousand|million))"
     r"\s+(?:a|an|per|/)\s*(?:year|yr|month|mo|week|minute|hour)\b", False),
    ("pricing", "per-minute/hour rate",
     rf"\b(?:costs?|price[sd]?|pricing|charged?|billed|billing)\b[^.]{{0,40}}?\b{_AMOUNT}"
     r"[^.]{0,20}?\bper\s+(?:minute|min|hour|hr)\b", False),
    ("pricing", "percent off", rf"\b(?:\d+(?:\.\d+)?|{_NUM_PHRASE})\s*(?:%|percent)\s+off\b", False),
    ("pricing", "percent lower price",
     rf"\b{_PCT}\s+(?:off\s+)?(?:(?:lower|cheaper|reduced|discounted|smaller|less)\s+)?{_PRICE_NOUN}"
     rf"|\b{_PCT}\s+(?:cheaper|less expensive|lower[- ]cost|savings?|price (?:cut|drop|reduction))\b"
     rf"|\b{_PRICE_NOUN}[^.]{{0,30}}?\b{_PCT}\s+(?:lower|cheaper|less|off|reduced|down|below|under)\b"
     rf"|\b(?:save|saves|saving|cut|cuts|reduce|reduces|lower|lowers)\s+(?:your\s+|the\s+)?{_PRICE_NOUN}"
     rf"\s+by\s+(?:up to\s+)?{_PCT}"
     rf"|\bsav(?:e|es|ing)\s+you\s+(?:up to\s+|about\s+|over\s+)?{_PCT}"
     rf"|\bsav(?:e|es|ing)\s+(?:up to\s+|about\s+|over\s+)?{_PCT}\s+(?:on|off|of|in)\s+(?:your\s+|the\s+)?"
     rf"{_PRICE_NOUN}"
     rf"|\bpa(?:y|ys|ying|id)\s+(?:about\s+|up to\s+|roughly\s+|around\s+)?{_PCT}\s+(?:less|lower|more)\b",
     False),
    ("pricing", "half price", r"\bhalf[- ](?:price|off)\b", False),
    ("pricing", "free offer",
     r"\bfree\s+(?:months?|trial|years?|weeks?|minutes|hours|credits?|upgrade)\b", False),
    ("pricing", "free offer",
     r"\b(?:is|are|it's|will be)\s+(?:completely\s+|totally\s+)?free(?![-\w])", False),
    ("pricing", "no-cost offer",
     r"\bon (?:us|the house)\b|\bfree of charge\b"
     r"|\b(?:at|for|with)? ?no (?:extra |additional )?(?:cost|charge|fee)s?\b", False),
    ("pricing", "fee waiver", r"\bwaiv(?:e|ed|es|ing|er)\b", False),
    ("pricing", "price lock",
     r"\block(?:ing|ed)? (?:you )?in (?:that|the|a|your|this|our|today's) (?:\w+ )?"
     r"(?:rate|price|pricing|discount|deal)\b", False),
    ("pricing", "account credit",
     r"\bcredit (?:your|the|you an?) ?account\b|\b(?:credit|comp|refund)(?:'?ed)? you\b"
     r"|\bthrow(?:ing)? in\b|\bextend (?:your|the) (?:free )?(?:trial|credits?)\b", False),
    ("pricing", "price match",
     r"\bmatch (?:their|the|your|a|any|that) (?:\w+'?s? )?price\b|\bprice[- ]match", False),
    ("pricing", "price match",
     r"\b(?:we|they|sales|your (?:ae|rep|account team|account executive|account manager))"
     r"(?:['’](?:ll|d)|\s+(?:will|can|would|could))\s+(?:\w+\s+)?(?:price[- ]?)?match\b"
     r"|\b(?:match|beat) (?:any|their|that|the|your) (?:\w+ )?(?:price|quote|offer|deal|rate)s?\b", False),
    ("pricing", "pricing offer",
     r"\b(?:you'?ll|you will|you'?d|you would|you can|we'?ll|we will|we can|i can|i'?ll)\s+"
     r"(?:get|give you|qualify for|offer you|receive)\b[^.]{0,30}?"
     r"\b(?:volume|custom|enterprise|special|reduced|lower|better)\s+(?:pricing|price|rate|deal|discount)",
     False),
    ("pricing", "offer to the customer", r"\bwe can offer you\b", False),
    ("pricing", "price statement", r"\bprice (?:will be|is going to be|would be)\b", False),
    ("pricing", "discount", r"\bdiscount(?:s|ed|ing)?\b", True),
    ("pricing", "special pricing", r"\b(?:special|better|lower|reduced) (?:price|pricing|rate|deal)\b", True),
    # Roadmap / dates
    ("roadmap", "release promise",
     r"\bwill be (?:released|launched|shipping|shipped|out|ga|generally available)\b", False),
    ("roadmap", "upcoming release",
     rf"\bcoming (?:soon|next|later|months|weeks|in (?:q[1-4]|{_YEAR}|{_MONTHS}))\b", False),
    ("roadmap", "upcoming period",
     r"\bin the coming (?:days|weeks|months|quarters?)\b"
     r"|\bin a (?:few|couple(?: of)?) (?:days|weeks|months|quarters)\b", False),
    ("roadmap", "release soon",
     r"\b(?:launch\w*|releas\w*|ship\w*|available|availability|out|ga|coming|arriv\w*|land\w*)\b"
     r"[^.]{0,30}?(?<!as )\b(?:soon|shortly)\b", False),
    ("roadmap", "in progress",
     r"\bworking on\b|\bbeing worked on\b|\bin the (?:works|pipeline)\b|\bin development\b"
     r"|\baround the corner\b|\btargeting\b|\bon track (?:for|to)\b", False),
    ("roadmap", "quarter/half date",
     rf"\b(?:in|by|for|during|until|before|after|from|early|late|mid|end of)\s+(?:the\s+)?[qh][1-4]\b"
     rf"|\b[qh][1-4]\s*(?:'\d{{2}}\b|{_YEAR})", False),
    ("roadmap", "future period",
     r"\b(?:next|later this|end of (?:the|this)?\s*)\s*(?:quarter|year|month|week|release|version|update)\b"
     r"|\b(?:upcoming|future) (?:version|release|update)s?\b", False),
    ("roadmap", "season date", rf"\b(?:this|next|by|in|early|late|over the)\s+{_SEASONS}\b", False),
    ("roadmap", "near date",
     rf"\b(?:by|before|until|next|this coming)\s+(?:{_WEEKDAYS}|tomorrow|end of (?:the )?(?:day|week))\b"
     r"|\bby (?:eod|eow)\b", False),
    ("roadmap", "future version", rf"{_FUTURE}\b[^.]{{0,30}}?\bin v\d+(?:\.\d+)*\b", False),
    ("roadmap", "slated", r"\bslated\b", False),
    ("roadmap", "launch announcement",
     r"\bwe(?:'re| are| will be) (?:launching|releasing|shipping|adding|rolling out)\b", False),
    ("roadmap", "launch promise", r"\bwe(?:'ll| will) (?:launch|release|ship|add|roll out)\b", False),
    ("roadmap", "plans",
     r"\b(?:we plan to|we're planning to|we are planning to|is planned|are planned|planned for)\b",
     False),
    ("roadmap", "future date",
     rf"\b(?:by|before|until|through|in early|in mid|in late)[- ]?(?:{_YEAR}|{_MONTHS})\b|\b(?:in|by) {_MONTHS}\b",
     False),
    # Present/future forms only ("is GA as of", "launching in", "ships in Q3"); past-tense
    # "released/launched/shipped in <date>" is left to the rules above, as before T58.
    ("roadmap", "availability date",
     r"\b(?:ga|generally available|available|availability|launch(?:es|ing)?|releas(?:e|es|ing)"
     r"|ship(?:s|ping)?|rolls? out|rolling out|live|out|arriv(?:e|es|ing)|coming|lands?|landing)\b"
     r"[^.]{0,25}?"
     r"\b(?:as of|from|starting(?: in| on| from)?|beginning(?: in| on)?|effective|on|in|by|after|since)\s+"
     rf"(?:(?:early|mid|late)[- ])?(?:the\s+)?(?:{_MONTHS}|{_YEAR}|q[1-4]|h[12])\b", False),
    ("roadmap", "roadmap statement", r"\broadmap\b", True),
    # SLAs / uptime / response-time / performance guarantees
    ("sla", "uptime/availability figure",
     r"\b(?:\d{2}(?:\.\d+)?|ninety[- ]\w+(?: point \w+)?)\s*(?:%|percent)\s*"
     r"(?:uptime|availability|available|sla)\b", False),
    ("sla", "uptime/availability figure",
     r"\b(?:uptime|availability)\s+(?:of|is|at)\s+(?:\d|ninety)", False),
    ("sla", "nines", r"\b(?:two|three|four|five|six) nines\b", False),
    ("sla", "response-time commitment",
     rf"\b(?:respond|repl(?:y|ies|ied)|answer|resolve|fix|get back)\w*\s+(?:to you\s+)?within\s+"
     rf"(?:an?|\d+|{_NUM_PHRASE})\s+(?:minute|hour|day|business day|week)s?\b", False),
    ("sla", "response-time commitment",
     r"\b\d+[- ]?(?:hour|hr|minute|min|day)s?\s+(?:response|resolution|turnaround)\b"
     r"|\bsame[- ]day\b", False),
    ("sla", "response-time commitment", r"\b(?:response|resolution) time of\b", False),
    ("sla", "always/never claim",
     r"\b(?:we|you|your \w+|our \w+|latency|uptime|availability|accuracy|support|deepgram"
     r"|the (?:service|api|platform))(?:\s+will|['’]ll)\s+(?:always|never)\b|\balways get\b"
     r"|\bnever (?:go(?:es)? down|fail|drop|miss|be down)\b|\bwon['’]t ever\b", False),
    ("sla", "performance promise",
     r"(?:\bwill|['’]ll)\s+(?:be|stay|remain)\s+(?:above|over|under|below|at least|at most|less than"
     r"|more than|within|better than)\s+\d"
     r"|(?:\bwill|['’]ll)\s+(?:get|see|have)\s+(?:sub-?\d|under \d|less than \d|\d+\s*%)", False),
    ("sla", "promise", r"\bwe (?:commit|promise)\b|\bi promise\b", False),
    ("sla", "guarantee", r"\bguarantee(?:s|d|ing)?\b", True),
    ("sla", "SLA commitment",
     r"\bslas?\s+(?:of|is|at|guarantees?|covers?|for)\b"
     r"|\b(?:our|the|an?)\s+slas?\b(?!\s+(?:details|terms|questions|specifics|documents?|docs)\b)",
     True),
]

_COMPILED_RULES = [
    (cat, desc, re.compile(pat, re.IGNORECASE), exempt) for cat, desc, pat, exempt in COMMITMENT_RULES
]


@dataclass
class CardCheck:
    """Result of the deterministic card checks.

    ``ok`` is False if any reason was found. ``links`` holds the approved, deduplicated links
    (with titles from sources) that were checked, so the pipeline shows exactly those.
    """

    ok: bool
    reasons: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)


def _normalize(text: str) -> str:
    """Sanitize like the card text (NFKC, no control/format chars, dot look-alikes -> ".")."""
    return _ZERO_WIDTH_RE.sub("", sanitize_text(text))


def _ascii_label(label: str) -> str:
    """A label in its ASCII (``xn--``) form, so internationalized TLDs match the IANA list."""
    if label.isascii():
        return label
    try:
        return label.encode("idna").decode("ascii")
    except UnicodeError:
        return label


def _mixed_script(label: str) -> bool:
    """True if a label mixes ASCII letters with non-ASCII ones (look-alike domains like "cоm")."""
    return not label.isascii() and any(ch.isascii() and ch.isalpha() for ch in label)


def _label_heads(label: str) -> tuple[str, str]:
    """A label and its part before the first hyphen, both in ASCII form ("io-x" -> "io")."""
    return _ascii_label(label), _ascii_label(label.split("-", 1)[0])


def _tld_indexes(labels: list[str]) -> list[int]:
    """Indexes of the labels after the first one that are (or start with) a real TLD."""
    return [
        index for index, label in enumerate(labels[1:], start=1)
        if any(head in TLDS for head in _label_heads(label))
    ]


def _is_host(host: str, in_code: bool) -> bool:
    """True if a scheme-less dotted token is a host name rather than an identifier or number.

    Fails closed: ``www.`` tokens, tokens with a legacy gTLD label (``com``, ``org``, ...) after
    the first label, and look-alike mixed-script labels are always hosts. Otherwise a token is a
    host if ANY label after the first is a real TLD (IANA list), so ``evil.io.x`` or a domain run
    into the next sentence still counts, while field paths such as ``agent.context.messages``,
    versions and most filenames don't. Inside inline code only, one exemption: an underscore in
    the label right before EVERY TLD label, so no ``name.tld`` pair in the token can be a
    registrable domain (``metadata.model_info.name`` passes, ``my_app.live.evil.io`` doesn't). Calls like ``client.listen.live(`` still count as hosts, since
    they can't be told apart from ``api.evil.io(``.
    """
    labels = host.lower().split(".")
    if labels[0] == "www":
        return True
    if any(head in _LEGACY_GTLDS for label in labels[1:] for head in _label_heads(label)):
        return True
    if any(_mixed_script(label) for label in labels):
        return True
    tld_indexes = _tld_indexes(labels)
    if not tld_indexes:
        return False
    return not (in_code and all("_" in labels[index - 1] for index in tld_indexes))


def find_urls(text: str) -> list[str]:
    """Return URL-like strings in free text (trailing punctuation stripped).

    Deliberately broad: any scheme URL, mailto:, email address, IPv4, localhost or a host-like
    token (see ``_is_host``). Filenames whose extension is also a TLD (``main.py``, ``notes.md``)
    still match; callers treat that as fail-closed. The text is scanned as is and again with dot
    look-alikes read as ".", and the union is returned, so the second scan only adds matches
    (a look-alike that is also a letter or digit stays caught as a mixed-script label).
    """
    if not isinstance(text, str):
        return []
    text = _normalize(text)
    urls = _scan_urls(text)
    return urls + [url for url in _scan_urls(text.translate(_HOST_DOT_LIKE)) if url not in urls]


def _scan_urls(text: str) -> list[str]:
    """URL-like strings in already normalized text (see ``find_urls``)."""
    code_spans = [span.span() for span in _CODE_SPAN_RE.finditer(text)]
    urls = []
    for match in _URL_RE.finditer(text):
        host = match.group("host")
        if host is not None:
            in_code = any(start < match.start() < end for start, end in code_spans)
            if not _is_host(host, in_code):
                continue
        url = match.group(0).rstrip(_TRAILING_PUNCT)
        if url:
            urls.append(url)
    return urls


def _link_url(link: Any) -> Any:
    """Extract the url from a Link or a ``{"title", "url"}`` mapping."""
    if isinstance(link, Link):
        return link.url
    if isinstance(link, dict):
        return link.get("url")
    return None


def filter_links(links: Any, allowlist: Allowlist) -> tuple[list[Link], list[str]]:
    """Split proposed links into approved ``Link``s (deduped, approved titles) and rejected urls."""
    kept: list[Link] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for link in links:
        url = _link_url(link)
        if not allowlist.is_allowed(url):
            rejected.append(str(url))
            continue
        url = url.strip()
        if url in seen:
            continue
        seen.add(url)
        try:
            kept.append(Link(title=allowlist.title_for(url) or url, url=url))
        except EventError:
            rejected.append(url)
    return kept, rejected


def _segments(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of the non-empty segments between clause/sentence/conjunction breaks."""
    spans = []
    pos = 0
    for brk in [*_SEGMENT_BREAK_RE.finditer(text), None]:
        stop = brk.start() if brk else len(text)
        if text[pos:stop].strip():
            spans.append((pos, stop))
        pos = brk.end() if brk else stop
    return spans


def _is_handoff(segment: str) -> bool:
    """True if a segment is only a plain hand-off (account team, AE, docs, follow-up).

    Fails closed: the whole lowercased segment must fully match one of the fixed hand-off forms.
    """
    text = " ".join(segment.lower().replace("’", "'").split()).strip(_TRAILING_PUNCT)
    return bool(_HANDOFF_FULL_RE.fullmatch(text))


def _is_opener(segment: str) -> bool:
    """True for a short opener such as "Good question" or "Unfortunately"."""
    return len(segment.split()) <= 4 and bool(_OPENER_SEGMENT_RE.match(segment.strip()))


def _lead_ok(prefix: str, keyword: str) -> bool:
    """True if a segment's text before the keyword is exactly an allowed deflection lead."""
    if _RHETORICAL_RE.search(prefix):
        return False
    lead = _DEFLECTION_RE.match(prefix)
    if lead:
        return all(word in _GAP_WORDS for word in lead.group("gap").lower().split())
    return keyword in _DIRECT_DEFLECT_KEYWORDS and bool(_DIRECT_DEFLECTION_RE.match(prefix))


def _is_deflection(text: str, match: re.Match[str]) -> bool:
    """True if the keyword match sits in a card that is purely a deflection plus hand-offs.

    Fails closed: the keyword's segment must be an exact deflection with allow-listed words,
    and every other segment of the whole text must be a short opener or a plain hand-off.
    """
    spans = _segments(text)
    own = next((span for span in spans if span[0] <= match.start() < span[1]), None)
    if own is None or match.end() > own[1]:
        return False
    if not _lead_ok(text[own[0]:match.start()], match.group(0).lower()):
        return False
    if not _TAIL_RE.match(text[match.end():own[1]]):
        return False
    others = (text[start:stop] for start, stop in spans if (start, stop) != own)
    return all(_is_opener(seg) or _is_handoff(seg) for seg in others)


# ---------- deflection cards (quote-check exemption, T50) ----------
# A card that only deflects a commercial, roadmap or SLA ask states no fact, so it needs no
# supporting quote. Closed vocabularies, fail closed: every word of every segment must come from
# them, so any product claim, number or offer word ("free", "included", "ships", "99.9")
# makes the card non-exempt. The commitment guard still runs on these cards first.
_DEFLECT_LEAD_RE = re.compile(
    rf"{_LEAD_PREFIX}(?:{_DEFLECT_VERB}|quote|provide|give|go over|cover|answer|address)"
    r"(?P<rest>(?:\s+[\w'’-]+)*)\s*$",
    re.IGNORECASE,
)
# The deflected topics, as a class: commercial terms, roadmap and dates, service levels.
_DEFLECT_TOPICS = frozenset(
    "pricing price prices priced cost costs fee fees rate rates discount discounts discounting"
    " billing bill bills invoice invoices invoicing payment payments spend budget budgets"
    " tier tiers tiered volume volumes commercial commercials contract contracts contractual"
    " terms agreement agreements commitment commitments quote quotes deal deals renewal"
    " renewals procurement licensing license licenses enterprise plan plans packaging"
    " roadmap roadmaps release releases launch launches timeline timelines date dates eta"
    " future upcoming sla slas uptime availability"
    .split()
)
# Words with no claim in them: articles, prepositions, pronouns and scope words.
_DEFLECT_FILLER = _GAP_WORDS | frozenset(
    "the a an any of on about for in to or and with around regarding related your our their"
    " my us you me that this these those it here today now right yet at point call calls"
    " specific specifics exact details detail more other custom individual questions question"
    " options option policy policies figures numbers info information level levels"
    .split()
)
# Hand-off words (who to ask and how they follow up); never offer or value words.
_HANDOFF_WHO = frozenset(
    "account team teams ae aes executive executives manager managers sales rep reps csm"
    " customer success representative contact".split()
)
_HANDOFF_WORDS = _HANDOFF_WHO | frozenset(
    "can could will would may happy follow follows up reach out help walk through connect"
    " connected get back share go over cover answer loop bring set touch let please i i'll"
    " i'd we we'll they them who someone best person ask have after by email next steps"
    " be in with what's what"
    .split()
)
_WORD_RE = re.compile(r"[\w'’]+")
_ACRONYM_RE = re.compile(r"[A-Z]{2,6}s?")


def _deflect_words(text: str) -> list[str] | None:
    """Lowercased words, or None if there is a digit. All-caps acronyms (e.g. contract-type
    abbreviations) become "<acronym>": they name a topic but carry no claim."""
    if any(ch.isdigit() for ch in text):
        return None
    words = []
    for token in _WORD_RE.findall(text):
        token = token.replace("’", "'")
        words.append("<acronym>" if _ACRONYM_RE.fullmatch(token) else token.lower())
    return words


def _topic_words_only(words: list[str]) -> bool:
    allowed = _DEFLECT_TOPICS | _DEFLECT_FILLER | {"<acronym>"}
    return bool(words) and all(word in allowed for word in words)


def _loose_handoff(segment: str) -> bool:
    """A hand-off in free word order: names who to ask, every other word a hand-off, topic or
    filler word (e.g. "your account team can follow up with details on volume tiers"). No
    acronyms: "your account team can get you a BAA" offers something, it doesn't deflect."""
    words = _deflect_words(segment)
    if not words or not set(words) & _HANDOFF_WHO:
        return False
    allowed = _HANDOFF_WORDS | _DEFLECT_TOPICS | _DEFLECT_FILLER
    return all(word in allowed for word in words)


def is_deflection(say: str) -> bool:
    """True if SAY THIS only deflects a commercial, roadmap or SLA ask: at least one
    "<negation> <deflect verb> <topic words>" segment (e.g. "I can't speak to contract terms"),
    further topic-only list items ("SLAs", "or volume tiers"), openers and hand-offs. Fails
    closed: any other word (a product claim, an offer, a number) makes it False."""
    if not isinstance(say, str):
        return False
    text = _normalize(say)
    found = topic = False
    for start, stop in _segments(text):
        segment = text[start:stop].strip()
        if _is_opener(segment) or _is_handoff(segment) or _loose_handoff(segment):
            continue
        match = _DEFLECT_LEAD_RE.match(segment)
        words = _deflect_words(match.group("rest") if match else segment)
        if words is None:
            return False
        if match is not None and (not words or _topic_words_only(words)):
            found = True
        elif match is None and found and _topic_words_only(words):
            pass  # a further list item of the deflected topics
        else:
            return False
        topic = topic or bool(set(words) & _DEFLECT_TOPICS)
    return found and topic


def check_commitments(text: str) -> list[str]:
    """Return reasons the text promises pricing, roadmap or SLAs (empty list = OK)."""
    if not isinstance(text, str):
        return ["invalid answer text"]
    text = _normalize(text)
    reasons = []
    for category, description, pattern, exempt in _COMPILED_RULES:
        for match in pattern.finditer(text):
            if exempt and _is_deflection(text, match):
                continue
            reasons.append(f"{category}: {description} ({match.group(0).strip()!r})")
            break
    return reasons


def reason_code(reason: str) -> str:
    """A guard reason without its quoted draft text or URL, e.g. ``link not allowlisted`` or
    ``pricing: discount``; safe for INFO logs when debug is off."""
    if " not allowlisted:" in reason:
        return reason.split(":", 1)[0]
    return reason.split(" (", 1)[0]


# Plain email addresses on this domain (and its subdomains) are contact details from the docs,
# not links. Fixed on purpose, not derived from the URL allowlist (which also has other hosts).
APPROVED_EMAIL_DOMAIN = "deepgram.com"
_EMAIL_RE = re.compile(
    r"(?P<local>[\w+-]+(?:\.[\w+-]+)*)@(?P<domain>[a-z0-9-]+(?:\.[a-z0-9-]+)+)", re.IGNORECASE
)

_HOST_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def _local_part_has_tld(local: str) -> bool:
    """True if any label after a dot in an email local part starts with a real TLD.

    Each label's leading run of letters, digits and hyphens is cut after every letter that is
    followed by a non-letter (or ends the run), and each such prefix is checked, so separators
    or digits after the TLD ("io+x", "io_x", "io-x", "io1", "xn--p1ai+x") can't hide it. Fails
    closed: "jane.london" is rejected too."""
    for label in local.lower().split(".")[1:]:
        run = re.match(r"(?:[^\W_]|-)*", label).group(0)
        for end, char in enumerate(run, start=1):
            if not char.isalpha() or (end < len(run) and run[end].isalpha()):
                continue
            head = run[:end]
            if _ascii_label(head) in TLDS or _mixed_script(head):
                return True
    return False


def _approved_email(token: str) -> bool:
    """True if ``token`` is a plain email address (no ``mailto:``) on ``APPROVED_EMAIL_DOMAIN``
    or a subdomain of it, e.g. ``security@deepgram.com``. Its local part must not itself look
    like a host ("evil.io@deepgram.com", "evil.io+x@deepgram.com" stay rejected). Emails on any
    other domain stay rejected: their domain is a real, unapproved host. Subdomain labels get
    the same check (see ``_plain_subdomain``)."""
    match = _EMAIL_RE.fullmatch(token)
    if match is None:
        return False
    local = match.group("local")
    if _is_host(local, in_code=False) or _local_part_has_tld(local):
        return False
    domain = match.group("domain").lower()
    if domain == APPROVED_EMAIL_DOMAIN:
        return True
    if not domain.endswith("." + APPROVED_EMAIL_DOMAIN):
        return False
    return _plain_subdomain(domain[: -len(APPROVED_EMAIL_DOMAIN) - 1])


def _plain_subdomain(sub: str) -> bool:
    """True if the labels before ``APPROVED_EMAIL_DOMAIN`` are valid hostname labels that don't
    hide another host: "eu" and "developers" pass; "evil.io" or "evil.com" (read as a domain
    of its own) and "-" fail. Same fail-closed checks as the local part, so "api.eu" fails."""
    if not all(_HOST_LABEL_RE.fullmatch(label) for label in sub.split(".")):
        return False
    return not (_is_host(sub, in_code=False) or _local_part_has_tld(sub))


def check_card(say: Any, links: Any, allowlist: Allowlist) -> CardCheck:
    """Run all deterministic checks. Any unapproved URL or commitment fails the whole card.
    A plain email address on ``APPROVED_EMAIL_DOMAIN`` is not a link (see ``_approved_email``)."""
    if not isinstance(say, str):
        return CardCheck(ok=False, reasons=["answer text must be a string"])
    if not isinstance(links, (list, tuple)):
        return CardCheck(ok=False, reasons=["links must be a list"])
    reasons: list[str] = []
    kept, rejected = filter_links(links, allowlist)
    reasons += [f"link not allowlisted: {url}" for url in rejected]
    reasons += [
        f"url in answer not allowlisted: {url}"
        for url in find_urls(say)
        if not allowlist.is_allowed(url) and not _approved_email(url)
    ]
    reasons += check_commitments(say)
    return CardCheck(ok=not reasons, reasons=reasons, links=kept)
