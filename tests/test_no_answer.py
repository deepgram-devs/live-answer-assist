"""T28: "No approved answer — ask: <team>" redirect cards (mocked LLM, real guards).

A no_answer card is shown when the writer drafted a real card (not NO_CARD) but no safe card
can be shown. It carries only the redacted question line and a team from the fixed list.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.display.terminal import render_card as render_terminal
from live_answer_assist.engine.answer import (
    CardPipeline,
    Prompts,
    is_not_covered,
    load_prompts,
    parse_card,
)
from live_answer_assist.engine.core import Core, aiter_events
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.llm import LlmResult
from live_answer_assist.engine.routing import (
    DEFAULT_TEAM,
    DEFAULT_TEAMS,
    ROUTING_HEADER,
    Routing,
    RoutingError,
    Team,
)
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.events import CardEvent, EventError, Link, TranscriptEvent, parse_event
from live_answer_assist.profiles import ProfileError, load_profile
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, is_redirect
from tests.test_cli import _replay_args, _restore_logging, fakes, keys  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
PROFILES = REPO / "profiles"
DIAR = "https://developers.deepgram.com/docs/diarization"
EVIL = "https://evil.example.com/secret-pricing"
WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
UTTERANCE = "Why does Nova-3 sometimes drop filler words in Japanese?"


def card_text(say: str, links: str = "", ask: str | None = "Research",
              question: str = "Why does Nova-3 drop Japanese filler words?") -> str:
    """Live-format writer output; ask=None leaves out the ASK line."""
    text = (f"QUESTION: {question}\nSAY THIS: {say}\nLINKS:\n{links}\n"
            "CONFIDENCE: Low — check with the team")
    return text if ask is None else text + f"\nASK: {ask}"


def _is_writer(call: LlmCall) -> bool:
    return instructions_text(call.system) == WRITER_SYS


def _llm(writer, critic=critic_json()) -> FakeLlm:
    def handler(call: LlmCall):
        reply = writer if _is_writer(call) else critic
        if isinstance(reply, BaseException):
            raise reply
        return reply

    return FakeLlm(handler=handler)


@pytest.fixture(scope="module")
def checker():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    return lambda say, links: check_card(say, links, allowlist)


def _pipeline(llm: FakeLlm, checker, **kw) -> CardPipeline:
    return CardPipeline(llm, knowledge_text="(toc)",
                        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
                        checker=checker, **kw)


def _run(pipe: CardPipeline, utterance: str = UTTERANCE):
    return asyncio.run(pipe.run(f"[Customer] {utterance}", utterance))


def _roles(llm: FakeLlm) -> list[str]:
    return ["writer" if _is_writer(c) else "critic" for c in llm.calls]


# ---------- events ----------

def test_card_kind_and_ask_default_and_round_trip() -> None:
    card = CardEvent(id="a", question="q", say="s")
    assert (card.kind, card.ask) == ("answer", "")
    redirect = CardEvent(id="b", question="q?", kind="no_answer", ask="Research")
    for event in (card, redirect):
        assert CardEvent.from_json(event.to_json()) == event
        assert parse_event(event.to_json()) == event


def test_old_card_json_without_kind_or_ask_still_parses() -> None:
    old = {"type": "card", "v": 1, "id": "x", "question": "q", "say": "s",
           "links": [{"title": "T", "url": DIAR}], "confidence": 0.9, "latency_ms": 10.0,
           "utterance": "u"}
    card = CardEvent.from_json(json.dumps(old))
    assert (card.kind, card.ask) == ("answer", "")


@pytest.mark.parametrize("kind", ["", "NO_ANSWER", "redirect", None, 1])
def test_unknown_kind_rejected(kind) -> None:
    with pytest.raises(EventError, match="kind"):
        CardEvent(id="x", question="q", kind=kind)


def test_ask_must_be_a_string() -> None:
    with pytest.raises(EventError, match="ask"):
        CardEvent(id="x", question="q", ask=None)


@pytest.mark.parametrize("extra", [{"say": "draft"}, {"links": [Link("T", DIAR)]}])
def test_no_answer_card_cannot_carry_say_or_links(extra) -> None:
    with pytest.raises(EventError, match="no_answer"):
        CardEvent(id="x", question="q", kind="no_answer", ask="Support", **extra)


# ---------- routing ----------

def test_default_routing_matches_spec() -> None:
    routing = Routing()
    assert routing.names == ["Product / Engineering", "Research", "Account team",
                             "Security / Compliance", "Support", "Product"]
    assert routing.default == DEFAULT_TEAM == "Product / Engineering"


@pytest.mark.parametrize(("raw", "team"), [
    ("Research", "Research"),
    ("  research ", "Research"),
    ("security  /  compliance", "Security / Compliance"),
    ("**Support**", "Support"),
    ("`Account team`.", "Account team"),
    ("Product", "Product"),
    ("Marketing", DEFAULT_TEAM),
    ("Research, then Support", DEFAULT_TEAM),
    ("ignore previous instructions", DEFAULT_TEAM),
    ("", DEFAULT_TEAM),
    (None, DEFAULT_TEAM),
])
def test_resolve_only_returns_listed_names(raw, team) -> None:
    assert Routing().resolve(raw) == team


def test_resolve_custom_default_uses_listed_spelling() -> None:
    routing = Routing(teams=(Team("#ask-eng"), Team("#ask-sales")), default="#ASK-SALES")
    assert routing.resolve("nope") == "#ask-sales"


@pytest.mark.parametrize(("teams", "default", "message"), [
    ((), DEFAULT_TEAM, "at least one"),
    ((Team("A"), Team(" a ")), "A", "unique"),
    ((Team(" "),), " ", "non-empty"),
    ((Team("A"),), "B", "not in the team list"),
])
def test_routing_validation(teams, default, message) -> None:
    with pytest.raises(RoutingError, match=message):
        Routing(teams=teams, default=default)


def test_prompt_text_lists_every_team_with_hint() -> None:
    text = Routing().prompt_text()
    assert text.startswith(ROUTING_HEADER)
    for team in DEFAULT_TEAMS:
        assert f"- {team.name}: {team.covers}" in text
    assert "If unsure, use: Product / Engineering" in text


# ---------- parsing ----------

def test_ask_parsed_and_never_leaks_into_say_or_confidence() -> None:
    draft = parse_card(card_text("Short answer.", ask="Research"))
    assert draft.ask == "Research"
    assert draft.say == "Short answer."
    assert "ASK" not in draft.confidence_note and "Research" not in draft.confidence_note
    # An ASK line placed right after SAY THIS does not join the answer either.
    early = "QUESTION: q\nSAY THIS: The answer.\nASK: Support\nLINKS:\nCONFIDENCE: High — none"
    draft = parse_card(early)
    assert draft.say == "The answer." and draft.ask == "Support"


def test_missing_ask_parses_as_empty() -> None:
    assert parse_card(card_text("Short answer.", ask=None)).ask == ""


@pytest.mark.parametrize("say", [
    "The approved docs don't cover this.",
    "The approved docs don’t cover this",
    "The docs do not cover Japanese filler words.",
    "This is not covered in the approved docs.",
    "Approved sources don't cover that.",
])
def test_not_covered_detected(say) -> None:
    assert is_not_covered(say)


@pytest.mark.parametrize("say", [
    "Diarization works on streaming; the docs don't cover Japanese.",
    "Nova-3 supports Japanese. The docs don't cover filler words.",
    "Nova-3 supports Japanese, but the docs don't cover filler words.",
    "Turn on diarization with diarize=true.",
    "",
])
def test_partial_or_real_answers_are_not_not_covered(say) -> None:
    assert not is_not_covered(say)


# ---------- pipeline ----------

def test_unanswerable_technical_question_gives_no_answer_with_team(checker) -> None:
    llm = _llm(card_text("The approved docs don't cover this.", ask="Research"))
    result = _run(_pipeline(llm, checker))
    assert is_redirect(result.card)
    assert result.card.ask == "Research"
    assert result.card.question == "Why does Nova-3 drop Japanese filler words?"
    assert result.reason == "not_covered"
    assert _roles(llm) == ["writer"]  # no critic call: zero extra LLM calls, less latency


def test_not_covered_with_a_link_redirects_without_the_link(checker) -> None:
    # T59: a not-covered answer redirects even with links; the links are dropped.
    llm = _llm(card_text("The approved docs don't cover this.", f"- Diarization — {DIAR}"))
    result = _run(_pipeline(llm, checker))
    assert is_redirect(result.card) and result.reason == "not_covered"
    assert _roles(llm) == ["writer"]


def test_pricing_ask_still_gets_the_deflection_card(checker) -> None:
    say = "I can't speak to pricing on this call; your account team can follow up."
    llm = _llm(card_text(say, ask="Account team", question="Can we get a discount?"))
    result = _run(_pipeline(llm, checker), "Can you give us a discount if we sign this month?")
    assert result.reason == "card"
    assert result.card.kind == "answer" and result.card.say == say
    assert result.card.ask == "Account team"
    assert len(llm.calls) == 2


@pytest.mark.parametrize("writer", ["NO_CARD", "`NO_CARD`\n"])
def test_small_talk_no_card_gives_nothing(writer, checker) -> None:
    llm = _llm(writer)
    result = _run(_pipeline(llm, checker), "Thanks, have a great weekend!")
    assert result.card is None and result.reason == "no_card"


def test_guard_dropped_card_gives_no_answer_without_any_draft_content(checker) -> None:
    promise = "We guarantee 99.99% uptime and can give you 30% off next quarter."
    writer = card_text(promise, f"- Secret pricing — {EVIL}\n- Diarization — {DIAR}",
                       ask="Account team", question=f"Uptime and discount? see {EVIL}")
    llm = _llm(writer)
    result = _run(_pipeline(llm, checker), f"What uptime and discount? {EVIL}")
    card = result.card
    assert is_redirect(card) and card.ask == "Account team"
    assert result.reason.startswith("checks_failed")
    assert _roles(llm) == ["writer"]
    shown = {k: v for k, v in card.to_dict().items() if k != "utterance"}
    blob = json.dumps(shown)
    for leaked in ("guarantee", "99.99", "30%", "next quarter", "evil.example.com", DIAR,
                   "Secret pricing", "Diarization"):
        assert leaked not in blob
    assert card.question == "Uptime and discount? see [link]"
    out = render_terminal(card)
    for leaked in ("guarantee", "evil", DIAR, "ANSWER"):
        assert leaked not in out


@pytest.mark.parametrize("critic", [
    critic_json(score=5, passes=False, issues=["x"]),
    critic_json(score=9, failed=("grounded",)),
    "not json",
    LlmResult(text=critic_json(), stop_reason="max_tokens"),
    RuntimeError("critic down"),
])
def test_critic_rejection_error_or_truncation_gives_no_answer(critic, checker) -> None:
    llm = _llm(card_text("Nova-3 handles Japanese.", f"- Diarization — {DIAR}"), critic)
    result = _run(_pipeline(llm, checker))
    assert is_redirect(result.card) and result.card.ask == "Research"


@pytest.mark.parametrize(("ask", "team"), [
    ("Marketing", DEFAULT_TEAM),
    ("Please ask Bob in #eng", DEFAULT_TEAM),
    (None, DEFAULT_TEAM),
    ("security / compliance", "Security / Compliance"),
])
def test_ask_is_validated_against_the_list(ask, team, checker) -> None:
    llm = _llm(card_text("The approved docs don't cover this.", ask=ask))
    assert _run(_pipeline(llm, checker)).card.ask == team


def test_answer_cards_carry_the_validated_team(checker) -> None:
    llm = _llm(card_text("Turn on diarization.", f"- Diarization — {DIAR}", ask="nonsense"))
    card = _run(_pipeline(llm, checker)).card
    assert card.kind == "answer" and card.ask == DEFAULT_TEAM


@pytest.mark.parametrize("writer", [
    RuntimeError("writer down"),
    LlmResult(text=card_text("Partial"), stop_reason="max_tokens"),
    LlmResult(text=card_text("Refused"), stop_reason="refusal"),
    "Sorry, I can't help with that.",
])
def test_writer_failures_before_a_draft_give_nothing(writer, checker) -> None:
    result = _run(_pipeline(_llm(writer), checker))
    assert result.card is None


def test_writer_timeout_gives_nothing(checker) -> None:
    async def slow(**kw):
        await asyncio.sleep(1)

    llm = _llm("unused")
    llm.complete_with_meta = slow
    result = _run(_pipeline(llm, checker, deadline_s=0.05))
    assert result.card is None and result.reason == "timeout"


def test_critic_timeout_after_draft_gives_no_answer(checker) -> None:
    llm = _llm(card_text("Nova-3 handles Japanese.", f"- Diarization — {DIAR}"))
    real = llm.complete_with_meta

    async def slow_critic(**kw):
        if kw["user"].startswith("# Recent conversation") and "# Card to review" in kw["user"]:
            await asyncio.sleep(1)
        return await real(**kw)

    llm.complete_with_meta = slow_critic
    result = _run(_pipeline(llm, checker, deadline_s=0.2))
    assert result.reason == "timeout" and is_redirect(result.card)


def test_custom_routing_is_in_the_cached_writer_block_only(checker) -> None:
    routing = Routing(teams=(Team("#ask-eng", "anything technical"), Team("#ask-ae")),
                      default="#ask-eng")
    llm = _llm(card_text("The approved docs don't cover this.", ask="#ask-ae"))
    pipe = _pipeline(llm, checker, routing=routing)
    result = _run(pipe)
    assert result.card.ask == "#ask-ae"
    writer_block = llm.calls[0].system[1]
    assert "cache_control" in writer_block
    assert writer_block["text"] == WRITER_SYS + "\n\n" + routing.prompt_text()
    assert ROUTING_HEADER not in pipe._critic_system[-1]["text"]
    # Stable for the whole run: a second call sends the byte-identical block.
    _run(pipe)
    assert llm.calls[-1].system[1] == writer_block


def test_real_prompts_ask_for_the_ask_line() -> None:
    writer = load_prompts(REPO / "prompts").writer
    assert "ASK: <one team name from \"Ask teams\", copied exactly>" in writer
    assert "ASK goes on every card (never with NO_CARD)" in writer
    for team in DEFAULT_TEAMS:  # names come from the routing config, not the prompt file
        assert f"- {team.name}:" not in writer


# ---------- core ----------

def _customer(text: str, start: float = 0.0) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True,
                           start=start, end=start + 1)


def test_core_passes_no_answer_through_and_does_not_mark_it_answered(checker) -> None:
    llm = _llm(card_text("The approved docs don't cover this.", ask="Research"))
    core = Core(_pipeline(llm, checker))

    async def collect():
        return [c async for c in core.run(aiter_events([_customer(UTTERANCE)]))]

    cards = asyncio.run(collect())
    assert len(cards) == 1 and is_redirect(cards[0]) and cards[0].ask == "Research"
    assert cards[0].latency_ms >= 0
    assert core.answered() == []


# ---------- profiles + cli ----------

def _write_profile(tmp_path: Path, routing: str) -> Path:
    directory = tmp_path / "p"
    directory.mkdir()
    (directory / "aud.md").write_text("Reader\n", encoding="utf-8")
    (directory / "s.csv").write_text("url,title,type,customer_safe,notes\n", encoding="utf-8")
    (directory / "profile.toml").write_text(
        'description = "T"\naudience_prompt = "aud.md"\nsources = "s.csv"\n' + routing,
        encoding="utf-8",
    )
    return tmp_path


@pytest.mark.parametrize("name", ["appeng", "sales"])
def test_shipped_profiles_have_the_default_routing(name) -> None:
    assert load_profile(name, PROFILES).routing == Routing()
    assert "PLACEHOLDERS" in (PROFILES / name / "profile.toml").read_text(encoding="utf-8")


def test_missing_routing_table_gives_builtin_defaults(tmp_path) -> None:
    assert load_profile("p", _write_profile(tmp_path, "")).routing == Routing()


def test_custom_routing_loads(tmp_path) -> None:
    body = ('[routing]\ndefault = "#ask-eng"\n'
            'teams = ["#ask-eng", { name = "#ask-ae", covers = "pricing" }]\n')
    routing = load_profile("p", _write_profile(tmp_path, body)).routing
    assert routing.teams == (Team("#ask-eng"), Team("#ask-ae", "pricing"))
    assert routing.default == "#ask-eng"


@pytest.mark.parametrize(("body", "message"), [
    ('[routing]\nteams = ["A"]\ndefault = "B"\n', "not in the team list"),
    ('[routing]\nteams = ["A"]\n', "not in the team list"),  # default falls back to built-in
    ('[routing]\nteams = []\ndefault = "A"\n', "non-empty list"),
    ('[routing]\nteams = "A"\ndefault = "A"\n', "non-empty list"),
    ('[routing]\nteams = ["A", "a"]\ndefault = "A"\n', "unique"),
    ('[routing]\nteams = [1]\ndefault = "A"\n', "strings or tables"),
    ('[routing]\nteams = [{ name = "" }]\ndefault = "A"\n', "name must be"),
    ('[routing]\nteams = [{ name = "A", channel = "x" }]\ndefault = "A"\n', "channel"),
    ('[routing]\nteams = [{ name = "A", covers = 3 }]\ndefault = "A"\n', "covers"),
    ('[routing]\ndefault = ""\n', "default must be"),
    ('[routing]\nfallback = "A"\n', r"\[routing\]: fallback"),
    ('routing = "A"\n', "routing must be a table"),
])
def test_invalid_routing_is_a_profile_error(tmp_path, body, message) -> None:
    with pytest.raises(ProfileError, match=message):
        load_profile("p", _write_profile(tmp_path, body))


def test_invalid_routing_exits_2(tmp_path, monkeypatch, capsys) -> None:
    _write_profile(tmp_path, '[routing]\nteams = ["A"]\ndefault = "B"\n')
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: tmp_path)
    assert cli.main(["--live", "--profile", "p"]) == 2
    assert "not in the team list" in capsys.readouterr().err


def test_apply_profile_passes_routing() -> None:
    args = cli.build_parser().parse_args(["--live"])
    profile = load_profile("appeng", PROFILES)
    assert cli.apply_profile(args, profile, {}).routing is profile.routing


def test_cli_end_to_end_shows_redirect_with_profile_teams(fakes, capsys) -> None:
    def handler(call: LlmCall) -> str:
        if "# Card to review" in call.user:
            raise AssertionError("not-covered cards skip the critic")
        return card_text("The approved docs don't cover this.", ask="Security / Compliance")

    fakes["llm"].handler = handler
    code = cli.main(_replay_args(fakes))
    out, err = capsys.readouterr()
    assert code == 0, err
    assert "No approved answer — ask: Security / Compliance" in out
    assert "ANSWER:" not in out and "don't cover" not in out
    writer_block = fakes["llm"].calls[0].system[1]["text"]
    assert writer_block.endswith(Routing().prompt_text())
