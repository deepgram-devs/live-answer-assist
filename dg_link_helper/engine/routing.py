"""Team routing for the "No approved answer — ask: <team>" card.

The writer adds one line `ASK: <team>` to every card, choosing from a fixed list given in its
(prompt-cached) instructions. Code validates the value against the list; anything unknown or
missing becomes the default team, so the model's free text never reaches the screen.

No env reads, no profile knowledge: cli.py builds a `Routing` from the profile and passes it in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Shown at the top of the routing section appended to the writer instructions.
ROUTING_HEADER = "# Ask teams (for the ASK line)"
_SPACE_RE = re.compile(r"\s+")
# A leading list bullet the model may add ("- Research", "* Support", "• Product").
_BULLET_RE = re.compile(r"^\s*[-*•]\s+")


class RoutingError(ValueError):
    """Raised when a team list or default team is invalid."""


@dataclass(frozen=True)
class Team:
    """A team the rep can hand a question to; `covers` tells the writer when to pick it."""

    name: str
    covers: str = ""


# Placeholders until the user names real teams/channels (logged in SUMMARY.md).
DEFAULT_TEAMS: tuple[Team, ...] = (
    Team("Product / Engineering",
         "why a feature or model behaves a certain way, limits, internals"),
    Team("Research", "accuracy, model quality, languages"),
    Team("Account team", "pricing, contracts, discounts"),
    Team("Security / Compliance", "SOC 2, HIPAA, data retention, privacy"),
    Team("Support", "bugs, outages, account problems"),
    Team("Product", "roadmap, release dates"),
)
DEFAULT_TEAM = "Product / Engineering"


def _key(name: str) -> str:
    """Case- and whitespace-insensitive match key for a team name."""
    return _SPACE_RE.sub(" ", name).strip().casefold()


@dataclass(frozen=True)
class Routing:
    """A fixed team list plus the default used for unknown or missing ASK values."""

    teams: tuple[Team, ...] = DEFAULT_TEAMS
    default: str = DEFAULT_TEAM

    def __post_init__(self) -> None:
        if not self.teams:
            raise RoutingError("routing needs at least one team")
        keys = [_key(team.name) for team in self.teams]
        if any(not key for key in keys):
            raise RoutingError("team names must be non-empty")
        if len(set(keys)) != len(keys):
            raise RoutingError("team names must be unique")
        if _key(self.default) not in keys:
            raise RoutingError(f"default team {self.default!r} is not in the team list")

    @property
    def names(self) -> list[str]:
        return [team.name for team in self.teams]

    def resolve(self, raw: str | None) -> str:
        """The listed team matching `raw` (case/whitespace tolerant), else the default.

        Always returns a name from the list, never the model's own text.
        """
        text = _BULLET_RE.sub("", raw or "")
        wanted = _key(text.strip().strip("`*\"'.").strip())
        for team in self.teams:
            if _key(team.name) == wanted:
                return team.name
        return self.resolve_default()

    def resolve_default(self) -> str:
        wanted = _key(self.default)
        return next(team.name for team in self.teams if _key(team.name) == wanted)

    def prompt_text(self) -> str:
        """The team list for the writer instructions; stable for a whole run (cacheable)."""
        lines = [
            ROUTING_HEADER,
            "Pick the one team best placed to answer or follow up on the latest customer "
            "utterance. Copy the name exactly. If unsure, use: " + self.resolve_default(),
        ]
        for team in self.teams:
            lines.append(f"- {team.name}" + (f": {team.covers}" if team.covers else ""))
        return "\n".join(lines)

