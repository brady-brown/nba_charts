"""
cba.py — The NBA's salary-cap rule book, as constants and pure functions.

The site's other modules derive things from game data. This one derives nothing:
it encodes rules and league-wide dollar figures that the NBA publishes, so that
cap sheets and (later) trade legality are computed by us from first principles
rather than copied from a vendor. Everything here is either a published league
number or a CBA provision — no proprietary contract data.

Two things make this tractable. First, the constants are league-wide and change
once a year, so they're typed in per season rather than scraped. Second, most of
the cap sheet really is rule-derived — the minimum-salary cap holds below
reproduce a real team's published hold total to the dollar.

VERIFIED against Spotrac's published 2026-27 cap sheets (see verify_cap.py):
  * every constant in SEASONS["2026-27"] that Spotrac also displays
  * minimum_salary_cap_hold() — reproduces Boston's entire $11,454,190 of cap
    holds exactly, from the minimum scale alone
  * veteran_minimum_cap_hit() — the reimbursement provision, matching Torrey
    Craig and Blake Griffin at $2,449,421 rather than their 10+ year minimum

The trade rules are transcribed from the 2023 CBA itself (Article VII), not
from press summaries, after the summaries proved wrong twice: the bracket
boundaries are cap-indexed rather than fixed, and the widely repeated "110% if
you are over the first apron" is a Transition exception the CBA granted for the
2023-24 year only. The formula here reproduces the published $29,000,000
crossover for 2023-24 exactly, which is the check that it was read correctly.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CBASeason:
    """Every league-wide dollar figure for one league year."""

    # Thresholds. Team salary is measured against these, in this order: a team
    # can be under the cap, over it, over the tax line, over the first apron, or
    # over the second — each tier removing tools the tier below it still has.
    cap:     int
    tax:     int
    apron1:  int
    apron2:  int
    floor:   int          # teams below this pay the shortfall to the players

    # Minimum salary by years of NBA experience; 10 is the top tier ("10+").
    min_scale: dict[int, int]

    # Signing exceptions, by starting salary.
    mle_non_taxpayer: int   # available under the first apron
    mle_taxpayer:     int   # over the first apron
    mle_room:         int   # for teams operating under the cap
    bae:              int   # bi-annual; unavailable over the first apron

    # Maximum salary tiers, as a share of the cap, by years of experience.
    # A player's max is the greater of this and 105% of his prior salary, which
    # is contract-specific and therefore not modelled here.
    max_tiers: tuple[tuple[int, float], ...] = ((0, 0.25), (7, 0.30), (10, 0.35))

    # Roster rules.
    roster_min: int = 14    # teams must carry this many; 12 for a brief window
    roster_max: int = 15
    two_way_max: int = 3

    def minimum(self, years_of_service: int) -> int:
        """Minimum salary for a player with this much experience."""
        return self.min_scale[min(max(years_of_service, 0), 10)]

    def max_salary(self, years_of_service: int) -> int:
        """Maximum starting salary by experience tier (25% / 30% / 35% of cap)."""
        pct = next(p for yos, p in reversed(self.max_tiers) if years_of_service >= yos)
        return round(self.cap * pct)


# ---------------------------------------------------------------------------
# Per-season constants
# ---------------------------------------------------------------------------
# Sources: NBA.com (cap/tax/aprons/floor), Hoops Rumors (minimum scale, MLE/BAE).
# Every figure here that Spotrac also publishes has been cross-checked against
# their cap pages — the MLE and BAE in particular match to the dollar.
SEASONS: dict[str, CBASeason] = {
    "2026-27": CBASeason(
        cap=164_961_000,
        tax=200_428_000,
        apron1=209_015_000,
        apron2=221_686_000,
        floor=148_465_000,
        min_scale={
            0: 1_357_763,
            1: 2_185_116,
            2: 2_449_421,
            3: 2_537_526,
            4: 2_625_627,
            5: 2_845_883,
            6: 3_066_143,
            7: 3_286_399,
            8: 3_506_659,
            9: 3_524_115,
            10: 3_876_529,
        },
        mle_non_taxpayer=15_044_000,
        mle_taxpayer=6_064_000,
        mle_room=9_366_000,
        bae=5_477_000,
    ),
}


def season(key: str) -> CBASeason:
    """Constants for one league year, or a clear error naming what's missing.

    Deliberately not falling back to the newest season: silently computing a
    2028-29 cap sheet against 2026-27 thresholds would produce plausible,
    confidently wrong apron math. Future years exist in the contract data
    (salaries are known six years out) but their cap is not yet set, so callers
    have to handle "we can show commitments but not cap status" explicitly.
    """
    try:
        return SEASONS[key]
    except KeyError:
        raise KeyError(
            f"No CBA constants for {key!r}. Known: {', '.join(sorted(SEASONS))}. "
            "Future league years have known salaries but no published cap yet."
        ) from None


# ---------------------------------------------------------------------------
# Cap holds
# ---------------------------------------------------------------------------
# A free agent a team hasn't renounced still occupies cap space, at a figure set
# by rule rather than by any contract. The multiplier depends on how the team
# holds his rights and on whether his prior salary was above the league average.
CAP_HOLD_MULTIPLIERS = {
    #  rights class -> (below league average, at or above league average)
    "bird":       (1.90, 1.50),
    "early_bird": (1.30, 1.30),
    "non_bird":   (1.20, 1.20),
    "first_round": (3.00, 2.50),   # coming off a rookie-scale contract
}


def minimum_salary_cap_hold(cba: CBASeason, years_of_service: int) -> int:
    """Cap hold for a player finishing a minimum-salary contract.

    Flat by rule, not a multiple of anything: the two-year veteran's minimum,
    except for a player with exactly one year of experience, who holds at the
    one-year minimum. This single rule accounts for most cap holds on most
    rosters — it reproduces Boston's published 2026-27 total exactly.
    """
    return cba.minimum(1) if years_of_service == 1 else cba.minimum(2)


def cap_hold(cba: CBASeason, *, prior_salary: int, rights: str,
             years_of_service: int, league_average_salary: int,
             on_minimum: bool = False) -> int:
    """Cap hold for one unsigned free agent.

    Needs the player's *prior* salary, which a forward-looking contract table
    doesn't carry — an expiring player simply vanishes from it. Until the
    pipeline has a season of its own snapshots to look back on, callers can only
    resolve the `on_minimum` branch; see cap_sheet.py, which is explicit about
    the resulting coverage gap rather than guessing at a number.
    """
    if on_minimum:
        return minimum_salary_cap_hold(cba, years_of_service)

    below, at_or_above = CAP_HOLD_MULTIPLIERS[rights]
    mult = below if prior_salary < league_average_salary else at_or_above
    hold = round(prior_salary * mult)

    # A hold can never exceed what the player could actually be signed for.
    return min(hold, cba.max_salary(years_of_service))


def incomplete_roster_charge(cba: CBASeason, n_players: int) -> int:
    """Charge for each empty roster spot below 12, at the rookie minimum.

    Exists so a team can't manufacture cap space by simply carrying fewer
    players. Note the threshold is 12, not the 14-man roster minimum.
    """
    return max(0, 12 - n_players) * cba.minimum(0)


def veteran_minimum_cap_hit(cba: CBASeason, years_of_service: int,
                            contract_years: int) -> int:
    """What a minimum contract actually counts for against the cap.

    The league reimburses teams that give a *one-year* minimum deal to a veteran
    of three or more years, so the cap only sees the two-year minimum even
    though the player is paid his own, higher, tier. Multi-year minimum deals
    get no such treatment and count in full.
    """
    actual = cba.minimum(years_of_service)
    if contract_years == 1 and years_of_service >= 3:
        return min(actual, cba.minimum(2))
    return actual


# ---------------------------------------------------------------------------
# Apron tiers
# ---------------------------------------------------------------------------
def apron_tier(cba: CBASeason, team_salary: int) -> str:
    """Which rule regime a team salary falls in.

    Ordered most- to least-restrictive. The tier is what decides how much salary
    a team may take back in a trade, which exceptions it can use, and whether it
    may aggregate salaries at all.
    """
    if team_salary > cba.apron2:
        return "second_apron"
    if team_salary > cba.apron1:
        return "first_apron"
    if team_salary > cba.tax:
        return "tax"
    if team_salary > cba.cap:
        return "over_cap"
    return "under_cap"


# ---------------------------------------------------------------------------
# Trade salary matching
# ---------------------------------------------------------------------------
# Taken from the 2023 CBA itself (Article VII, Section 6(j)(1)), not from press
# summaries — which turned out to describe the rules wrongly in two ways.
#
# There is no "tier -> allowed percentage" ladder. There are *named exceptions*,
# each with its own formula, and separately a table saying which of them a team
# is allowed to use given where its salary sits. The popular "110% if you're over
# the first apron" is the Transition Traded Player Exception, which the CBA
# grants "during the 2023-24 Salary Cap Year only" — it has expired.
#
# The salary cap year the $7.5M figure is indexed to. Every subsequent year
# scales it by the cap, so the bracket boundaries move annually.
INDEX_BASE_CAP = 136_021_000        # the 2023-24 Salary Cap


def expanded_tpe_limit(cba: CBASeason, outgoing: int) -> int:
    """Most salary back under the Expanded Traded Player Exception.

    Quoting Article VII 6(j)(1)(iv), the limit is the GREATER of:
        (y) the LESSER of  (A) 200% of outgoing + $250,000
                           (B) 100% of outgoing + $7.5M x (cap now / 2023-24 cap)
        (z) 125% of outgoing + $250,000

    Written as brackets that's "double it, then outgoing + ~$7.5M, then 125%",
    with the crossovers at $7.5M-ish and $29M-ish of outgoing salary. Those
    crossovers are *cap-indexed*, which is what the old UNVERIFIED note here
    suspected: the $29,000,000 figure everyone quotes is the 2023-24 value, and
    for 2026-27 the boundaries sit near $8.85M and $35.4M instead.
    """
    indexed = 7_500_000 * cba.cap / INDEX_BASE_CAP
    return int(max(min(2.00 * outgoing + 250_000, outgoing + indexed),
                   1.25 * outgoing + 250_000))


def standard_tpe_limit(outgoing: int) -> int:
    """Article VII 6(j)(1)(i)-(ii): 100% of outgoing plus $250,000."""
    return int(outgoing + 250_000)


# Article VII, Section 2(e)(4) — the "Transaction Restrictions Table". Each move
# carries an apron level, and the CBA applies it in both directions at once:
# a team may not make the move if doing so would put its Apron Team Salary above
# that level, and having made it, may not exceed that level for the rest of the
# year. That single mechanism is both the eligibility test and the hard cap.
#
# Note "Apron Team Salary" is its own defined term and is not the same quantity
# as Team Salary — cap_sheet's `accounted` is not a drop-in substitute.
TRANSACTION_APRON_LEVEL = {
    "non_taxpayer_mle":      "apron1",
    "expanded_tpe":          "apron1",
    "standard_tpe_late":     "apron1",   # used after its own deadline passes
    "transition_tpe":        "apron1",   # 2023-24 only; retained for completeness
    "aggregated_standard_tpe": "apron2",  # combining outgoing salaries
    "cash_to_another_team":  "apron2",
    "sign_and_trade_tpe":    "apron2",
    "taxpayer_mle":          "apron2",
}


def max_salary_back(cba: CBASeason, outgoing: int, *,
                    aggregating: bool = False) -> int:
    """Most salary receivable for `outgoing`, by exception rather than by tier.

    Aggregating several outgoing contracts into one incoming player is its own
    exception with a flat 100% + $250,000 limit; a single-player swap gets the
    Expanded formula. Whether the team is *allowed* to use either is a separate
    question — see `permitted`, which is where apron position actually bites.
    """
    return (standard_tpe_limit(outgoing) if aggregating
            else expanded_tpe_limit(cba, outgoing))


def permitted(cba: CBASeason, transaction: str, apron_team_salary: int) -> bool:
    """Whether a team at this salary may make this move at all.

    The gate is the resulting Apron Team Salary against the level the table
    assigns the transaction — which is why a second-apron team cannot aggregate:
    aggregation is an apron2-level transaction, and it is already above apron2.
    """
    level = TRANSACTION_APRON_LEVEL.get(transaction)
    if level is None:
        return True
    return apron_team_salary <= getattr(cba, level)


def hard_cap_from(transaction: str) -> str | None:
    """The apron a team becomes hard-capped at by making this move, if any."""
    return TRANSACTION_APRON_LEVEL.get(transaction)


def can_aggregate(cba: CBASeason, apron_team_salary: int) -> bool:
    """Whether a team may combine outgoing salaries. The second apron's
    signature restriction, expressed through the same table as everything else."""
    return permitted(cba, "aggregated_standard_tpe", apron_team_salary)


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# CBASeason              frozen dataclass of one league year's dollar figures.
# SEASONS                season key -> CBASeason. Add a season by adding a row.
# cap/tax/apron1/apron2  the four thresholds team salary is measured against.
# floor                  minimum team payroll; shortfall is owed to the players.
# min_scale              years of experience (0..10) -> minimum salary.
# mle_*                  mid-level exception starting salaries by team tier.
# bae                    bi-annual exception; unavailable over the first apron.
# CAP_HOLD_MULTIPLIERS   rights class -> (below-average, above-average) multiple
#                        of prior salary.
# INDEX_BASE_CAP         2023-24 cap; the $7.5M trade figure is indexed to it.
# expanded_tpe_limit()   single-player matching, Article VII 6(j)(1)(iv).
# TRANSACTION_APRON_LEVEL  move -> the apron that both gates it and hard-caps it.
# permitted()            may a team at this Apron Team Salary make this move.
# apron_tier()           team salary -> which rule regime applies.
