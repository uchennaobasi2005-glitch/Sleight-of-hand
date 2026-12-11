"""
Decision-quality scoring: turns a raw hand into a hand_tier, pot odds,
an "expected" textbook action, and a score comparing what the player
actually did against that baseline.

This is deliberately a simple, explainable rule-based model rather than
a black box, so you can walk your professor through exactly how a score
is produced -- that's the point they want to see (a clearly defined
model/ML component), not just "the LLM said so."
"""

RANKS = "23456789TJQKA"
RANK_VALUE = {r: i for i, r in enumerate(RANKS, start=2)}

POSITIONS = ["Early", "Middle", "Late", "Blinds"]
POSITION_NUM = {p: i for i, p in enumerate(POSITIONS)}

TIERS = ["Trash", "Weak", "Playable", "Strong", "Premium"]
TIER_NUM = {t: i for i, t in enumerate(TIERS)}


def classify_hand_tier(hole_cards: str) -> str:
    """
    hole_cards like 'AhKd' or 'TsTc'. Simplified starting-hand tiering:
    pairs and big/suited combos score higher. Good enough to be a
    consistent, explainable baseline -- not meant to be solver-accurate.
    """
    r1, s1, r2, s2 = hole_cards[0], hole_cards[1], hole_cards[2], hole_cards[3]
    v1, v2 = RANK_VALUE[r1.upper()], RANK_VALUE[r2.upper()]
    hi, lo = max(v1, v2), min(v1, v2)
    suited = s1.lower() == s2.lower()
    pair = v1 == v2

    if pair and hi >= RANK_VALUE["J"]:
        return "Premium"
    if pair and hi >= RANK_VALUE["8"]:
        return "Strong"
    if hi == RANK_VALUE["A"] and lo >= RANK_VALUE["T"]:
        return "Premium" if suited else "Strong"
    if hi >= RANK_VALUE["K"] and lo >= RANK_VALUE["J"]:
        return "Strong" if suited else "Playable"
    if suited and (hi - lo) <= 3 and hi >= RANK_VALUE["9"]:
        return "Playable"
    if pair:
        return "Playable"
    if hi >= RANK_VALUE["J"] and lo >= RANK_VALUE["9"]:
        return "Playable"
    if hi <= RANK_VALUE["9"] and lo <= RANK_VALUE["6"] and not suited:
        return "Trash"
    return "Weak"


def compute_pot_odds(pot_bb: float, bet_to_call_bb: float) -> float:
    if bet_to_call_bb <= 0:
        return 0.0
    return bet_to_call_bb / (pot_bb + bet_to_call_bb)


def expected_action(hand_tier: str, position: str, pot_odds: float) -> str:
    """
    A simplified continue/fold/raise baseline: stronger hands and later
    position lower the bar to continue; worse pot odds raise it. This is
    the "textbook" model the player's actual action gets compared to.
    """
    tier_score = TIER_NUM[hand_tier]  # 0..4
    position_bonus = POSITION_NUM[position] * 0.5  # later position = more lenient

    continue_threshold = 0.45 - (tier_score * 0.07) - (position_bonus * 0.03)
    continue_threshold = max(0.05, continue_threshold)

    if tier_score >= 3 and pot_odds <= continue_threshold + 0.15:
        return "raise"
    if pot_odds <= continue_threshold:
        return "call"
    return "fold"


def score_decision(hand_tier: str, position: str, pot_odds: float,
                    action_taken: str, bet_to_call_bb: float):
    """
    Returns (expected_action, score, ev_loss_bb).
    score: +1 matches baseline, 0 close/ambiguous (raise vs call mix-up),
    -1 clear leak.
    ev_loss_bb: rough cost estimate of a clear leak, in big blinds.
    """
    expected = expected_action(hand_tier, position, pot_odds)

    if action_taken == expected:
        return expected, 1, 0.0
    if {action_taken, expected} == {"call", "raise"}:
        return expected, 0, 0.0  # same family (continuing), minor disagreement
    # Clear mismatch: called/raised when fold was right, or folded when
    # continuing was clearly correct.
    ev_loss = bet_to_call_bb if action_taken != "fold" else bet_to_call_bb * 0.5
    return expected, -1, round(ev_loss, 2)
