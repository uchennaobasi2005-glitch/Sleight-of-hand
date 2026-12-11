"""
Generates placeholder hands so the whole pipeline (DB -> scoring ->
clustering -> RAG -> LLM) is testable today, before real hands are
logged. Delete sleight_of_hand.db and rerun this anytime to reset.

Run: python seed_data.py
"""

import random
from datetime import datetime, timedelta

from db import init_db, insert_hand
from scoring import (
    classify_hand_tier,
    compute_pot_odds,
    score_decision,
    POSITIONS,
    TIER_NUM,
    POSITION_NUM,
)

RANKS = "23456789TJQKA"
SUITS = "shdc"


def random_hole_cards():
    r1, r2 = random.choice(RANKS), random.choice(RANKS)
    s1, s2 = random.choice(SUITS), random.choice(SUITS)
    return f"{r1}{s1}{r2}{s2}"


def generate_hand(base_date: datetime):
    hole_cards = random_hole_cards()
    hand_tier = classify_hand_tier(hole_cards)
    position = random.choice(POSITIONS)
    stack_bb = round(random.uniform(15, 100), 1)
    pot_bb = round(random.uniform(1.5, 15), 1)
    bet_to_call_bb = round(random.uniform(0.5, min(stack_bb, pot_bb * 1.5)), 1)
    pot_odds = compute_pot_odds(pot_bb, bet_to_call_bb)

    expected, _, _ = score_decision(hand_tier, position, pot_odds, "fold", bet_to_call_bb)
    # Simulate a realistic mix: mostly sound play, some real leaks
    if random.random() < 0.6:
        action_taken = expected
    else:
        action_taken = random.choice(["fold", "call", "raise"])
    expected, score, ev_loss = score_decision(hand_tier, position, pot_odds, action_taken, bet_to_call_bb)

    result_bb = (
        round(random.uniform(-bet_to_call_bb, pot_bb), 1)
        if action_taken != "fold"
        else -round(bet_to_call_bb * 0.3, 1)
    )

    return {
        "date": (base_date - timedelta(days=random.randint(0, 20))).strftime("%Y-%m-%d"),
        "hole_cards": hole_cards,
        "hand_tier": hand_tier,
        "hand_tier_num": TIER_NUM[hand_tier],
        "position": position,
        "position_num": POSITION_NUM[position],
        "num_players": random.randint(2, 9),
        "stack_bb": stack_bb,
        "pot_bb": pot_bb,
        "bet_to_call_bb": bet_to_call_bb,
        "pot_odds": round(pot_odds, 2),
        "action_taken": action_taken,
        "expected_action": expected,
        "score": score,
        "ev_loss_bb": ev_loss,
        "result_bb": result_bb,
        "cluster_id": None,
        "notes": "placeholder/synthetic hand -- replace with real logged hands",
    }


if __name__ == "__main__":
    init_db()
    base_date = datetime.now()
    for _ in range(40):
        insert_hand(generate_hand(base_date))
    print("Inserted 40 placeholder hands into sleight_of_hand.db")
