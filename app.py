"""
Sleight of Hand -- Streamlit demo app.

Three tabs:
1. Log a hand   -- manual entry form (your real data goes in here)
2. Dashboard    -- scores + clusters over your hand history (the ML, made visible)
3. Coach        -- pick a hand, see retrieved strategy notes (RAG) + LLM feedback

Run with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from clustering import cluster_hands, describe_clusters
from coach import get_coaching_feedback
from db import fetch_all_hands, init_db, insert_hand, update_cluster_ids
from rag import retrieve
from scoring import (
    POSITION_NUM,
    POSITIONS,
    TIER_NUM,
    classify_hand_tier,
    compute_pot_odds,
    score_decision,
)

st.set_page_config(page_title="Sleight of Hand", layout="wide")
init_db()

st.title("Sleight of Hand — Poker Coaching")

# Reference box for people who are new to poker. Closed until clicked.
HAND_RANKINGS = [
    (1, "Royal flush", "A, K, Q, J, 10, all the same suit", "A♥ K♥ Q♥ J♥ 10♥", "1 in 30,940"),
    (2, "Straight flush", "Five cards in a row, all the same suit", "8♣ 7♣ 6♣ 5♣ 4♣", "1 in 3,591"),
    (3, "Four of a kind", "Four cards of the same rank", "9♠ 9♥ 9♦ 9♣ A♦", "1 in 595"),
    (4, "Full house", "Three of one rank plus a pair", "K♠ K♥ K♦ 5♣ 5♠", "1 in 38.5"),
    (5, "Flush", "Five cards of the same suit, not in a row", "K♦ 10♦ 8♦ 5♦ 3♦", "1 in 33"),
    (6, "Straight", "Five cards in a row, mixed suits", "9♠ 8♦ 7♥ 6♣ 5♦", "1 in 21.6"),
    (7, "Three of a kind", "Three cards of the same rank", "6♥ 6♦ 6♣ K♠ 2♥", "1 in 20.7"),
    (8, "Two pair", "Two different pairs", "A♦ A♣ 8♥ 8♠ J♣", "1 in 4.3"),
    (9, "One pair", "Two cards of the same rank", "Q♠ Q♣ 9♥ 6♦ 2♠", "1 in 2.3"),
    (10, "High card", "None of the above; the highest card plays", "K♥ J♣ 8♦ 5♠ 2♣", "1 in 5.7"),
]

with st.expander("New to poker? Hand rankings, best to worst"):
    st.caption(
        "Texas Hold'em. Chance is how often you make that hand by the last "
        "card, using your two cards and the five shared cards."
    )
    st.table(
        pd.DataFrame(
            HAND_RANKINGS,
            columns=["Rank", "Hand", "What it is", "Example", "Chance"],
        ).set_index("Rank")
    )
    st.caption(
        "Suits never break ties, and only your best five cards count. "
        "These rankings decide who wins at showdown. The hand tiers in this "
        "app (Trash to Premium) are different: they rate your two starting cards."
    )

tab_log, tab_dashboard, tab_coach = st.tabs(["Log a hand", "Dashboard", "Coach"])

with tab_log:
    st.subheader("Log a hand you actually played")
    with st.form("log_hand_form"):
        col1, col2 = st.columns(2)
        with col1:
            rank1 = st.selectbox("First card rank", list("23456789TJQKA"), index=12)
            suit1 = st.selectbox("First card suit", list("shdc"))
            position = st.selectbox("Position", POSITIONS)
            stack_bb = st.number_input("Your stack (big blinds)", min_value=1.0, value=50.0)
        with col2:
            rank2 = st.selectbox("Second card rank", list("23456789TJQKA"), index=11)
            suit2 = st.selectbox("Second card suit", list("shdc"))
            pot_bb = st.number_input("Pot size when you decided (big blinds)", min_value=0.5, value=5.0)
            bet_to_call_bb = st.number_input("Amount you had to call (big blinds, 0 if none)", min_value=0.0, value=2.0)
        action_taken = st.selectbox("What you actually did", ["fold", "call", "raise"])
        num_players = st.slider("Players in the hand", 2, 9, 6)
        result_bb = st.number_input("Net result this hand (big blinds, + or -)", value=0.0)
        submitted = st.form_submit_button("Save hand")

    if submitted:
        hole_cards = f"{rank1}{suit1}{rank2}{suit2}"
        hand_tier = classify_hand_tier(hole_cards)
        pot_odds = compute_pot_odds(pot_bb, bet_to_call_bb)
        expected, score, ev_loss = score_decision(hand_tier, position, pot_odds, action_taken, bet_to_call_bb)

        insert_hand(
            {
                "date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                "hole_cards": hole_cards,
                "hand_tier": hand_tier,
                "hand_tier_num": TIER_NUM[hand_tier],
                "position": position,
                "position_num": POSITION_NUM[position],
                "num_players": num_players,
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
                "notes": "",
            }
        )
        st.success(f"Saved. Hand tier: {hand_tier} | Expected action: {expected} | Score: {score}")

with tab_dashboard:
    st.subheader("Your hands, scored and clustered")
    hands = fetch_all_hands()
    if not hands:
        st.info("No hands yet. Log one above, or run `python seed_data.py` for placeholder data.")
    else:
        if st.button("Re-run clustering"):
            hand_id_to_cluster, _, _, _ = cluster_hands(hands)
            update_cluster_ids(hand_id_to_cluster)
            hands = fetch_all_hands()
            st.success("Clustering updated.")

        df = pd.DataFrame(hands)
        c1, c2, c3 = st.columns(3)
        c1.metric("Hands logged", len(df))
        c2.metric("Average decision score", round(df["score"].mean(), 2))
        c3.metric("Total leak cost (bb)", round(df["ev_loss_bb"].sum(), 1))

        st.write("#### Decision score trend (5-hand rolling average)")
        st.line_chart(df.set_index("hand_id")["score"].rolling(5, min_periods=1).mean(), height=200)

        if df["cluster_id"].notna().any():
            st.write("#### Cluster summary — what each play-pattern group looks like")
            clustered = [h for h in hands if h["cluster_id"] is not None]
            hand_id_to_cluster = {h["hand_id"]: h["cluster_id"] for h in clustered}
            summaries = describe_clusters(clustered, hand_id_to_cluster)
            st.dataframe(pd.DataFrame(summaries).T)

        st.write("#### All hands")
        st.dataframe(df)

with tab_coach:
    st.subheader("Get coached on one hand")
    hands = fetch_all_hands()
    if not hands:
        st.info("No hands yet.")
    else:
        options = {f"#{h['hand_id']} — {h['hole_cards']} ({h['date']})": h for h in hands}
        choice = st.selectbox("Pick a hand", list(options.keys()))
        hand = options[choice]
        # Hand fields are hidden by default; click the bar to show them.
        with st.expander("Hand details", expanded=False):
            st.json(
                {
                    k: hand[k]
                    for k in [
                        "hole_cards",
                        "hand_tier",
                        "position",
                        "pot_odds",
                        "action_taken",
                        "expected_action",
                        "score",
                        "ev_loss_bb",
                    ]
                }
            )

        query = (
            f"{hand['hand_tier']} hand, {hand['position']} position, pot odds "
            f"{hand['pot_odds']}, player {hand['action_taken']} when textbook "
            f"action was {hand['expected_action']}"
        )
        notes = retrieve(query, k=3)

        st.write("**Retrieved strategy notes (RAG):**")
        for n in notes:
            st.write(f"- {n}")

        if st.button("Get coaching feedback (Ollama)"):
            with st.spinner("Asking the local model..."):
                try:
                    feedback = get_coaching_feedback(hand, notes)
                    st.write("**Coach says:**")
                    st.write(feedback)
                except Exception as e:
                    st.error(
                        f"Couldn't reach Ollama: {e}. Make sure Ollama is running "
                        f"and the model is pulled (`ollama pull qwen3:4b`)."
                    )
