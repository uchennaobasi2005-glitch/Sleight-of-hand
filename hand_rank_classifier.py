"""
Standalone supervised-ML add-on: trains an actual classifier (not a rule
table) to recognize a poker hand's category from its five raw cards,
with a real train/test split and an accuracy score you can quote directly
to your professor.

This uses the classic UCI Poker Hand dataset -- a different game shape
than your own Hold'em hands (it's 5-card hand classification, not
preflop decision-making), so it's intentionally kept separate from
scoring.py/clustering.py rather than forced into that pipeline. Its job
is to be a clean, unambiguous example of "a trained model with an
evaluation metric" that you can point to if your professor pushes on
"where's the model" -- a second, independent answer alongside the
rule-based scorer and the k-means clusters.

Run: python hand_rank_classifier.py
(First run needs: pip install ucimlrepo)
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

HAND_NAMES = {
    0: "Nothing",
    1: "One pair",
    2: "Two pairs",
    3: "Three of a kind",
    4: "Straight",
    5: "Flush",
    6: "Full house",
    7: "Four of a kind",
    8: "Straight flush",
    9: "Royal flush",
}


def main():
    print("Downloading UCI Poker Hand dataset (1,025,010 hands)...")
    poker_hand = fetch_ucirepo(id=158)
    X = poker_hand.data.features
    y = poker_hand.data.targets.values.ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"Training on {len(X_train):,} hands, testing on {len(X_test):,} hands...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.2%}")
    print("\nPer-class performance (rare hands like royal flush will have few examples):")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[HAND_NAMES[i] for i in sorted(HAND_NAMES)],
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
