"""
SQLite database layer for Sleight of Hand.

Why SQLite: it's a single file, needs no server to install or configure,
and is more than enough for a few dozen-to-hundred poker hands. This is
the "data scored in a database" piece your professor asked for: every
hand gets its computed score and cluster written back into this table.
"""

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "sleight_of_hand.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS hands (
    hand_id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT,
    hole_cards TEXT,
    hand_tier TEXT,
    hand_tier_num INTEGER,
    position TEXT,
    position_num INTEGER,
    num_players INTEGER,
    stack_bb REAL,
    pot_bb REAL,
    bet_to_call_bb REAL,
    pot_odds REAL,
    action_taken TEXT,
    expected_action TEXT,
    score INTEGER,
    ev_loss_bb REAL,
    result_bb REAL,
    cluster_id INTEGER,
    notes TEXT
);
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute(SCHEMA)
    conn.commit()
    conn.close()


def insert_hand(record: dict) -> int:
    """record must have keys matching the columns above (cluster_id can be None until clustering runs)."""
    conn = get_connection()
    cols = ", ".join(record.keys())
    placeholders = ", ".join("?" for _ in record)
    cur = conn.execute(
        f"INSERT INTO hands ({cols}) VALUES ({placeholders})", list(record.values())
    )
    conn.commit()
    hand_id = cur.lastrowid
    conn.close()
    return hand_id


def fetch_all_hands():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM hands ORDER BY hand_id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_cluster_ids(hand_id_to_cluster: dict):
    conn = get_connection()
    for hand_id, cluster_id in hand_id_to_cluster.items():
        conn.execute(
            "UPDATE hands SET cluster_id = ? WHERE hand_id = ?",
            (int(cluster_id), hand_id),
        )
    conn.commit()
    conn.close()
