"""
Calls a local Ollama model with the hand's score plus the retrieved
strategy notes (RAG), and returns exactly three sentences of coaching.

Requires Ollama running locally (the llama icon in the menu bar) with a
model pulled. Change MODEL_NAME below to use a different pulled model.

How the answer is kept to three sentences:
- The prompt tells the model to start its answer with the word FEEDBACK:
  and to write exactly three sentences.
- qwen3 is a "thinking" model and sometimes prints its reasoning before
  the answer. extract_feedback() throws that reasoning away: it keeps only
  the text after the last FEEDBACK: marker and cuts it to three sentences.
"""

import re

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen3:4b"
TIMEOUT_SECONDS = 300
MARKER = "FEEDBACK:"
MAX_SENTENCES = 3


def build_prompt(hand: dict, retrieved_notes: list) -> str:
    notes_block = "\n".join(f"- {n}" for n in retrieved_notes)
    return f"""You are a poker coach reviewing one hand for a student player.

Hand summary:
- Hole cards: {hand['hole_cards']} ({hand['hand_tier']})
- Position: {hand['position']}
- Pot odds faced: {hand['pot_odds']:.2f}
- Action taken: {hand['action_taken']}
- Textbook expected action: {hand['expected_action']}
- Decision score: {hand['score']} (1 = matched baseline, 0 = close, -1 = clear leak)
- Estimated cost of this decision: {hand['ev_loss_bb']} big blinds

Relevant strategy notes:
{notes_block}

Write exactly three sentences of feedback for the player.
Sentence 1: say plainly whether this was a good decision.
Sentence 2: say why, using the strategy notes.
Sentence 3: give ONE concrete adjustment for next time.

Rules: do not show your reasoning, do not repeat the hand summary, and do
not use headings, lists or bullet points.
Begin your answer with the word {MARKER} and then write the three sentences."""


def split_sentences(text: str) -> list:
    """Split text into sentences at . ! or ? followed by a new sentence."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])", text)
    return [p.strip() for p in parts if p.strip()]


def extract_feedback(text: str) -> str:
    """Return only the three feedback sentences from the model's raw output."""
    # Remove reasoning the model wrapped in <think> tags.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        # Reasoning with only a closing tag: keep what comes after it.
        text = text.rsplit("</think>", 1)[1]
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)

    # Keep only what follows the last FEEDBACK: marker, if the model used it.
    marker_at = text.upper().rfind(MARKER)
    after_marker = text[marker_at + len(MARKER):] if marker_at != -1 else ""

    def tidy(t: str) -> str:
        t = re.sub(r"[*#`]", "", t)          # drop markdown symbols
        return re.sub(r"\s+", " ", t).strip()  # one line, single spaces

    sentences = split_sentences(tidy(after_marker))
    if sentences:
        return " ".join(sentences[:MAX_SENTENCES])

    # No marker: the answer is at the end, so keep the last three sentences.
    sentences = split_sentences(tidy(text))
    return " ".join(sentences[-MAX_SENTENCES:])


def get_coaching_feedback(hand: dict, retrieved_notes: list) -> str:
    prompt = build_prompt(hand, retrieved_notes)
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    feedback = extract_feedback(response.json().get("response", ""))
    if not feedback:
        return "The model returned an empty answer. Click the button again."
    return feedback
