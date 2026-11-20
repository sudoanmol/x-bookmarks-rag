"""Translate foreign chunks into English with a local model in Ollama.

Translations are cached by the hash of the original chunk text. `index.build`
then stores the English in chunks.text and the original in chunks.source_text,
so BM25 and the embedding both see English.
"""

from __future__ import annotations

import difflib
import html
import re
import sqlite3
from collections.abc import Callable

import ollama

from . import db
from .chunk import Chunk

MODEL = "gemma4:e4b"
# Long text goes in paragraph-aligned pieces: a small model keeps to the
# instructions, and drops less, on short input.
PIECE_CHARS = 1_500
ENGLISH = "ENGLISH"

SYSTEM = (
    "You translate text into English. Reply with the English translation only: "
    "no preface, no notes, no quotes. Keep the leading label (the text before the "
    "first colon), @handles, URLs, code, numbers, [m:ss] timestamps, and line "
    f"breaks as they are. If the text is already English, reply with exactly {ENGLISH}."
)

# X tags that do not name a language: no text, media only, unknown, art.
NOT_LANGUAGES = {"zxx", "qme", "und", "art"}
LETTER = re.compile(r"[^\W\d_]")
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")

Translator = Callable[[str], str | None]


def is_candidate(piece: Chunk) -> bool:
    """Worth asking the model. A false positive costs one call, nothing more.

    X's tag is wrong on many short posts, and untagged pages can hold foreign
    text, so either signal is enough: a foreign tag, or mostly non-Latin letters.
    """
    lang = (piece.lang or "").lower()
    if lang and not lang.startswith("en") and lang not in NOT_LANGUAGES:
        return True
    letters = LETTER.findall(piece.text)
    if len(letters) < 5:
        return False
    return len(LATIN.findall(piece.text)) / len(letters) < 0.7


def pieces(text: str) -> list[str]:
    """Paragraph-aligned pieces of at most PIECE_CHARS, hard-cut if one is longer."""
    out: list[str] = []
    for para in text.split("\n\n"):
        while len(para) > PIECE_CHARS:
            out.append(para[:PIECE_CHARS])
            para = para[PIECE_CHARS:]
        if out and len(out[-1]) + len(para) + 2 <= PIECE_CHARS:
            out[-1] += "\n\n" + para
        else:
            out.append(para)
    return out


def keep_original(piece: str, reply: str) -> bool:
    """The piece is English already, or the reply cannot be its translation.

    gemma4:e4b never answers ENGLISH: it repeats English text, sometimes with
    entities decoded or blank lines added. A real translation shares almost
    nothing with its source, so 95% similarity cannot be one. It also drops
    lines from long English text, such as a caption's Image: line. English
    runs longer than CJK and about as long as Spanish, so a reply under 60% of
    the source's length lost content.
    """
    def norm(text: str) -> str:
        return " ".join(html.unescape(text).split())

    source, answer = norm(piece), norm(reply)
    return (
        reply == ENGLISH
        or len(answer) < 0.6 * len(source)
        or difflib.SequenceMatcher(None, source, answer).ratio() >= 0.95
    )


def ollama_translator(chat=ollama.chat) -> Translator:
    """One call per piece. Returns None when every piece is already English."""

    def ask(text: str) -> str:
        reply = chat(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            think=False,
            options={"temperature": 0, "num_ctx": 8192},
        )
        return (reply.message.content or "").strip()

    def translate(text: str) -> str | None:
        parts = [(p, ask(p)) for p in pieces(text)]
        if all(keep_original(p, reply) for p, reply in parts):
            return None
        return "\n\n".join(p if keep_original(p, reply) else reply for p, reply in parts)

    return translate


def pending(
    conn: sqlite3.Connection, *, exclude: frozenset[str] = frozenset()
) -> list[tuple[str, Chunk]]:
    """(hash, chunk) for every candidate the cache has not seen, from the very
    chunks `xbm index` would build."""
    from .index import _collect, _hash  # index imports this module

    known = lookup(conn)
    out: dict[str, Chunk] = {}
    for chunks in _collect(conn).values():
        for piece in chunks:
            key = _hash(piece.text)
            if piece.source not in exclude and key not in known and is_candidate(piece):
                out[key] = piece
    return list(out.items())


def lookup(conn: sqlite3.Connection) -> dict[str, str | None]:
    """hash -> English, or None for text the model called English already."""
    return {r["hash"]: r["text"] for r in conn.execute("SELECT hash, text FROM translations")}


def save(conn: sqlite3.Connection, key: str, source_text: str, text: str | None) -> None:
    conn.execute(
        """
        INSERT INTO translations(hash, source_text, text, model, updated_at)
        VALUES(?, ?, ?, ?, ?)
        ON CONFLICT(hash) DO UPDATE SET
            text = excluded.text, model = excluded.model, updated_at = excluded.updated_at
        """,
        (key, source_text, text, MODEL, db.now_iso()),
    )
    conn.commit()


def run(
    conn: sqlite3.Connection,
    candidates: list[tuple[str, Chunk]],
    *,
    translator: Translator | None = None,
    on_progress=None,
) -> dict[str, int]:
    translator = translator or ollama_translator()
    tally = {"translated": 0, "english": 0, "failed": 0}
    for done, (key, piece) in enumerate(candidates, 1):
        try:
            english = translator(piece.text)
        except Exception as exc:
            tally["failed"] += 1
            if on_progress:
                on_progress(done, len(candidates), piece, f"{type(exc).__name__}: {exc}"[:200])
            continue
        save(conn, key, piece.text, english)
        tally["english" if english is None else "translated"] += 1
        if on_progress:
            on_progress(done, len(candidates), piece, None)
    return tally
