# x-bookmarks-rag

Natural-language search over the owner's X (Twitter) bookmarks. It captures
bookmarks with a real browser, extracts the full text behind articles and
links, embeds everything locally, and searches with hybrid retrieval.

No X API, and no API keys. Everything runs on this machine. Modal (owner's free
credits) is optional: `--modal` runs captions or transcripts on its GPUs, which
only pays off for a big backfill.

The pipeline and MCP server are done.

**This file is the handoff.** Read all of it before you change anything. Many
rules below cost hours to learn. The reasons are given so you can tell when a
rule stops applying.

---

## 1. Rules you must not break

These come from the owner. They override your defaults.

| Rule | Why |
| --- | --- |
| Use `uv` for everything: `uv run`, `uv add`, `uv venv`. | Project standard. |
| Add dependencies with `uv add`. Never hand-edit `pyproject.toml`. | Keeps the lock file correct. |
| Use `trash`, never `rm`. | A hook blocks `rm`. |
| Never pass `-c user.email` or `-c user.name` to git. | The global git config is already correct. The owner had to clean up commits once because of this. |
| Never commit secrets. | The X session file is the one secret (below). |
| Push only when the owner asks. | |
| Do not add backward compatibility, fallbacks, or migrations. Remove the old path. | Owner's rule. See §6, lesson 11, for how schema changes are done here. |
| Do not build speculative abstractions. Build the simplest thing that fully meets the requirement. | Owner's rule: "refuse to solve problems we don't have". |
| Fix the class, not the case (owner, 2026-12-21: "generalized fixed over targetted fixes always!!"). A failure is one example: find every sibling and fix the shared layer. | A sync should need an agent only when something new breaks. |
| Measure before you design. Look at the real data first. | Every good decision in this repo came from doing this. Every mistake came from skipping it. |

### The session file

`~/.config/x-bookmarks/state.json` (mode 0600) holds a **live X login**. It sits
outside the repo on purpose.

- Never copy it into the repo.
- Never print its contents.
- Only X Article pages may use it. Every external page gets a browser context
  with **no** storage state, so a third-party site never sees the login.

---

## 2. Commands

```bash
uv run xbm setup      # the whole first-run setup, asked step by step (--yes takes defaults)
uv run xbm login      # opens a browser; the owner signs in by hand
uv run xbm sync       # every stage below, in order, on what is new
uv run xbm status     # the last sync, coverage per stage, readiness of each service
uv run xbm capture    # capture new bookmarks since the watermark
uv run xbm inspect    # report what the captured data contains
uv run xbm normalize  # rebuild the DB from raw pages on disk
uv run xbm replies    # the post each saved reply answers, no login (--limit, --retry)
uv run xbm extract    # fetch full text behind articles and links
uv run xbm caption    # gemma4:e4b in Ollama (--limit, --retry, --modal)
uv run xbm transcribe # MLX Whisper on this Mac (--limit, --retry, --modal)
uv run xbm translate  # gemma4:e4b in Ollama over foreign chunks
uv run xbm index      # chunk and embed  (--rebuild, --no-* exclusions)
uv run xbm search "..."  # hybrid search  (-n, --author, --source)
uv run xbm eval       # known-item (eval.tsv) and graded (eval_queries.jsonl) scores
uv run xbm eval --grade  # grade unjudged top-10 results with headless claude -p
uv run xbm agent-eval --runs 2  # real tasks through headless Claude Code (--history, --server-src)
uv run xbm schedule   # install the launchd job for a daily sync (--hour)
uv run xbm backup     # run the backup command from config.toml now
uv run xbm restore <folder>  # install a restored backup as the data folder (--replace)

uv run pytest -q      # 352 tests, all offline, ~2s
```

`xbm setup` installs and starts everything the chosen sources need: Ollama
with `embeddinggemma` (and `gemma4:e4b` for photos or translation), Whisper and
`ffmpeg` for videos, and Playwright's Chromium.

**The data folder is `~/.local/share/x-bookmarks`** (`XBM_DATA_DIR`
overrides it), outside the code, so `uv tool install` can replace the code
without touching the data. Below, `data/` means that folder.

The owner also has a global `xbm` and `xbm-mcp`, from
`uv tool install --editable .` in the main checkout, so code changes apply at
once. Run that with `--force` after a dependency changes. See §6, lesson 28.

---

## 3. Architecture

Data flows one way. Each stage only reads what the stage before it wrote.

```
X GraphQL  ->  capture  ->  raw pages (JSON on disk)
                              |
                           parse + normalize
                              |
                           bookmarks / authors / media / links
                              |
                    extract (Playwright + Defuddle)  ->  documents
                    caption (Ollama, or Modal + vLLM)    ->  captions
                    transcribe (MLX, or Modal Whisper) ->  documents (kind video)
                    translate (Ollama)               ->  translations
                              |
                           chunk  ->  embed  ->  chunks + chunk_vec + chunk_fts
                              |
                           search (RRF over vector + BM25)
```

| Module | Job |
| --- | --- |
| `config.py` | Paths, URLs, pacing, and the exclusions in `config.toml`. |
| `session.py` | Saves and loads the browser storage state. |
| `capture.py` | Drives the bookmarks page, reads the first page from its HTML, and intercepts the GraphQL responses that scrolling loads. |
| `parse.py` | Turns a GraphQL page into rows. Network-free, so it is fully testable. |
| `normalize.py` | Rebuilds the DB from raw pages. |
| `db.py` | Schema and idempotent upserts. Owns **all** tables. |
| `extract.py` | Renders pages and pulls readable text with Defuddle. |
| `caption.py` | Captions photos in Ollama, or in a Modal app (vLLM on one H100). |
| `transcribe.py` | Whisper through MLX behind a voice detector, or a Modal app (faster-whisper on up to 8 L4s). Writes `documents` rows. |
| `translate.py` | Picks foreign chunks, translates them in Ollama, caches by text hash. |
| `replies.py` | Fetches the post each bookmarked reply answers from FxTwitter, with no cookies, and saves the answer to `data/raw/replies/`. Still reads the embed endpoint's answers saved before 2026-12-21. |
| `chunk.py` | Turns rows, documents, and captions into embeddable pieces. |
| `embed.py` | Ollama calls. Asymmetric prefixes (§6, lesson 13). |
| `index.py` | Builds `chunks`, `chunk_vec`, `chunk_fts`. Owns the vec0 connection. |
| `search.py` | Hybrid retrieval with reciprocal rank fusion, snippets, and browsing. |
| `evaluate.py` | Known-item scores (`data/eval.tsv`) and graded scores of real queries: pooling, nDCG@10, Recall@25. |
| `agent_eval.py` | Runs real tasks through headless Claude Code with only the bookmark tools; counts calls and tokens, grades the cited bookmarks. |
| `judge.py` | Relevance grades 0/1/2 from headless `claude -p --model claude-sonnet-5-5`, which runs on the owner's subscription. |
| `sync.py` | One sync at a time (a file lock), its recorded outcome, coverage counts, service checks. |
| `mcp_server.py` | Stdio MCP tools for search, bookmark details, document reading, and sync. |
| `inspect.py` | The gate report that drives build decisions. |
| `wizard.py` | `xbm setup`: the questions, config.toml, model downloads, agent registration, the launchd job. |
| `cli.py` | Typer entry point. |

### Two connection functions. Do not mix them.

- `db.connect()` — plain SQLite. Use for everything normal.
- `index.connect()` — **loads the sqlite-vec extension.** Any query touching
  `chunk_vec` fails with `no such module: vec0` without it.

---

## 4. Data model

All tables live in `db.py`. `data/bookmarks.db`, WAL mode, `busy_timeout=30000`.

| Table | Notes |
| --- | --- |
| `authors` | `author_id` PK, `screen_name`, `name`, `avatar_url`, `verified`, `description`. Quoted-post authors are deliberately **not** stored. |
| `bookmarks` | `tweet_id` PK, `sort_index`, `text`, `is_long`, `lang`, `quoted_text`, `article_id`, `article_title`, `article_preview`, `removed_at`. |
| `media` | `media_key` PK, `kind` (photo/video/animated_gif), `url`, `alt_text`, `duration_ms`, `bitrate`, **`small_url`/`small_bitrate`**. |
| `links` | `(tweet_id, url)` PK, `domain`, `title`, `description`, `from_card`. |
| `documents` | `url` PK, `kind` (x_article/link/video), `tweet_id` (NULL for links), `title`, `body` (**HTML**), `word_count`, `attempts`, `error`. |
| `bookmark_documents` | View: which documents each bookmark has. A linked page belongs to **every** bookmark that links it, through `links`. Read documents through this, never `documents.tweet_id`. |
| `replies` | `tweet_id` PK (the bookmarked reply), `parent_id` (filled by normalize from `in_reply_to_status_id_str`), `author`, `text`, `attempts`, `error`. No FK: normalize must never cascade fetched text away. |
| `captions` | `media_key` PK, `text`, `model`, `attempts`, `error`. No FK to `media`: `replace_media` deletes and reinserts on every normalize. |
| `translations` | `hash` PK (of the original chunk text), `source_text`, `text` (NULL = already English), `model`. |
| `chunks` | `id`, `tweet_id`, `source` (post/quote/reply_to/article/link/image/video), `ref`, `position`, `title`, `text`, `source_text`, `lang`, `hash`. |
| `chunk_vec` | vec0 virtual table, `FLOAT[768]`. |
| `chunk_fts` | fts5 external-content table over `chunks.text`, Porter stemmed. |
| `sync_state` | `watermark` = highest `sort_index` seen. `last_sync_at` (last clean capture), `last_full_at`, and the current run: `sync_started_at`, `sync_stage`, `sync_finished_at`, `sync_failed`. |
| `raw_pages` | Every captured GraphQL page. **The DB can always be rebuilt from these.** |

Two design points worth keeping:

- **Soft delete.** Un-bookmarking sets `removed_at`, so captions survive.
- **`sort_index`, not post time.** It orders by *bookmark* time, which is what
  incremental sync needs.

---

## 5. Decisions already made. Do not re-open these.

**Embedding model: `embeddinggemma`.** Benchmarked against 4 alternatives on 55
generated queries over the real corpus.

| Model | Dims | R@1 | R@5 | MRR |
| --- | --: | --: | --: | --: |
| **embeddinggemma** | 768 | **0.564** | 0.727 | **0.642** |
| qwen3-embedding:0.6b | 1024 | 0.509 | 0.818 | 0.626 |
| bge-m3 | 1024 | 0.455 | 0.727 | 0.583 |
| nomic-embed-text | 768 | 0.436 | 0.618 | 0.536 |

At 55 queries the 95% band is about ±0.13, so **no model separates**. The
decision was made on speed: 3,437 chunks embed in about 2 minutes, where a 4B
model needs 30 to 60. The benchmark measured dense retrieval alone; the real
system also runs BM25, which narrows the gap further. The rejected models were
deleted to free 17.4 GB.

**Depth-1 crawling: none.** The owner chose this after seeing the numbers:
5,342 outbound URLs, about 2.2 hours, and roughly 7x index growth, dominated by
GitHub repository navigation and documentation sidebars. Nothing is lost —
the outbound links are still inside `documents.body`, so this can be turned on
later without re-fetching.

**No LLM answer layer.** The owner will use this mostly through MCP, where the
agent is already the model. Pre-summarizing would compress the evidence, and
the agent would then summarize the summary. Retrieval returns passages; the
caller reasons.

**One vector space** for all content types, rather than separate indexes.

**Search changes are scored, not assumed.** `xbm eval` runs 56 queries written
from a seeded sample of real passages. They live in `data/eval.tsv`, gitignored
because they name real bookmarks. At 56 queries the 95% band is about ±0.1, so
none of these separate cleanly:

| Change, applied in turn | R@1 | R@5 | MRR | Outcome |
| --- | --: | --: | --: | --- |
| Baseline | 0.732 | 0.857 | 0.790 | |
| Porter stemming | 0.732 | 0.911 | 0.798 | Kept |
| Page title in EmbeddingGemma's title slot | 0.750 | 0.893 | 0.820 | Kept: link MRR 0.804 to 0.872, but article R@5 0.875 to 0.625 |
| Also the title in BM25 | 0.750 | 0.893 | 0.818 | Dropped: every chunk of a page matches its title, which blurs search inside a page |
| Also the post text on link chunks | 0.750 | 0.911 | 0.817 | Dropped: link MRR fell to 0.786 |
| 2,000-character chunks, title slot on | 0.714 | 0.911 | 0.808 | Dropped: 74% more chunks, no gain |

**Search is also scored on real queries, graded.** The known-item set
favours keyword matches, because each query was written from one passage, and
it predates 541 of the 1,752 bookmarks. So since 2026-12-11 `xbm eval` also
scores `data/eval_queries.jsonl`: 50 queries agents really sent to
`search_bookmarks`, from 61 distinct ones in the Claude Code chats, near
duplicates removed, filters and limits kept. Each query's pool is the hybrid
top 30 plus the dense-only and keyword-only top 25 (1,889 pairs; depth 30 for
all three was 2,206). Every pair was graded 0/1/2 by `claude-sonnet-5-5`
through `claude -p` and cached in `data/judgments.jsonl`: 1,118 zeros, 498
ones, 273 twos. Regrading 100 sampled pairs agreed on 89 exactly and on 92 for
relevant-or-not. One query (an author filter) has nothing relevant and stays
out of the means.

| Search | nDCG@10 | R@25 | Known-item R@1 | R@5 | MRR |
| --- | --: | --: | --: | --: | --: |
| Hybrid, 2026-12-11 | 0.687 | 0.734 | 0.732 | 0.893 | 0.803 |

**Agents are scored end to end too.** `xbm agent-eval` runs 10 tasks drawn
from the real chats (`data/agent_tasks.jsonl`, "find bookmarks about X saved
since Y and summarise the 3 best") through `claude -p --model
claude-sonnet-5-5` with only the four read-only tools, no settings and no
hooks. Each answer's cited bookmarks are graded against that task's graded
query; one outside the query's filters counts as wrong, and an unjudged one is
graded and cached. Agent runs vary a lot (one task took 3 calls, then 10), so
run at least 2 per task and compare means, not single runs.

Hits that carry the post and title, and a batched leaner `get_bookmark`
(2026-12-11, 10 tasks × 2 runs each):

| Server | Tool calls | get_bookmark calls | Tokens | Tool result chars | Cited | Cited relevant | Cited grade 2 |
| --- | --: | --: | --: | --: | --: | --: | --: |
| Before | 3.40 | 0.55 | 45,536 | 52,023 | 5.1 | 0.94 | 2.8 |
| After | 2.85 | 0.20 | 43,516 | 41,502 | 5.3 | 0.96 | 2.9 |

Fewer calls and a fifth less tool output for the same answer quality. Tokens
barely move, because about 27,000 of every run is Claude Code's own prompt and
the tool schemas, and the per-task spread is wider than the gain.

To find the real queries again:
`rg -o --no-filename '"name":"mcp__x-bookmarks__search_bookmarks","input":\{[^}]*\}' ~/.claude/projects`.

**No reranker.** Tested 2026-12-11: a cross-encoder reorders the hybrid top
30, reading each hit's title, post (300 characters) and best passage, through
sentence-transformers on the Mac's GPU, one model at a time. It was scored
alone and fused with the hybrid order by RRF. The band is a paired bootstrap
95% interval of the nDCG@10 change over the 49 graded queries.

| Reranker | nDCG@10 | 95% band of the change | Known R@1 | Known MRR | Latency per query | GPU memory |
| --- | --: | --- | --: | --: | --: | --: |
| None (hybrid) | 0.687 | | 0.732 | 0.803 | | |
| ms-marco-MiniLM-L6-v2 | 0.638 | −0.096 to −0.010 | 0.607 | 0.670 | 153 ms | 1.1 GB |
| same, fused | 0.679 | −0.043 to +0.021 | 0.589 | 0.694 | | |
| bge-reranker-v2-m3 | 0.659 | −0.077 to +0.016 | 0.589 | 0.677 | 3.1 s | 4.3 GB |
| same, fused | 0.692 | −0.020 to +0.027 | 0.625 | 0.737 | | |
| Qwen3-Reranker-0.6B (seq-cls) | 0.390 | −0.366 to −0.231 | 0.054 | 0.162 | 6.5 s | 8.6 GB |

None beats the noise band on the graded queries, and every one lowers
known-item R@1. Qwen3's scores come from plain (query, document) pairs
without its instruction template, so they say nothing about the model, but
6.5 s and 8.6 GB rule it out on an 18 GB Mac anyway. Revisit only with a
reranker that understands short social posts, not web passages.

**Transcription stays on Whisper** (owner, 2026-12-11: "lets just keep
whisper"). Parakeet and Cohere Transcribe 2 score better on public tests, but
only 175 clips here hold speech, and the 8 video eval queries cannot show a
gain. Parakeet Unified is also English-only and has no Python MLX loader.

**A saved reply carries the post it answers, fetched without the login**
(owner, 2026-12-11, after parking thread capture: "sure fix this"). 140 of
1,753 bookmarks are replies, and many say nothing alone: one is just
"@the_P_God https://AnywhereButDenver.com". `replies.py` reads the parent
from X's public embed endpoint (`cdn.syndication.twimg.com/tweet-result`),
which sends no cookies, so the account is never at risk. The first run took
140 requests at 1 to 2 s with no refusal: 139 parents, 1 deleted. The
endpoint cuts a long post to about 275 characters (25 of 138 parents), and
oEmbed cuts it too, so a long parent's full text comes from FxTwitter
(`api.fxtwitter.com`, open source, no login; owner said "go" on 2026-12-11
knowing it sees the public post IDs asked for). Those 25 went from 7,193 to
21,435 characters. Neither returns replies, so the thread below a post still
needs the parked branch. Indexed as source `reply_to`: known-item R@1 0.732
to 0.714 (one link query swapped with a near duplicate, inside the noise),
graded nDCG@10 0.686 to 0.685, and a query about the parent's words finds
the reply first.

On 2026-12-21 X closed the embed endpoint: it answered `{"error":"Forbidden."}`
for every post, and react-tweet's own server on Vercel got the same, so it was
not this address. Parents now come from FxTwitter alone, one request each.
The 141 answers already saved from the endpoint still derive their rows.

**YouTube speech is not captured.** yt-dlp got HTTP 429 fetching captions on the
first request, so a fix needs more than a caption fetch.

**Translation is per chunk, cached by text hash.** `xbm translate` builds the
same chunks `xbm index` would, and asks about a chunk when its X tag is not
English or its letters are mostly non-Latin. X's tag is wrong on most short
posts ("ro", "de", "pt" on English text), so the model replies `ENGLISH` for
those and the cache stores NULL. `index.build` puts the English in
`chunks.text` and the original in `chunks.source_text`. Of 35 candidates, 13
were really foreign: 4 Chinese and 3 Japanese posts or quotes, their
screenshots, a Chinese gist and repo page, a Japanese video, a Spanish post.
Groq's `gpt-oss-120b` did that work until 2026-11-20; it now runs in Ollama,
which needs no key. Long text still goes in paragraph-aligned pieces of 1,500
characters, because a small model keeps to the instructions better on short input.

**Captions and transcripts run on this Mac; Modal is for backfills.** The
first backfill ran on Modal: `Qwen/Qwen3.8-27B-FP8` under vLLM on one H100
captioned 583 photos in about 15 GPU minutes, and faster-whisper on 8 L4s did
51.2 hours of video in under 6 minutes. A daily sync brings a few dozen items,
and the free credits run out ($30 a month; the 2026-11-20 sync hit the spend
limit). Measured on the owner's M3 Pro (18 GB): `gemma4:e4b` captions in 7 to
13 s a photo and recovers 83% of the words the 27B model read off 10
text-heavy photos. MLX Whisper `large-v3-turbo` runs about 13 times faster than
real time. Two alternatives were dropped: `qwen3-vl:8b` ignores `think: false`,
thinks through its whole 2,048-token budget, and returns nothing; running
`gemma4:12b` froze the Mac (§6, lesson 33). `--modal` keeps the GPU path for a big backfill. **The owner pays for
every GPU second: after any Modal run, confirm `modal container list --json`
prints `[]`.** The Modal apps are ephemeral (`app.run()`), so they stop when
the command exits.

**Transcripts are `documents` rows.** A transcript is a `documents` row with `kind = 'video'`, keyed
by `https://x.com/<handle>/status/<id>/video/<n>`, with one `<p>` per minute
led by `[m:ss]`. So chunking, search, and `read_document` (paging and query)
needed no new code. `READABLE_SQL` exempts transcripts from the 60-word page
floor. A clip with no speech is stored with `word_count = 0`: done, never
served.

---

## 6. Hard-won lessons

Each of these cost real time. Do not rediscover them.

### Playwright and X

1. **The GraphQL query ID changes on every X frontend deploy.** Match only the
   trailing operation name (`BookmarkTimeline`), never the full path or host.
2. **Never make blocking calls inside a Playwright event handler** in the sync
   API. Collect `Response` objects in the handler; read bodies in the main flow.
3. **X throttles one session across concurrent browsers.** The first parallel
   run returned 61 of 153 articles empty. Every one succeeded on a serial
   retry. Articles now use `ARTICLE_WORKERS = 1`; links keep `WORKERS = 4`,
   because they spread over hundreds of hosts.
4. **Never scroll an X Article page.** The view mounts and unmounts surrounding
   elements as you move, so scrolling makes extraction *worse* — measured at
   542 words after two scrolls and 449 after four, against 478 with no scroll.
   The GraphQL `content_state` is captured in parallel as the authoritative
   copy and proves the render was complete.
5. **`bypass_csp=True` is required.** GitHub otherwise blocks script injection.
6. **Playwright's sync API is bound to its creating thread.** Each worker
   thread must build its own `sync_playwright()`, browser, and DB connection.
7. **Rewrite arXiv `/pdf/` to `/abs/`.** A PDF URL makes the browser start a
   download instead of rendering. `looks_like_a_file()` guards the rest.
8. **JavaScript apps can be empty at `domcontentloaded`.** Retry once on
   `networkidle` before calling an extraction thin.

### Everything else

9. **Whisper invents words over silence.** On a clip with audio but no
   speech, MLX Whisper returned "Thank you." with `no_speech_prob` 0.0, so the
   threshold cannot catch it. A Silero voice detector picks the speech spans
   first, and Whisper hears only those (`clip_timestamps`). A clip with no
   audio track at all makes ffmpeg fail, so `ffprobe` checks for one first:
   3 of 4 "silent" clips sampled had none.
10. **Defuddle returns HTML, not markdown**, even with `markdown: true`. That
    is fine and deliberate: `documents.body` keeps HTML because the `<a href>`
    and `<img src>` inside are what later layers need. Markup comes off at
    chunk time in `chunk.to_text()`.
11. **Schema changes: drop and rebuild, never migrate.** `CREATE TABLE IF NOT
    EXISTS` will not add a column to an existing table, and the owner forbids
    migrations. `raw_pages` makes rebuilding safe.
12. **SQLite: `LIMIT` goes after `UNION ALL`.** Wrap each side in a subquery.
13. **embeddinggemma uses asymmetric prefixes.** Documents get
    `title: none | text: `, queries get `task: search result | query: `.
    Using the wrong one is a real handicap. See `embed.py`.
14. **Verify test expectations against real output before trusting them.** Two
    early test failures were wrong expectations, not wrong code.
15. **Cards name their target by t.co**, so resolve the short link. Guessing
    which link a card belongs to attached cards to the wrong URL.
16. **Store the smallest MP4, not the best.** Transcription wants speech, not
    pixels. A 44.5-minute clip is 3.3 GB at top bitrate and 81 MB at 256 kbps.
    Across 40 bookmarks this was 10.73 GB versus 0.27 GB, a 40x saving.
17. **Do not FK `captions` to `media`.** `replace_media` deletes and reinserts
    on every normalize. `ON DELETE CASCADE` would wipe every caption on
    `xbm sync`. `documents` has no FK for the same reason.
18. **vLLM FP8 needs a CUDA devel image.** DeepGEMM compiles kernels at
    startup and asserts on a missing CUDA toolkit. `debian_slim` has none.
    Use `nvidia/cuda:<ver>-devel`, matched to the vLLM wheel (0.30 → CUDA 13).
19. **Qwen3.8 is a hybrid Mamba model.** vLLM's default `max_num_seqs=1024`
    exceeds its Mamba cache blocks on an H100 (796). Set it to the batch size.
20. **A raise in Modal `@enter` crash-loops on the GPU** while the client
    waits. `caption.Model.load` keeps the error and fails the first call
    instead, so the run ends and the app stops.
21. **Finish the Modal `.map()` generator.** Leaving it unfinished closes it
    inside `app.run()` and raises `aclose(): asynchronous generator is already
    running`. In `zip`, put the generator first.
22. **Incremental sync stops one page after the watermark hit.** An earlier
    version only stopped when a scroll returned no pages, so it walked all 69.
23. **faster-whisper 1.2.1 needs PyAV below 19.** PyAV 19 removed the
    `metadata_errors` argument it passes to `av.open`.
24. **faster-whisper's `decode_audio` drops invalid data without a word.** A
    damaged download decodes to nothing and looks silent: a 2-hour podcast
    came back empty once. The container checks the byte count against
    `Content-Length`, and treats audio with no detected language as an error.
25. **A linked page has many owners.** 28 URLs are bookmarked more than once.
    Link documents used to carry the first bookmark's `tweet_id`, so the
    others could not find or read their own page. Ownership now comes from
    `links` through the `bookmark_documents` view, and a shared page is
    chunked once per bookmark.
26. **A capture with no media or links is the truth.** `normalize` replaces
    them unconditionally, so a stale photo and its caption leave the index.
27. **`db.connect()` runs the schema on every connection, and workers connect
    at once.** A `DROP VIEW` plus `CREATE VIEW` there made extract workers die
    with `view bookmark_documents already exists`. Keep the schema safe to run
    concurrently. `extract.run` raises when a worker crashes, because the
    tally alone read `0 extracted 0 failed`.
28. **`uv tool install` ignores `uv.lock`.** The global tool resolves its own
    versions, so its Python and Playwright can differ from `.venv`. Install its
    browser with
    `~/.local/share/uv/tools/x-bookmarks-rag/bin/playwright install chromium`.
    `.venv` has no browser, so run `xbm extract`, not `uv run xbm extract`.
    A `--force` reinstall can upgrade Playwright, which then wants a browser
    build that is not downloaded: every extract worker crashed on 2026-11-20.
    `xbm status` and `sync_status` launch the browser to catch this, and
    `xbm setup` installs the build its own Playwright wants. The owner's
    `update` command upgrades the tool too: it did on 2026-12-21. Every browser
    now launches real Chrome first (lesson 42), so a missing build only
    matters if Chrome is gone.
29. **A Google Sheet renders no readable text**, even at `/htmlview`. Public
    sheets export as CSV without a login, so `extract_sheet` skips the browser.
    It reads the first tab only, and private sheets fail with a 401.
30. **The title goes in a column, not the chunk text.** Translations are cached
    by a hash of the chunk text, so editing the text would discard them.
31. **Only a full walk that reached the end may mark removals.** One cut short
    (timeout, `--max-pages`) used to soft-delete every bookmark it never
    reached. `_capture` now checks `stop_reason == "end_of_list"`. The real
    end is a page with no posts; scrolling that stops loading is `stalled`,
    never the end (lesson 43).
32. **launchd starts jobs with a bare PATH** (`/usr/bin:/bin:/usr/sbin:/sbin`),
    which has no Homebrew `ffprobe`. `xbm schedule` writes Homebrew's folder
    into the job's `EnvironmentVariables`.
33. **One model in memory at a time; `gemma4:e4b` is the ceiling.** On the
    owner's 18 GB M3 Pro with a 94%-full disk, testing `gemma4:12b` while
    another model was likely still loaded froze the Mac and needed a hard
    restart. Ollama keeps a model loaded for 5 minutes, so `local_captioner`
    unloads it (`keep_alive=0`) before Whisper starts.
34. **`gemma4:e4b` never answers `ENGLISH`.** It repeats English text instead,
    and on long English text it drops lines, such as a caption's `Image:`
    line. `translate.keep_original` keeps the source when the reply is 95%
    similar or under 60% of its length. Against Groq's 47 cached answers this
    took agreement on "English or not" from 18 to 43, with 84% word overlap on
    the real translations.
35. **A clean headless Claude needs more than `--bare`.** `--bare` reads only
    `ANTHROPIC_API_KEY`, never the subscription login. `judge.py` and
    `agent_eval.py` pass `--tools ""` (or only the MCP tools),
    `--strict-mcp-config`, `--setting-sources ""` and run in an empty temp
    folder, so no hooks, plugins, or CLAUDE.md reach the run.
36. **Claude Code shows the agent an MCP tool's `structuredContent`**, as
    compact JSON, not the indented text block the SDK also sends. Measure a
    response with `model.model_dump_json()`; whitespace costs nothing, every
    field and null does.
37. **Only `legacy.full_text` is HTML-escaped.** A scan of all 489 raw pages
    found entities in 842 `full_text` values and a bare `&` in none, while
    `note_tweet` text, article titles, cards, names, and bios carry bare `&`.
    `parse.extract_text` decodes `full_text` alone; decoding the rest would
    corrupt a long post that really says `&amp;`.
38. **`normalize` replays old pages, so it must not revive removals.** A page
    captured before an un-bookmark still lists the post. `upsert_bookmark`
    clears `removed_at` only when the page is newer than the removal; a
    rebuild on 2026-12-11 had brought 10 removed bookmarks back.
39. **Check an answer's body, not its status.** X's embed endpoint (closed
    2026-12-21) answered `{}` with HTTP 200 to a bad request, and FxTwitter
    answers a missing post with JSON `{"code": 404, "message": "NOT_FOUND"}`.
    `replies.fetch` saves only an answer that holds a post.
40. **Each agent's own `mcp add` writes its config; only Claude Code refuses
    to overwrite.** `claude mcp add` fails when the name exists, so setup
    removes it first. Codex, pi (`pi mcp add`, built in since 1.7) and
    OpenCode (`opencode mcp add --global`) replace the entry. OpenCode 2.5's
    `opencode mcp list` prints "No MCP servers configured" even for a config
    it uses; check with `opencode debug config --standalone` instead. To test
    without touching the owner's agents, point each at a temp folder:
    `CLAUDE_CONFIG_DIR`, `CODEX_HOME` (it must already exist),
    `PI_CODING_AGENT_DIR`, `XDG_CONFIG_HOME`.
41. **X's web client changed shape around 2026-12-18.** `x.com/i/bookmarks`
    now redirects (307) to `x.com/i/history`, whose HTML embeds the first page
    as a GraphQL response inside a JavaScript string (`value:"{\"data\":...}"`);
    `parse.embedded_responses` decodes it. Scrolling calls
    `api.x.com/graphql/<id>/BookmarkTimeline`, not `x.com/i/api/.../Bookmarks`.
    Entries use `entry_id`, `sort_index`, `cursor_type`; a post keeps its text
    and date in `details`, counts in `counts`, media in `media_entities2` (no
    `media_key`: it is rebuilt from type and video path, so captions still
    match), URLs in `url_entities`, the parent in `reply_to_results`, the quote
    in `quoted_tweet_results`. The parser reads both shapes, because
    `normalize` replays every page ever captured. Checked on 164 posts present
    in both: all fields matched except 7 new avatars and 1 retitled page. An X
    Article's `content_state` is also in the post page's HTML now, with no
    `TweetDetail` call. The symptom was `stopped: no_first_page` with a valid
    login.
42. **Launch every browser with `session.launch` and `session.new_context`.**
    Playwright's headless shell says `HeadlessChrome` in its user agent: X
    answers it with 403 on post pages, and Getro job boards send it a 403 with
    a binary body, which Playwright reports as `Download is starting`. Real
    Chrome with the macOS user agent loads both. Over 20 working and 20 failed
    pages it matched or beat the old extraction (levels.fyi 3 to 173 words).
43. **Capture guards against X's next change, not just this one.** Bookmark
    pages are recognised by content (`parse.is_bookmarks_page`: any
    `data.bookmark_timeline*` with instructions) in any GraphQL request on any
    host, or any GraphQL response the page's HTML embeds, never by request
    name or host. Capture reads a body only after `requestfinished`: X holds
    some requests open for good (`earlyActiveUserRequestQuery`,
    `live_pipeline/events`), and reading one hung capture on "Loading".
    `parse.unreadable_entries` flags a post entry that does not read with an
    id, sort index, date, and author; none of the 11,594 captured by
    2026-12-21 does, and a deleted post is exempt. One flagged entry stops
    capture with `FormatChanged` before anything is stored or removed. A full
    walk that would mark more than 25 bookmarks or 5% removed (weekly walks
    removed 2 to 5) stops too; `xbm capture --full --accept-removals` overrides
    it. Each guard has a test that moves a field in both shapes.

---

## 7. The CLI

- **`xbm setup` is the only install step after `uv tool install`.** It asks
  three questions (sources, agents, daily sync), saves the sources to
  config.toml with tomlkit so the `backup` key and comments survive, then
  checks before it acts at every step: Ollama, models (with a disk check),
  ffmpeg, the browser, the X login, each agent, the launchd job. So a rerun
  changes an answer without redoing the rest. With no terminal (an agent
  running it) it takes the defaults. Its first sync passes `index_early`, an
  extra index right after capture, so a new user can search posts long before
  captions and transcripts finish. Agents get the absolute path of `xbm-mcp`,
  because an agent started from a GUI may not have `~/.local/bin` on PATH.
- `xbm sync` runs capture, replies, extract, caption, transcribe, translate, index. A
  failed stage does not stop the rest; the run exits non-zero at the end.
  Each stage is a `_stage()` function in `cli.py` that its own command and
  `sync` both call.
- **One sync at a time.** `sync` holds an `flock` on `data/sync.lock` for the
  whole run, so launchd, the CLI, and the MCP server never overlap. The OS
  drops the lock when the process dies, so it never goes stale. Each run
  records its stage and outcome in `sync_state`, which `xbm status` and the
  MCP `sync_status` tool read.
- **A sync walks every bookmark once a week** (`sync.FULL_EVERY`), because only
  a full walk notices un-bookmarked posts. No second launchd job.
- **Exclusions persist** in `~/.config/x-bookmarks/config.toml`
  (`exclude = [...]`, `translate = true`), read by `config.settings()`.
  `--no-*` flags add to it for one run. An excluded source is skipped at its
  stage and dropped from the index (vectors too), but stays in the database.
- **A weekly full walk that reaches the end retries every failed item** in
  replies, extract, caption, and transcribe, and `--retry` forces it. One cut
  short retries nothing: it stays due, so an expired login would otherwise
  retry everything daily. Other syncs give a failed reply or page one more
  try. Many failures are ours and later fixed in the code (a blocked browser,
  a closed endpoint), so a fix reaches old failures within a week without
  anyone running a command. On 2026-12-21 that was 106 pages and 1 photo, a
  few minutes.
- **A page has failed when `extract.FAILED_SQL` says so, not when `error` is
  set.** An article rescued from a short render keeps a note in `error`, and
  refetching it could overwrite its full text with a login wall.
- **Every sync runs the user's backup command, if one is set,** even when a
  stage failed: the other stages' work is worth keeping, and restic keeps the
  earlier snapshots.
  `backup = [...]` in `config.toml` names any tool (restic in the README).
  `backup.run()` copies the live database with SQLite's backup API to
  `~/.cache/x-bookmarks/bookmarks.db` (a plain copy of a WAL file can be torn),
  then runs the command with that copy, `data/raw` and the eval files
  (`backup.EVALS`) added to the end; the graded judgments cost model calls to redo. Any non-zero exit is a failure: it is logged without failing the
  sync, stored as `backup_error` in `sync_state`, and shown by `xbm status`
  and `sync_status`. `xbm backup` runs it on demand. The owner's command is
  `~/.local/bin/backup backup --tag x-bookmarks`, a restic wrapper for an
  encrypted repo in R2; keep anything personal like that out of the repo.
- **`xbm restore <folder>` puts a backup back.** The user restores with their
  tool first; restic keeps absolute paths, so the files are found inside it:
  `bookmarks.db` by name, and the data folder as the `raw/` that holds
  captured pages, whatever its parent is called (the folder moved from
  `data/` to `~/.local/share/x-bookmarks` on 2026-12-11), with each of
  `backup.EVALS` beside it. It never deletes:
  `--replace` moves today's files to `data/replaced-<time>/`. The database
  holds the embeddings, so no reindex follows. Tested on 2026-12-11 against
  the real R2 snapshot: every count matched and search returned the same hits.
  Several machines share one copy by reaching one host's `xbm-mcp` (an MCP
  gateway, or `ssh <host> xbm-mcp`), not by syncing backups between them.
- **Progress is timestamped lines from `console.log`, not spinners.** A spinner
  shows only the latest item and leaves no record of what failed.

---

## 8. MCP server

`mcp_server.py` uses MCP 2.0 and stdio transport. The `xbm-mcp` entry point
starts it.

### Why more than one tool

Search returns **one passage per bookmark**, so a long thread cannot crowd out
a sharp short post. That hides scale. Measured when the tools were designed:

| Chunks per bookmark | Bookmarks |
| --- | --: |
| 1 | 536 |
| 2–3 | 434 |
| 4–10 | 210 |
| 11+ | 31 |

The worst case is one bookmark whose linked Claude Code CHANGELOG is **78,729
words in 155 chunks**. A caller sees 1 of 155. It needs a way to go deeper, and
a way to know that deeper exists.

### The tools

1. **`search_bookmarks(query, limit=10, author=None, source=None, after=None, before=None, saved_after=None)`**
   Wraps `search.search()`. Returns per hit: `tweet_id`, `url`, `author`,
   `created_at`, `text` (the post, trimmed to 280 characters), `title` (of the
   page, X Article, or video the snippet came from; null for a post, quote, or
   photo), `matched` (keyword, meaning, or both), `best_source`, `snippet`
   (about 500 characters of the best passage), `best_ref` (the page URL it came
   from), `best_position`, `chunk_count`, `word_count`, `media`.
   `text` and `title` say what a bookmark is, which a snippet from deep inside
   a linked page cannot; agents used to call `get_bookmark` per hit to learn
   it. They are paid for by the snippet, cut from 800 to 500 characters, and
   by dropping `lang`, which X gets wrong on most short posts. Over 10 real
   queries at limit 10 a response went from 11,495 to 10,795 characters.
   `chunk_count` and `word_count` are what make tool 3 discoverable. Also
   `best_source_text` (the original of a translated passage) and, on the
   response, `last_sync`. `after` is inclusive, `before` exclusive, on the post
   date.

   **Filters apply before ranking** (`search.allowed_chunks`). They used to
   apply to the top 80 candidates, so `--source video -n 3` returned 2 hits.
   sqlite-vec's `chunk_id IN (...)` is a true pre-filter, except with one id:
   SQLite rewrites a one-item `IN` to `=`, and vec0 returns no rows for that
   inside a KNN query. `_vector_ranks` short-circuits the single-candidate
   case.

2. **`get_bookmark(tweet_ids)`**
   Takes up to 50 IDs in one call and returns them in order, with the unknown
   ones under `missing`. Per bookmark: full post text, quoted post, `reply_to` (the post it answers), `author`
   and `author_name`, date, links (url, title, description), media (kind, url,
   alt text, duration, `caption`), and `documents`: what `read_document` can
   read, with title and word count. Avatars, thumbnails, sizes, bitrates and
   media keys are gone: no agent used them. For the 10 hits of one real query,
   10 calls and 19,031 characters became 1 call and 16,305. Cheap and bounded,
   because document bodies stay out of it.

3. **`list_bookmarks(limit=20, offset=0, author, source, after, before, saved_after)`**
   Browsing without a query, newest saved first (`sort_index`). `saved_by` and
   `saved_after` use `captured_at`, the sync that first saw a bookmark, so they
   are only as exact as the sync schedule. All 1,211 bookmarks from the first
   sync share its date. `normalize` takes it from the raw run directory, so a
   rebuild keeps it.

4. **`read_document(tweet_id_or_url, query=None, offset=0, position=None)`**
   The extracted page text. It never returns a long document whole: the
   CHANGELOG is roughly 100,000 tokens and would destroy the caller's context.
   - With `query`, it runs the same hybrid search **restricted to that
     document** and returns the best passages.
   - With `position` and one URL, it returns that passage and its neighbours.
   - Otherwise, it pages through with `offset` and returns `has_more`.

5. **`sync_bookmarks()`** starts `xbm sync` detached and returns at once: a
   sync takes minutes, longer than a tool call should block. It finds `xbm`
   next to the server's own Python, so the global tool runs its own copy. If
   a sync is running, it says so and starts nothing.

6. **`sync_status()`** returns `state` (running, ok, failed, interrupted,
   never), the current stage, `failed_stages`, `last_sync`, coverage `counts`,
   and `services` ("ready" or the fix, such as `xbm login`). After a failed or
   interrupted run it adds the last 40 lines of `data/sync.log`.

---

## 9. Backlog

`IMPROVEMENTS.md` lists open ideas. Thread capture is built but parked on the
`threads-experimental` branch (owner, 2026-12-11: "we are not gonna merge this
just yet"): it opens a post page per bookmark, which risks the X account. Do
not merge it or open post pages with the session without the owner's say.

---

## 10. How to verify your work

- `uv run pytest -q` — 352 tests, all offline, about two seconds. Keep it that way.
  Tests use synthetic GraphQL fixtures in `tests/fixtures.py` and stub
  `embed.embed_documents` / `embed.embed_query` with a deterministic vector.
- Run a real query and read the passages:
  `uv run xbm search "what was the article about kv caching"`.
  A good result shows the matching passage and a `from <url>` line, not the
  post text.
- Never report a step as done without running it. The owner checks.
