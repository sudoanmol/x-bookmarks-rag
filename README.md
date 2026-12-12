# x-bookmarks-rag

Search your X (Twitter) bookmarks in natural language, from the terminal or
from any coding agent over MCP.

A bookmark is rarely just its post. It is the article it links to, the
screenshot of a config, the hour-long podcast clip, the thread in Japanese.
This tool captures all of it and makes it searchable:

- **Posts and quoted posts**, captured from your own logged-in browser.
- **The post a saved reply answers**, so "this is the right call" is found
  by what it was about. It comes from X's public embed endpoint, and a long
  one's full text from [FxTwitter](https://github.com/FxEmbed/FxEmbed), both
  without your login. The thread below a post is not captured.
- **Linked pages and X Articles**, rendered in a real browser and reduced to
  readable text.
- **Photos**, captioned and OCR'd by a vision model, so text inside a
  screenshot is searchable.
- **Videos**, transcribed with timestamps, so a passage at 1:58:09 of a
  podcast is one query away.
- **Foreign text**, translated into English and indexed with its original.

Search is hybrid: dense vectors and BM25, fused with reciprocal rank fusion.
Each result is the passage that matched, not just the post.

No X API. Embedding and search run on your machine.

### What is left out

These gaps are on purpose. Daily use does not need them.

- **Video visuals.** Frames are never looked at, so a clip is searchable only
  through its speech and the post text.
- **GIFs.** They are not captioned.
- **Visual similarity.** A photo is found only through its caption and OCR text,
  not by how it looks.

## Pipeline

```mermaid
flowchart TD
    X["x.com/i/bookmarks<br/>(your browser session)"] -->|"capture: GraphQL responses"| RAW[("data/raw/<br/>raw JSON pages")]
    RAW -->|normalize| DB[("SQLite<br/>bookmarks · authors · media · links")]
    DB -->|"replies<br/>public embed endpoint, no login"| REP[("replies<br/>the post each reply answers")]
    REP --> CHUNK

    DB -->|"extract<br/>Playwright + Defuddle"| DOCS[("documents<br/>pages · X Articles")]
    DB -->|"caption<br/>gemma4 via Ollama"| CAP[("captions<br/>photo text + description")]
    DB -->|"transcribe<br/>Whisper via MLX"| VID[("documents<br/>timestamped transcripts")]

    DOCS --> CHUNK["chunk"]
    CAP --> CHUNK
    VID --> CHUNK
    DB --> CHUNK
    CHUNK -->|"translate<br/>gemma4 via Ollama"| TR[("translations")]
    TR --> CHUNK
    CHUNK -->|"embed<br/>embeddinggemma via Ollama"| IDX[("chunks · chunk_vec · chunk_fts")]

    IDX --> SEARCH["hybrid search<br/>vectors + BM25, RRF"]
    SEARCH --> CLI["xbm search"]
    SEARCH --> MCP["xbm-mcp<br/>Claude Code · Codex"]
```

Data flows one way. Each stage reads only what the stage before it wrote, and
handles only what is new. Raw pages stay on disk, so the database can always
be rebuilt with `xbm normalize` without touching X again.

Every stage runs on your machine, and none needs an API key.

| Stage | Runs on |
| --- | --- |
| capture, normalize, extract | Playwright |
| replies | X's public embed endpoint (`cdn.syndication.twimg.com`), and FxTwitter for long posts; no login |
| caption, translate | `gemma4:e4b` in Ollama |
| transcribe | Whisper `large-v3-turbo` through MLX |
| embed, index, search | `embeddinggemma` in Ollama |

For a big backfill, `xbm caption --modal` and `xbm transcribe --modal` run on
[Modal](https://modal.com) GPUs instead: about $1 for 600 photos on one H100,
and under $1 for 51 hours of video on up to 8 L4s.

## Requirements

- An Apple Silicon Mac
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com)
- `ffmpeg` (`brew install ffmpeg`), for transcripts
- Optional: a [Modal](https://modal.com) account, for `--modal` backfills

## Install

```sh
git clone https://github.com/sudoanmol/x-bookmarks-rag
cd x-bookmarks-rag
uv tool install --editable .
"$(uv tool dir)/x-bookmarks-rag/bin/playwright" install chromium
ollama pull embeddinggemma gemma4:e4b
```

Whisper downloads itself the first time it runs.

This puts `xbm` and `xbm-mcp` on your `PATH`, so they work from any directory.
If your shell cannot find them, run `uv tool update-shell` and open a new
terminal.

Keep the clone where it is: the install is editable, and `data/` lives in the
repository. Code changes apply at once. After a dependency changes,
run `uv tool install --editable --force .` from the clone.

## Use

```sh
xbm login          # opens a browser; sign in to X once
xbm sync           # capture, enrich, and index what is new
xbm search "the article about kv caching"
xbm status         # the last sync, coverage per stage, what each stage needs
```

`xbm sync` runs every stage in order: capture, extract, caption, transcribe,
translate, index. If one stage fails, the others still run, so new posts
still reach the index, and the command exits non-zero. Only one sync runs at
a time. Once a week a sync walks every bookmark, to notice the ones you
un-bookmarked.

Search options:

```sh
xbm search "postgres connection pooling" -n 5
xbm search "design systems" --author shadcn
xbm search "the slide with the pricing table" --source image
xbm search "what did he say about HBM" --source video
xbm search "agent harnesses" --after 2026-09-01 --before 2026-10-01
```

Filters apply before ranking, so a filtered search draws on every match, not
just the ones that ranked high overall. Dates are post dates.

Each result says how it matched: `keyword`, `meaning`, or `both`.

Each stage is also its own command, for reruns and repairs:

```sh
xbm capture        # capture only
xbm extract        # pages and X Articles   (--limit, --retry)
xbm caption        # photos                 (--limit, --retry, --modal)
xbm transcribe     # videos                 (--limit, --retry, --modal)
xbm translate      # foreign chunks
xbm index          # chunk and embed        (--rebuild)
xbm normalize      # rebuild the database from raw pages
```

A failed photo or video is not retried on its own, because the usual failure
is media deleted at X. Pass `--retry`.

## Sync every day

`xbm schedule` prints a launchd job that runs `xbm sync` once a day and logs to
`data/sync.log`. If the sync fails, including when your X session has expired,
macOS shows a notification.

```sh
xbm schedule --hour 3 > ~/Library/LaunchAgents/com.x-bookmarks.sync.plist
launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/com.x-bookmarks.sync.plist
```

## Choosing what to index

Posts are always indexed. Everything else can be left out, which also skips
the stage that produces it. Save your choice in
`~/.config/x-bookmarks/config.toml`:

```toml
exclude = ["video", "quote"]   # any of: article, link, image, video, quote, reply_to
translate = true               # false indexes foreign text as written
```

`xbm sync` and `xbm index` both read it. Flags add to it for one run:

```sh
xbm sync --no-images          # config, plus no photos this run
xbm sync --no-videos --no-translate
xbm index --no-links
```

| Flag | Leaves out |
| --- | --- |
| `--no-articles` | X Articles |
| `--no-links` | linked pages and link cards |
| `--no-images` | photo captions and OCR |
| `--no-videos` | video transcripts |
| `--no-quotes` | quoted posts |
| `--no-replies` | the post each saved reply answers |
| `--no-translate` | translation; foreign text is indexed as written |

Leaving something out removes it from the index but keeps it in the database.
Include it again and the next `xbm index` brings it back.

## Back up your data

Most of `data/` can be rebuilt, but not all of it. X stops returning a bookmark
once you remove it, so `data/raw` holds the only copy of what you un-bookmarked.
The database holds captions, transcripts, and translations that took compute
to make.

Name any backup command in `~/.config/x-bookmarks/config.toml`. After every
successful sync, `xbm sync` makes a consistent copy of the database and runs
the command with the paths to save added to the end. With no command set,
nothing is backed up.

With [restic](https://restic.net) to an external disk:

```toml
backup = ["restic", "-r", "/Volumes/Backup/x-bookmarks", "backup"]
```

Or to S3, R2, or any S3-compatible bucket. Put `RESTIC_PASSWORD` and the
bucket's keys in the environment, or in a small wrapper script you name here
instead:

```toml
backup = ["restic", "-r", "s3:https://<endpoint>/<bucket>", "backup"]
```

Run `restic init` once with the same `-r` first. `xbm backup` runs a backup
now, and `xbm status` shows whether the last one failed.

To get your data back, on this Mac or a new one, restore the backup into any
folder with your tool, then install it:

```sh
restic -r /Volumes/Backup/x-bookmarks restore latest --target ~/restore
xbm restore ~/restore             # finds the database, raw pages, and eval sets inside
```

Search works at once: the database holds the embeddings. If `data/` already
has a database, `xbm restore` stops; `--replace` moves it to
`data/replaced-<time>/` first, so nothing is deleted.

## Use it from a coding agent (MCP)

`xbm-mcp` is a stdio MCP server with six tools:

| Tool | Returns |
| --- | --- |
| `search_bookmarks(query, limit, author, source, after, before, saved_after)` | One hit per bookmark: the post text, the title of the page it matched, and a snippet of its best passage, with how it matched, `chunk_count` and `word_count` so the caller knows when there is more to read, the original of a translated passage, and `last_sync` so the caller knows how fresh the index is. |
| `list_bookmarks(limit, offset, author, source, after, before, saved_after)` | Bookmarks without a query, newest saved first. |
| `get_bookmark(tweet_ids)` | For up to 50 bookmarks in one call: full post, quoted post, the post it replies to, author, links, media with captions, and the documents `read_document` can read. Never document bodies. |
| `read_document(tweet_id_or_url, query, offset, position)` | The page or transcript behind a bookmark. With `query`, the best passages inside it. With `position`, that passage and its neighbours. Otherwise, bounded pages with `has_more`. |
| `sync_bookmarks()` | Starts `xbm sync` in the background and returns at once. |
| `sync_status()` | Whether a sync is running, how the last one ended and why, coverage counts, and which services are ready. |

### Claude Code

```sh
claude mcp add --scope user x-bookmarks -- xbm-mcp
```

Check it with `claude mcp list`, or `/mcp` inside a session.

### Codex

```sh
codex mcp add x-bookmarks -- xbm-mcp
```

Check it with `codex mcp list`.

## How capture works

The X web app loads your bookmarks from an internal GraphQL endpoint. A real
browser runs your session, and this tool reads the network responses. That
gives full post text, media URLs, video variants, link cards, quoted posts,
and language codes as clean JSON.

- **Nothing is missed.** The timeline is virtualized, so a DOM scraper loses
  rows that scroll past. Cursor paging cannot skip a page.
- **Nothing is forged.** X signs each API call with a header built by
  obfuscated page JavaScript. The browser makes its own requests.

**Incremental sync.** X orders bookmarks by when you bookmarked them. After a
clean run the highest position is saved as a watermark, and the next run stops
one page past it. A crash leaves the watermark alone, and raw pages are
already on disk, so nothing is lost. `xbm sync --full` walks everything and
marks posts you un-bookmarked as removed. That is a soft delete: their
captions and transcripts stay.

**Session.** `xbm login` saves a Playwright storage state to
`~/.config/x-bookmarks/state.json` with mode `0600`, outside the repository.
Only X pages use it. Every external page opens in a browser context with no
storage state, so a third-party site never sees your login. When the session
expires, capture stops with an error instead of reporting zero bookmarks.

## Development

```sh
uv sync
uv run pytest -q          # offline, about two seconds
xbm eval                  # known-item and graded search scores
xbm eval --grade          # also grade top-10 results no one has judged yet
```

`xbm eval` reads two test sets from `data/`, both gitignored because they name
real bookmarks:

- `eval.tsv`, known-item queries: each line is `query<TAB>tweet_id<TAB>label`.
- `eval_queries.jsonl`, real queries agents sent to `search_bookmarks`, with
  their filters, scored by nDCG@10 and Recall@25 against the 0/1/2 relevance
  grades in `judgments.jsonl`. Grades come from headless `claude -p` on the
  owner's Claude subscription and are cached, so a rerun grades only what is
  new. `xbm eval --pool` grades each query's whole pool.

`xbm agent-eval` runs the tasks in `data/agent_tasks.jsonl` (`{"id", "prompt",
"query"}`, where `query` names a graded query) through headless Claude Code
with only the read-only bookmark tools, and records tool calls, tokens, and
whether the bookmarks each answer cites are relevant. Results go to
`data/agent_eval/`; `--history` prints every saved run. To compare against an
older version on the same data, check it out somewhere and pass
`--server-src <that checkout>`. It takes a few minutes on the Claude
subscription.

Tests use synthetic GraphQL fixtures and stub every model and network call:
Ollama, MLX, and Modal. `AGENTS.md` holds the design decisions, the measurements behind
them, and the lessons that cost real time.

## Terms of service

X forbids automated collection. This reads your own bookmarks, from your own
session, on your own machine, and paces itself between scrolls. The account
risk is real and yours to weigh.
