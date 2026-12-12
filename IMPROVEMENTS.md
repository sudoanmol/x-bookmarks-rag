# Improvements: agent UX and hit quality

Built on 2026-11-01. `xbm eval` scores 56 queries in `data/eval.tsv`, which were
written from a seeded sample of real passages. At that size the 95% band is
about ±0.1, so small differences are not proof. Since 2026-12-11 it also
scores 50 graded real agent queries (nDCG@10, Recall@25), and `xbm agent-eval`
runs real tasks end to end. `AGENTS.md` §5 has the scores.

## Agent UX

| # | Change | Status |
| --- | --- | --- |
| 1 | Short snippets instead of whole chunks | Done. A default search fell from about 9,600 tokens to about 2,700, averaged over 10 queries. |
| 2 | Read a passage's neighbours | Done: `read_document(url, position=N)`. |
| 3 | Browse without a query | Done: `list_bookmarks`. |
| 4 | When each bookmark was saved | Done, approximately: `saved_by` and `saved_after` use the sync that first saw it. X exposes no save date, and the 1,211 bookmarks from the first sync share one date. |
| 5 | Say how each hit matched | Done: `matched` replaces `score`. A keyword match can come from one common word. |
| 6 | Fix the stale error text | Done. |
| 13 | Say what each hit is | Done 2026-12-11: hits carry the post text and the page title; snippets shrank to 500 characters. A 10-hit response fell from 11,495 to 10,795 characters. |
| 14 | Batched, lean `get_bookmark` | Done 2026-12-11: up to 50 IDs per call, unused fields gone. In the agent eval, `get_bookmark` calls per task fell from 0.55 to 0.20 and tool output by a fifth. |

## Hit quality

| # | Change | Status |
| --- | --- | --- |
| 7 | Stemming in keyword search | Done. R@5 0.857 to 0.911. |
| 8 | Title on every chunk | Done, through the embedding title slot only. MRR 0.798 to 0.820, within noise: linked pages improved and X Articles got worse. |
| 9 | Post text on linked-page chunks | Rejected. Linked-page MRR fell from 0.872 to 0.786. The queries describe pages, not why a page was saved, so this test favours rejection. |
| 10 | 2,000-character chunks | Rejected. 74% more chunks and no gain. |
| 11 | Failing sources | Google Sheets done: 9 of 12 now export as CSV, and the other 3 are private. YouTube open: yt-dlp got HTTP 429 on captions. |
| 12 | Local reranker | Rejected 2026-12-11. Three cross-encoders over the hybrid top 30: none beat the noise band on the graded queries, all lowered known-item R@1, and the better ones took 3 to 6.5 s a query. Numbers in `AGENTS.md` §5. |

## New features

### Scheduled sync

`xbm schedule` prints the launchd job, and the README shows how to enable it.
Every stage now runs locally, so it no longer spends Modal credits. It waits on
a real local sync passing first. A weekly full walk needs no second job:
`xbm sync` does one when the last is a week old.

### Thread capture

**Built, then parked on the `threads-experimental` branch. Do not merge it.**
Owner, 2026-12-11: "park this in another branch ... we are not gonna merge this
just yet", until there is a safer way to capture threads. That branch opens
each candidate post's page with the X session. In a backfill X stopped
answering after 43 pages in 6 minutes, with no 429. Of those 43, 37 had more
to the thread. The owner's worry is the account: opening one post after
another looks like a bot, where walking the bookmarks list does not.

- **The gap is small but real.** 61 of 1,483 bookmarks are the first post of a
  conversation and carry a thread marker (🧵, 👇, "a thread", "1/"). Of 8
  sampled, several were demos rather than threads. Another 121 are replies, and
  their parent posts are not captured.
- **Capture data cannot fill it.** The raw `Bookmarks` pages hold no thread
  fields, so each post needs its own page visit.
- **The cost is account risk.** Those are logged-in visits to X, and `AGENTS.md`
  limits the session to X Article pages.

## What to skip

- **Video visuals, GIF captions, and visual similarity.** Frames from 15 clips
  with no speech held one real piece of information not in the post, two minor
  ones, and one clip that frames would help find. The other 11 added nothing.
- **Larger candidate pool.** The 80 + 80 candidates already give 58 to 98
  distinct bookmarks, and the default limit is 10.
- **Stopword removal.** On the one query tested, all 10 top keyword hits still
  contained a real search term.
- **Boilerplate cleanup.** A rough pattern search flagged 70 chunks, but both
  samples read were real content.
- **Duplicate shared pages.** Only 25 pages are shared across bookmarks.
- **Query rewriting or a built-in answer layer.** The calling agent already does
  this job.
