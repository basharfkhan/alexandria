# Architecture & model card

## System overview

```mermaid
sequenceDiagram
    participant U as Reader (Next.js)
    participant A as FastAPI
    participant R as HybridRecommender (in-memory)
    participant DB as Postgres + pgvector
    participant C as Claude API

    U->>A: POST /chat/onboarding (transcript)
    A->>C: messages.create (structured output schema)
    C-->>A: reply + {genres, loved_books, disliked_books}
    A->>DB: resolve titles → book ids
    A-->>U: reply + matched books
    U->>A: POST /me/onboarding (confirmed ids)
    A->>DB: upsert interactions, log events
    U->>A: GET /me/recommendations
    A->>DB: load user interactions
    A->>R: recommend(feedback, genres)
    R-->>A: ranked items + reasons
    A->>DB: log impressions
    A-->>U: books + explanations
    U->>A: PUT /me/books/{id} {signal: "loved"}
    Note over U,A: next GET /me/recommendations already reflects it
```

### Offline → online hand-off

`python -m alexandria_ml.pipeline` writes `ml/artifacts/`:

| File | Contents |
|---|---|
| `books.json` | catalog metadata (title, authors, genres, tags, covers) |
| `content_embeddings.npy` | `(n_books, 384)` L2-normalised MiniLM embeddings |
| `cf_factors.npy`, `cf_bias.npy` | `(n_books, 64)` BPR item factors + item bias |
| `manifest.json` | model version, hyper-parameters, evaluation metrics |

`python -m app.seed` loads these into Postgres (`vector(384)` / `vector(64)` columns + HNSW index).
On startup the API reads the vectors into an in-memory `HybridRecommender`.

**Why in-memory scoring *and* pgvector?** At 12k books, brute-force numpy over the whole
catalog takes a few ms and makes blending many signals trivial. pgvector remains the source
of truth and serves nearest-neighbour queries (`/books/{id}/similar`). At millions of items
the candidate-generation step would move to the ANN index (retrieve ~500 by content and CF
vectors), with the same blending applied to candidates only.

## Recommendation algorithm

For a user with feedback `F = {book: weight}` (loved +2, liked +1, want-to-read +0.5,
disliked −1, not-interested −0.5) and chosen genres `G`:

1. **Content profile** - weighted mean of liked-book embeddings, minus ½ × weighted mean of
   disliked ones, plus genre anchors (mean embedding of each genre's 50 most popular books).
   `content_i = cos(profile, e_i)`.
2. **Collaborative signal** - fold in a user vector `u` against fixed item factors `Y`:

   `u = (YᵀY + Yᵢᵀ(Cᵢ − I)Yᵢ + λI)⁻¹ Yᵢᵀ Cᵢ pᵢ`,  with confidence `c = 1 + α|w|` (α = 5, λ = 1),
   target `p = +1` for positive feedback and `p = −1` for dislikes.
   `cf_i = u·y_i`. `YᵀY` is precomputed, so each solve is `O(f³)` with `f = 64`.
3. **Blend** z-scored signals:

   `score = (1 − w_cf)·z(content) + w_cf·z(cf) + 0.6·genre_match + 0.3·z(log popularity) + 0.1·z(avg rating)`

   with `w_cf = 0.8 · n / (n + 2)` where `n` = number of explicit ratings.
4. **Filter** books already on the user's shelf.
5. **Re-rank** the 200 candidates with the learned second-stage model (see below), then apply
   MMR (λ = 0.75) for diversity and insert ~1 exploration pick per 8 slots.
6. **Explain** - the reason is the dominant signal; the "because of" book is the liked book
   whose embedding is closest to the recommendation.

## Evaluation protocol

- Positive = rating ≥ 4. For users with ≥ 5 positives, 20% are held out (random, seeded -
  Goodbooks has no timestamps, so a temporal split isn't possible).
- Each model ranks all books except the user's training items; metrics over 2,000 sampled users.
- `hybrid_foldin` evaluates the *serving* path: no learned user embedding, only fold-in from
  the user's training ratings. `hybrid_cold5` repeats this with just 5 random ratings to
  simulate a newly onboarded reader.
- Coverage@K is reported alongside accuracy so a model can't win by recommending the same
  bestsellers to everyone. It is measured against the catalog a row can actually rank, so rows
  restricted to the rated books use 10,000 rather than 12,220 as the denominator.
- `rerank_rated_only` is the like-for-like row: the served configuration minus the reserved
  new-release slots. The promotion gate reads it, so adding unrated books to the catalog cannot
  look like a model regression.

## Data model

| Table | Purpose |
|---|---|
| `users` | credentials (bcrypt), favorite genres, onboarding flag |
| `books` | catalog + Open Library `description`, `content_embedding vector(384)`, `cf_factors vector(64)`, `cf_bias`, `popularity` (ranking prior), `has_ratings` |
| `interactions` | current signal per (user, book) - what the recommender reads |
| `events` | append-only impressions (position, reason, model version) and feedback - for analytics & retraining |
| `chat_usage` | one row per LLM chat turn - backs the spend limits |
| `model_blobs` | binary model artifacts served with the catalog (the LightGBM ranker) |
| `model_meta` | manifest of the currently seeded model |

## LLM onboarding design

- One stateless Messages API call per turn; the client holds the transcript.
- Structured outputs (`output_config.format` JSON schema, genre slugs as an `enum`) guarantee
  parseable, catalog-valid preferences - no regex over free text.
- `effort: "low"` keeps latency conversational; server-side refusal fallback is enabled.
- The LLM never recommends books itself - it only extracts preferences. Recommendations
  always come from the evaluated model, and extracted books are confirmed by the user.
- Errors map to HTTP 503 with a friendly message; the quiz path doesn't depend on the LLM.
- Spend guards: each turn is recorded in `chat_usage` *before* the LLM call; per-user (hour/day)
  and global daily caps are counted in Postgres so they survive the free instance sleeping, and a
  per-IP in-memory window blunts one client creating many accounts. Over-limit requests get HTTP 429.

## Hyper-parameter tuning

`python -m alexandria_ml.tune` searches the serving-path settings on a **validation** split carved
out of the training data (the test split is never used for tuning). The objective is the mean of
NDCG@20 with full history and NDCG@20 with only 5 ratings, so cold-start quality counts as much as
heavy-user quality. Results are saved to `ml/tuning/` and logged to MLflow.

What the first real-data run found:

- **BPR's item bias must be excluded from the fold-in score.** The learned bias is essentially a
  popularity score; with it, every user got nearly the same list (coverage@20 ≈ 2%) and NDCG@20 on
  the validation split was 0.110. Without it: 0.174 and 42% coverage.
- **The global Gram term (`YᵀY`) matters.** Solving only over rated items overfits heavy users
  (full-history NDCG@20 as low as 0.034).
- A 3-books-per-author cap plus MMR diversity cost almost nothing (NDCG@20 0.243 → 0.242) and
  fixed lists like "8 Brandon Sanderson books" that the metrics alone didn't flag.
- λ barely matters; α = 5 beat α = 20; letting CF take over faster (`0.8·n/(n+2)`) helped cold start.
- **Popularity weight is a product decision, not just a metric.** 0.5 scored highest (objective
  0.155) but covered 27% of the catalog; 0.3 kept most of the gain (0.150) at 39% coverage.

These results came from a bug that synthetic tests could not catch: the old defaults matched BPR on
toy data but lost ~40% of its accuracy at real scale.

## Second-stage ranker (learning to rank)

Stage 1 is good at *retrieval*, weaker at *ordering*: on validation users 54% of held-out
favourites land in its top 200, but only 19% reach the top 20. Stage 2 (`ml/alexandria_ml/ranker.py`)
trains a LightGBM **LambdaMART** model to reorder those 200 candidates.

**Features** (29, built in `alexandria_core/rerank.py` so training and serving share one code path):
first-stage score and rank, each signal's contribution, similarity to *individual* liked books
(content and latent), author continuity, series continuity (`next_in_series`, "is this book #3 of a
series whose #2 you loved?"), item popularity/quality, and how much the reader has rated.

**Protocol.** Histories from `fit`, labels from `validation` (rating 5 → 2, rating 4 → 1); 35% of
users are truncated to 1-10 ratings so the model also learns the cold-start regime; users are split
into training and early-stopping groups. The test split is never used for training or tuning.

**The failure this exposed.** The pure ranker scored best offline (NDCG@20 0.254 vs 0.180 on
held-out validation users) but recommended *bestsellers to everyone*: a Gone Girl fan got
*The Fault in Our Stars* and *Divergent*, coverage@20 fell to 28%, and `cf_item_bias` - the
popularity-like term deliberately removed from stage 1 - was its second most important feature.
Offline relevance ("what will this reader rate next") rewards popularity; readers don't.
Dropping the popularity-style features barely helped (coverage 28.5% → 29.5%), because popularity
leaks in through the other signals.

**What shipped.** The final score anchors the model to stage 1, both standardised over the pool:

    score = z(ranker score) + 0.5 · z(stage-1 score)

Chosen on held-out validation users (the test split untouched):

| Stage-1 weight | NDCG@20 | Coverage@20 | A *Gone Girl* fan gets |
|---|---|---|---|
| stage 1 only | 0.180 | 35.0% | Girl on the Train, Sharp Objects, Dark Places |
| 0 (pure ranker) | 0.254 | 28.5% | Divergent, To Kill a Mockingbird, Fault in Our Stars |
| **0.5 (shipped)** | **0.236** | **30.3%** | Girl on the Train, Sharp Objects, Dark Places, Dragon Tattoo |
| 2.0 | 0.205 | 32.6% | ≈ stage 1 |

Test set, served path: NDCG@20 0.225 → **0.290** (+29%), Recall@20 0.203 → 0.265, hit-rate
89.7% → 93.9%, cold start 0.139 → 0.160; coverage@20 42.1% → 37.8%. Measured on the full 12,220-book
catalog, so two of every twenty slots go to books the test set cannot reward; on the rated catalog
alone the same model scores NDCG@20 **0.309** and coverage@20 44.3% (see
[Books published after the ratings data](#books-published-after-the-ratings-data)).

**Serving.** The ranker is stored in the `model_blobs` table, loaded with the catalog, and applied
only to readers with at least one liked book (a genre-only cold start keeps stage 1's order). It can
be switched off with `RECOMMENDATION_USE_RANKER=false`, and a model that fails to load is skipped
rather than failing the request. Scoring 200 candidates costs ~2 ms.

> Operational gotcha: LightGBM cannot parse a model file saved with Windows CRLF line endings, and
> *aborts the process* rather than raising - artifacts are written with `newline="\n"` and
> normalised on load.

## Book descriptions (Open Library)

Goodbooks-10k ships no descriptions, so the first content model only saw titles, authors, genres
and shelf tags - and "similar books" mostly matched *words in titles* (*The Martian* →
*The Martian Chronicles*, *The Humans*; *Gone Girl* → *The Girl You Lost*).

`python -m alexandria_ml.data.openlibrary` resolves each book to an Open Library work (batched ISBN
search, then title search that must match the author's surname) and caches its description,
subjects and cover: **9,838 matched, 8,157 with descriptions, 3,231 placeholder covers replaced**.
With the post-2017 titles the catalog now has 9,539 descriptions out of 12,220 books.

What the experiment showed (validation split, current serving weights):

| Content embedding | Objective | Full-history NDCG@20 | 5-rating NDCG@20 |
|---|---|---|---|
| Metadata only (title, author, genres, tags) | 0.1498 | 0.1899 | 0.1096 |
| Description + subjects | 0.1481 | 0.1887 | 0.1075 |
| **Mean of both (shipped)** | **0.1499** | **0.1910** | **0.1088** |
| 70% metadata / 30% description | 0.1508 | 0.1915 | 0.1101 |

- All variants are within noise on ranking accuracy: "which book will this reader rate next" is
  dominated by collaborative patterns (series, authors, popularity), not topical similarity.
- Qualitatively the difference is large. Descriptions turn *The Martian* → *Red Mars*, *Packing for
  Mars*, *Leviathan Wakes*, and *The Name of the Wind* → *The Slow Regard of Silent Things*,
  *The Way of Kings*. The 70/30 blend brought title-word matches back, so the 50/50 mean was
  shipped: no loss in accuracy, most of the semantic gain.
- Re-tuning the blend on description embeddings preferred a popularity weight of 0.5, which trades
  away catalog coverage (~32%) - the same trade-off rejected before.

Test set with the shipped embeddings: served NDCG@20 0.241 (0.242 before), coverage@20 54.3% (53.3%).
These figures, and the tuning tables above, were measured on the 10,000-book catalog before
post-2017 titles were added; they are comparable within each experiment but not to the current
headline numbers.

Re-tuning on the shipped embeddings (`ml/tuning/results_goodbooks.csv`): the unconstrained best again
uses popularity 0.5 (objective 0.157, but full-history coverage@20 falls to 28%). Restricted to
configurations keeping coverage@20 ≥ 38%, the production settings remain the best (objective 0.150),
so the serving weights were left unchanged.

## Books published after the ratings data

Goodbooks-10k stops in 2017, so the catalog could not recommend anything newer: a reader who loved
*The Martian* would never be shown *Project Hail Mary*. `python -m alexandria_ml.data.recent_books`
pulls the most-shelved works published 2018-2026 from Open Library (per-year search sorted by
reading-log count, at least 30 shelvings, summaries and study guides filtered out) and packages them
as `ml/enrichment/recent_books.jsonl.gz`: **2,226 fetched, 2,220 kept** after de-duplicating against
Goodbooks by title + first author, **1,382 with descriptions**. Their ids start at 1,000,000 so they
stay clear of Goodbooks' 1..10000.

Three problems follow from books nobody in the training data has rated.

**No latent vector.** `ml/alexandria_ml/cold_start.py` projects one: for each unrated book, take the
10 nearest rated books by content embedding and average their BPR factors and item bias, weighted by
similarity. The borrowed vector is scaled by 0.85, because borrowed evidence is weaker than learned
evidence and without the shrink a new book can outrank the very books it borrowed from. The
projection runs inside the pipeline before anything is exported, so evaluation and serving see the
same vectors.

**No popularity signal.** Open Library shelf counts and Goodreads rating counts are different
scales, and the ranker uses popularity as a feature. `map_popularity()` maps each new book's shelf
count onto the Goodbooks rating-count distribution by percentile, capped at the 75th percentile so
no unrated book is handed a blockbuster's prior. The displayed `ratings_count` keeps its real value;
only the ranking prior is mapped.

**They cannot be measured.** Held-out 2017 ratings can never reward a 2021 book, so any new title in
a result list can only lower measured accuracy. Rather than let catalog freshness trade against
ranking quality, unrated books are kept out of the ranked candidate pool entirely and fill a small
number of reserved slots instead (`RECOMMENDATION_NEW_BOOK_SLOTS`, 2 per page of 20), inserted at
fixed positions with the reason `new_release`.

Cost of the change on the test set: NDCG@20 0.3123 → 0.3090 (-1.0%), Recall@20 0.2826 → 0.2792
(-1.2%), cold start 0.1576 → 0.1601 (+1.6%), all inside the gate's tolerances. A control run (old
catalog, current code) reproduced the live model to four decimals, which is how the drop was
attributed to the catalog rather than to retraining noise.

## Model refresh without downtime

The seeder upserts books (`INSERT ... ON CONFLICT DO UPDATE`, keeping user interactions) and writes
the model manifest last. Each API instance checks the manifest's `model_version` at most once per
`MODEL_RELOAD_INTERVAL_S` (default 60 s) and rebuilds its in-memory recommender when it changes, so
a new model goes live without a redeploy.

## Retraining loop and promotion gate

Retraining is only safe if a worse model cannot reach production, so every run is recorded and
gated.

```mermaid
flowchart LR
    A[Weekly schedule] --> S{Inputs moved<br/>since the live model?}
    S -- no --> Z[Skip the run]
    S -- yes --> B[Train: Goodbooks + app ratings]
    B --> C[Evaluate on the held-out test split]
    C --> CF[Fingerprint probe readers]
    CF --> D{Promotion gate<br/>live + reference}
    D -- no regression --> E[Seed database] --> F[API hot-reloads within 60 s]
    D -- regression --> G[Record, fail the run, keep the live model]
    F --> H[Readers rate books] --> B
```

**Gate metrics** (`ml/alexandria_ml/registry.py`), each with a tolerance for run-to-run noise from
negative sampling:

| Metric | Why it is in the gate | vs live | vs reference |
|---|---|---|---|
| `rerank_rated_only.ndcg@20` | ranking quality on the books the test set can judge | 2% | 5% |
| `rerank_rated_only.recall@20` | did we surface the books they went on to love | 2% | 5% |
| `rerank_cold5.ndcg@20` | new readers see the app at its worst | 5% | 10% |
| `rerank_rated_only.coverage@20` | catches the popularity drift that the ranker exposed | 10% | 20% |

Each candidate is checked twice: against the model currently live, and against a pinned **reference
model** on a wider budget. The second check exists because the first one cannot see slow decay.
Ten retrains losing 1.9% each would every one of them pass a 2% gate and leave the model 17% worse
than where it started; measured against a fixed baseline, that run of small losses is stopped around
the third step. The reference is the first promoted model by default and is re-pinned deliberately
(`python -m alexandria_ml.promote --set-reference <version>`) when a change of direction is intended
rather than accidental.

`ml/model_registry.json` keeps the production version and the last 50 runs with their metrics and
decisions - the audit trail for "why is this model live?". A model trained without a ranker is
compared against the stage-1 rows instead, so the gate still works if the second stage is skipped.

**Skipping a retrain that cannot change anything.** A scheduled run first hashes everything it
depends on: the contents of the Goodbooks dump, the Open Library enrichment and recent-releases
caches, the BPR and ranker settings, and the number of app ratings. If that fingerprint matches the
one stored with the live model, the run stops before the embedding step and the later steps are
skipped with it.

This was not theoretical. Eleven scheduled runs between 12 October and 21 December 2026 trained on
inputs that never moved: a static Goodbooks dump, a packaged recent-releases file and an app with no
traffic. Rated-only NDCG@20 alternated between 0.3077 and 0.3097, and probe overlap alternated
between 100% and 82%, because consecutive runs were landing on one of two near-identical models
depending on whether the dataset cache was restored. The registry filled with interchangeable
entries and the drift comparison was measuring build-to-build noise instead of anything about the
model. The fingerprint check is what makes a drift signal worth reading: after it, two models being
compared differ because an input differed.

The hash is over file contents rather than timestamps, since a cache restore or a re-download
rewrites mtimes without changing a byte. It covers the settings too, so retuning a hyperparameter
forces a retrain even when no data moved. A manual run from the Actions tab always retrains, which
is the escape hatch when the fingerprint is wrong about something.

**Closing the loop.** `--app-feedback` appends ratings from the app's `interactions` table to the
training data as extra users (loved → 5, liked → 4, disliked → 2; "want to read" is intent, not an
opinion, and is ignored). App users are numbered above the Goodbooks range so the two never
collide.

**Simulated readers.** With no production traffic yet, `alexandria_ml/simulate_traffic.py` replays
real Goodbooks users against a running API: each signs up, onboards with three books they loved,
and answers recommendations the way they historically rated those books. It reports something
offline evaluation cannot - the share of recommendations the reader had an opinion on (~39% in a
20-reader run) and how many of those were positive.

**Operations.** The workflow needs a `DATABASE_URL` repository secret to deploy; without it, it
still trains, evaluates, records and uploads artifacts, and simply skips the deploy step.

## Drift monitoring

The gate answers "is this model worse than the last one". It cannot answer "has this model become a
different model", and those are not the same question: the popularity drift that shipped once moved
NDCG@20 by almost nothing while changing what every reader was actually shown. Accuracy is an
average over thousands of users, and averages are where that kind of change goes to hide.

`ml/alexandria_ml/drift.py` measures it directly, without needing production traffic.

**A fixed probe cohort.** Ten readers defined by books they loved, not by user id: a hard-SF reader
(*The Martian*, *Ender's Game*, *Ready Player One*), an epic-fantasy reader, a thriller reader, and
so on. They are resolved by title, so they survive the catalog being renumbered or extended. Every
run asks the freshly trained model what it would show each of them under the real serving
configuration, and stores the answer in the manifest:

| Recorded per run | Catches |
|---|---|
| top-20 book ids per reader | the lists turning over |
| mean popularity percentile of everything recommended | drift towards bestsellers |
| genre mix | a model that quietly stops recommending a genre |
| share of reserved new-release slots filled | the cold-start path silently breaking |

At promotion the new fingerprint is compared against the live model's stored one: Jaccard overlap
per reader, popularity shift, and total-variation distance between genre mixes. Because only the
summary is stored, no old artifacts need to be kept around.

These are **warnings, not blockers**. A better model is allowed to change its mind, and a gate that
fails on disagreement would reject every genuine improvement. The warning is there to make someone
look before the model ships.

**Input drift.** Catalog size, rated-book count, rating and user counts, ratings per user, median
popularity and description coverage are recorded each run; anything that moves more than 25% is
called out. The inputs do change on their own here, since the catalog grows with each Open Library
pull and `--app-feedback` adds real readers to the training data.

What a silent regression looks like in practice, with metrics held identical:

```
PROMOTE: no blocking regressions
  ok   rerank_rated_only.ndcg@20        live 0.3090 -> candidate 0.3090 (+0.0%)
drift: see warnings
  probe readers: 10% of top-20 kept (worst reader 3%), popularity +15.0%, genre mix 73.8%
  WARN probe readers keep only 10% of their recommendations
  WARN recommendations are 15% more popular
  WARN genre mix moved 74%
```

An exported model can be fingerprinted without retraining
(`python -m alexandria_ml.drift --artifacts artifacts`), which is how the current production model
got a baseline rather than waiting two retrain cycles for drift monitoring to mean anything.

## Known limitations

- 22% of books still have no description; their embedding is the metadata view only.
- Probe-cohort drift is read by a person, not acted on: nothing fails when the warnings fire.
  With production traffic the same fingerprint could be compared against what readers actually
  engaged with, which would make it a measurement rather than a signal.
- The catalog is 12,220 popular books, so niche titles can't be matched.
- Post-2017 titles are ranked from borrowed latent vectors and can only appear in reserved
  slots, so their placement is never as good as a rated book's. Ratings collected in the app
  are the way out: once a new book has real feedback it joins the ranked pool.
- Popularity bias in the ratings data; mitigated (not solved) by MMR and exploration.
- Fold-in uses BPR-trained factors with an ALS-style objective - an approximation. It still trails
  BPR's learned user vectors for heavy users; an ALS-trained model would make fold-in exact.
