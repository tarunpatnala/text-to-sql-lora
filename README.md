# text-to-sql-lora

Qwen3-0.6B, fine-tuned with LoRA on a laptop to write SQL. Send it `CREATE TABLE` statements
and a question in English, and it returns one SQLite query. It checks that the query is
read-only and fits the tables before returning it.

![How it is built and used](docs/architecture.svg)

To see what LoRA changes inside the model, clone the repository and open
[`docs/explainer.html`](docs/explainer.html) in a browser. The weights and examples there come
from this training run.

## Results

Both models answered the same 1,000 questions, with the same prompt and no examples. No test
schema appears in training. An answer counts only if running it returns the same rows as the
reference answer.

| | Before (Qwen3-0.6B) | After LoRA |
|---|---|---|
| Correct answers | 48.0% ± 3.1 | **67.3% ± 2.9** |
| Queries SQLite could run | 92.3% | 97.1% |

Tuning fixed 237 answers and broke 44 (exact two-sided test, p < 10⁻³²). The gain is largest on
single joins (29% to 64%) and aggregation (38% to 65%). By-question results are in
[`reports/predictions.jsonl`](reports/predictions.jsonl).

Training added 10.1 million LoRA numbers to a frozen model of 596 million (1.7%) and took 31
minutes on an M5 Pro.

## Use it

The trained weights are not in the repository, so train the model before serving it.

```bash
make setup
make train       # fine-tune, then merge the adapter into the model
make evaluate    # base against tuned, and fail if a quality gate is missed
make serve       # API on http://127.0.0.1:8763
```

```bash
curl -s 127.0.0.1:8763/sql -H 'content-type: application/json' -d '{
  "ddl": "CREATE TABLE orders (id INT, customer TEXT, total REAL); CREATE TABLE customers (name TEXT, city TEXT);",
  "question": "What is the total spent by customers from Sydney?"}'
```

```json
{"sql": "SELECT SUM(total) FROM orders JOIN customers ON orders.customer = customers.name WHERE customers.city = 'Sydney'",
 "valid": true, "error": null, "model_version": "ba8fd9d6a8cc"}
```

The server never runs the query against your data. `valid` says whether it is a single
read-only query that fits the tables you sent. If it is not, `error` says why.

## How it works

1. **Keep what can be checked.** From 105,851 examples, only those whose reference SQL runs in
   SQLite, returns rows, and does not depend on today's date are kept. So are only questions
   that can be answered from what the model sees. If the reference uses `warehouse_id = 3` but
   the question says "Tokyo", the example is dropped, because it would teach the model to make
   values up. That removed 5,919 examples, 10% of those that passed the other checks.
2. **No schema in two places.** Splits are made by exact schema, so none is in both training
   and test. Similar ones are: 604 of the 1,000 test schemas use the same table names as a
   training schema, though never an identical schema. On the 268 that share no table name with
   training, the gain is smaller but clear (52% to 68%). The model sees only `CREATE TABLE`
   statements. The sample rows are used for scoring and never shown to it.
3. **LoRA.** The base model is frozen. Each of its attention and feed-forward layers gets two
   thin matrices of rank 16, and only those are trained: 2 epochs over 12,000 examples. Loss
   counts only the SQL tokens, never the prompt.
4. **Merge.** The trained matrices are folded into the base weights, so the server loads one
   ordinary model and needs no LoRA library.
5. **Score by running.** Each query runs in a fresh in-memory database. Rows are compared by
   value, and row order counts only when the reference has an outer `ORDER BY`.

## Safety and serving

- **SQL sandbox.** SQLite asks a callback before every action a statement would take, and
  everything except reading is refused: no writes, no `ATTACH`, no `PRAGMA`. Queries stop
  after 1 second, and a database cannot grow past 16 MB. Tests cover each of these, including
  a schema that tried to use 2.4 GB of memory before the limit was added.
- **Private by default.** Logs record the outcome and time, never the schema or question. Rows
  sent in the DDL never reach the model.
- **Local by default.** The API has no login, so it listens only on this machine. Put it behind
  authentication before exposing it.
- **Bounded work.** One query is written at a time, with at most 4 waiting. Anyone else gets a
  503 with `Retry-After`. Prompts are capped at 2,048 tokens and generation at 30 seconds.
- **Same answers everywhere.** Training, evaluation and the server build the prompt with the
  same function. The model's checksums are checked at startup.
- **Container.** Non-root, read-only filesystem, no Linux capabilities, CPU-only PyTorch, model
  mounted, Hugging Face offline. It needs about 3.5 GB of memory.
- **CI.** Formatting, lint, tests and a Docker build. The tests use a tiny random Qwen3, so they
  need no download.

## Limits

- The score can be wrong in both directions. In 10 randomly chosen "wrong" answers, 3 were
  reasonable: one added a column, one left out a column the reference included, and one
  reference was itself broken. But the test databases are tiny (the largest table usually has 3
  rows), so a wrong query can also return the right rows by luck. Read 67% as a comparison with
  the base model, which is scored the same way, not as accuracy on a real database. The scorer
  was not changed after seeing test results.
- This is one training run, with no result on a public benchmark such as Spider.
- The data is synthetic and the tables are small. Real schemas are larger and messier.
- On CPU it takes 2 to 12 seconds per query. A GPU, or a 4-bit build for llama.cpp, would make
  it much faster.
- It writes SQLite. Other dialects will mostly work for simple queries and fail on dates.

## Licence and credits

Created, owned and maintained by [Tarun Patnala](https://github.com/tarunpatnala). The code is
under the [MIT licence](LICENSE).

Data: [synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
by Gretel. Base model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by the Qwen team.
Both are under [Apache 2.0](LICENSES/Apache-2.0.txt); [`NOTICE`](NOTICE) lists what this
repository includes from them. Method: [LoRA](https://arxiv.org/abs/2106.09685) by Hu et al.

## Layout

```
config.toml              every setting for a run
src/text_to_sql/
  sandbox.py             safe SQLite: run, check, compare rows
  data.py                filter and split by schema
  prompt.py              the one prompt used everywhere
  train.py               LoRA training loop
  merge.py               fold LoRA into the base model
  model.py               load the model and write SQL
  evaluate.py            run both models and compare
  serve.py               HTTP API
docs/                    diagram, explainer, and the script that records its numbers
reports/                 results and every prediction from the last run
```
