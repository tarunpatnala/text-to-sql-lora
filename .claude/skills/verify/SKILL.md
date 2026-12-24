---
name: verify
description: Start the real text-to-sql-lora API and send it requests. Use after changing anything the server runs.
---

The trained weights are not in the repository, so a fresh clone runs the real server with
the stand-in model in `stub.py`. It proves the API works, not that the model is good.

Start the server in the background:

```bash
uv run uvicorn --factory --app-dir .claude/skills/verify stub:app --port 8763 --no-access-log
```

If `artifacts/merged/manifest.json` exists, use `make serve` instead: that is the real model.

Then check each of these and show the output:

```bash
curl -s 127.0.0.1:8763/healthz
curl -s 127.0.0.1:8763/sql -H 'content-type: application/json' \
  -d '{"ddl": "CREATE TABLE pets (name TEXT, age INT);", "question": "names?"}'
curl -s 127.0.0.1:8763/sql -H 'content-type: application/json' \
  -d '{"ddl": "CREATE TABLE cats (age INT);", "question": "names?"}'
curl -s -o /dev/null -w '%{http_code}\n' 127.0.0.1:8763/sql \
  -H 'content-type: application/json' -d '{"ddl": "SELECT 1;", "question": "names?"}'
```

- Health answers 200.
- The stand-in always writes `SELECT name FROM pets`, so the first query has `"valid": true`
  and the second, which has no such table, has `"valid": false` and an error.
- A schema with no table answers 422.

Stop the server when you are done. Do not run `make train` to verify a change: it is slow.
Model changes need `make evaluate`, which only works after training, so say if you could not
run it.
