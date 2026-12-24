# text-to-sql-lora

- Run `bash scripts/check.sh` before calling work done. CI runs the same script, then builds
  the Docker image.
- Treat generated SQL and the schemas people send as hostile. They only ever run through
  `src/text_to_sql/sandbox.py`, because its SQLite authorizer is what stops writes.
- Don't loosen `[gates]` in `config.toml` to make `make evaluate` pass. The README's results
  rest on those limits.
- `artifacts/` is ignored and slow to rebuild, so don't delete it.
- The numbers in `reports/` and `docs/explainer.html` come from a real run. Regenerate them, don't
  edit them by hand.
