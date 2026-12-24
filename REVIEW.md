# Review rules

- A failure that breaks users is Important. Say so.
- Every claim needs a file and line as evidence.
- Skip what CI already checks, lockfiles and generated files.
- Five nits at most.

## What failure means here

- Any way for SQL or a schema to get past the authorizer in `sandbox.py`, or to run without limits.
- `valid: true` for a query that writes, or that doesn't fit the schema.
- Rows from a caller's schema reaching the model, or exception details reaching the response.
- Test examples leaking into training, or a loosened gate in `config.toml`.
