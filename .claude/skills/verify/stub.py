"""The real API with a writer that always gives the same query, for a clone with no weights."""

from text_to_sql.serve import create_app


class StubWriter:
    version = "stub"

    def count_tokens(self, schema, question):
        return len(schema.split())

    def write(self, requests, max_seconds=None):
        return ["SELECT name FROM pets" for _ in requests]


def app():
    return create_app(StubWriter())
