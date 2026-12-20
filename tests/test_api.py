import pytest
from fastapi.testclient import TestClient

from text_to_sql.serve import create_app

DDL = "CREATE TABLE pets (name TEXT, age INT);"
DDL_WITH_ROWS = "CREATE TABLE pets (name TEXT, age INT); INSERT INTO pets VALUES ('Rex', 3);"


class FakeWriter:
    version = "test"
    sql = "SELECT name FROM pets"

    def count_tokens(self, schema, question):
        return len(schema.split())

    def write(self, requests, max_seconds=None):
        if requests[0][1] == "boom":
            raise RuntimeError("secret detail")
        assert "Rex" not in requests[0][0]
        return [self.sql]


@pytest.fixture
def client():
    with TestClient(create_app(FakeWriter(), max_waiting=1)) as c:
        yield c


def ask(client, ddl=DDL, question="names?"):
    return client.post("/sql", json={"ddl": ddl, "question": question})


def test_returns_checked_sql(client):
    body = ask(client).json()
    assert body == {"sql": FakeWriter.sql, "valid": True, "error": None, "model_version": "test"}


@pytest.mark.parametrize(
    "sql", ["DROP TABLE pets", "SELECT colour FROM pets", "SELECT 1; SELECT 2"]
)
def test_bad_sql_is_flagged(client, monkeypatch, sql):
    monkeypatch.setattr(FakeWriter, "sql", sql)
    body = ask(client).json()
    assert body["valid"] is False and body["error"]


def test_rows_in_the_ddl_never_reach_the_model(client):
    assert ask(client, DDL_WITH_ROWS).is_success


@pytest.mark.parametrize("ddl", ["", "nonsense", "ATTACH 'x' AS y;", "SELECT 1;"])
def test_rejects_bad_schemas(client, ddl):
    assert ask(client, ddl).status_code == 422


def test_rejects_huge_prompts(client):
    columns = ", ".join(f"c{i} INT" for i in range(1100))
    assert ask(client, f"CREATE TABLE t ({columns});").status_code == 413


def test_errors_do_not_leak_details_or_slots(client):
    for _ in range(3):
        response = ask(client, question="boom")
        assert response.status_code == 500 and "secret" not in response.text
    assert ask(client).is_success


def test_logs_hold_no_customer_data(client, caplog):
    caplog.set_level("INFO")
    ask(client, question="what does Alice earn?")
    assert '"event": "sql"' in caplog.text
    assert "Alice" not in caplog.text and "pets" not in caplog.text


def test_health_and_metrics(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert "sql_requests_total" in client.get("/metrics").text
