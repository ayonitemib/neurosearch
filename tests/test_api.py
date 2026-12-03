import pytest
from conftest import make_pdf
from fastapi.testclient import TestClient

from neurosearch.api import app, get_index, get_llm


@pytest.fixture
def client(index, llm):
    app.dependency_overrides[get_index] = lambda: index
    app.dependency_overrides[get_llm] = lambda: llm
    yield TestClient(app)
    app.dependency_overrides.clear()


def _upload(client, data: bytes, name: str = "contract.pdf"):
    return client.post("/documents", files={"file": (name, data, "application/pdf")})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_then_query(client):
    upload = _upload(client, make_pdf(["Scope of the agreement.", "Records are kept for seven years."]))
    assert upload.status_code == 201
    body = upload.json()
    assert body["filename"] == "contract.pdf"
    assert body["pages"] == 2
    assert body["chunks"] == 2

    query = client.post(f"/documents/{body['doc_id']}/query", json={"question": "How long are records kept?"})
    assert query.status_code == 200
    result = query.json()
    assert result["answer"] == "The retention period is seven years [p. 2]."
    assert sorted(s["page"] for s in result["sources"]) == [1, 2]


def test_reupload_does_not_duplicate_chunks(client, index):
    data = make_pdf(["Only page."])
    _upload(client, data)
    _upload(client, data)
    assert len(index.store.store) == 1


def test_query_unknown_document_is_404(client):
    response = client.post("/documents/does-not-exist/query", json={"question": "Anything?"})
    assert response.status_code == 404


def test_empty_question_is_rejected(client):
    assert client.post("/documents/x/query", json={"question": ""}).status_code == 422


def test_non_pdf_upload_is_400(client):
    assert _upload(client, b"this is not a pdf", "notes.pdf").status_code == 400


def test_pdf_without_text_is_422(client):
    response = _upload(client, make_pdf([""]), "scan.pdf")
    assert response.status_code == 422
    assert "OCR" in response.json()["detail"]
