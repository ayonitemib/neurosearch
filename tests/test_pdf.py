from conftest import make_pdf

from neurosearch.pdf import chunk_pdf, parse_pdf


def test_parse_extracts_text_per_page():
    pdf = parse_pdf(make_pdf(["Scope of the agreement.", "Records are kept for seven years."]), "contract.pdf")
    assert len(pdf.pages) == 2
    assert "Scope" in pdf.pages[0]
    assert "seven years" in pdf.pages[1]
    assert "[Page 2]" in pdf.text


def test_doc_id_is_stable_for_the_same_bytes():
    data = make_pdf(["Same content."])
    assert parse_pdf(data, "a.pdf").doc_id == parse_pdf(data, "b.pdf").doc_id
    assert parse_pdf(make_pdf(["Other content."]), "a.pdf").doc_id != parse_pdf(data, "a.pdf").doc_id


def test_chunks_carry_page_and_doc_metadata():
    long_page = " ".join(f"Clause {i} sets out an obligation of the supplier." for i in range(60))
    pdf = parse_pdf(make_pdf(["Short first page.", long_page]), "contract.pdf")
    chunks = chunk_pdf(pdf, chunk_size=300, chunk_overlap=50)
    assert chunks[0].metadata == {"doc_id": pdf.doc_id, "filename": "contract.pdf", "page": 1}
    page_two = [c for c in chunks if c.metadata["page"] == 2]
    assert len(page_two) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)


def test_blank_pages_produce_no_chunks():
    assert chunk_pdf(parse_pdf(make_pdf(["", ""]), "scan.pdf")) == []
