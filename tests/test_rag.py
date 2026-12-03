import pytest
from langchain_core.documents import Document

from neurosearch.rag import HONESTY, DocumentNotIndexed, answer_closed_book, answer_with_retrieval


def _chunk(doc_id: str, page: int, text: str) -> Document:
    return Document(page_content=text, metadata={"doc_id": doc_id, "filename": f"{doc_id}.pdf", "page": page})


def test_retrieval_only_uses_the_requested_document(index, llm):
    index.add([_chunk("doc-a", 1, "Alpha clause."), _chunk("doc-a", 2, "Records are kept seven years.")])
    index.add([_chunk("doc-b", 1, "Unrelated beta text.")])

    answer = answer_with_retrieval(llm, index, "How long are records kept?", "doc-a")

    assert answer.text == "The retention period is seven years [p. 2]."
    assert {c.metadata["doc_id"] for c in answer.sources} == {"doc-a"}
    prompt = "\n".join(m.content for m in llm.received[-1])
    assert "[p. 2] Records are kept seven years." in prompt
    assert "beta" not in prompt
    assert HONESTY in prompt


def test_retrieval_handles_float_page_numbers_from_pinecone(index, llm):
    index.add([_chunk("doc-a", 3, "Text.")])
    index.store.store["doc-a-0"]["metadata"]["page"] = 3.0
    answer_with_retrieval(llm, index, "q", "doc-a")
    assert "[p. 3] Text." in "\n".join(m.content for m in llm.received[-1])


def test_unknown_document_raises(index, llm):
    with pytest.raises(DocumentNotIndexed):
        answer_with_retrieval(llm, index, "q", "missing")
    assert llm.received == []


def test_closed_book_gets_no_excerpts_but_the_same_honesty_instruction(llm):
    answer = answer_closed_book(llm, "How long are records kept?", "contract.pdf")
    prompt = "\n".join(m.content for m in llm.received[-1])
    assert answer.sources == []
    assert "contract.pdf" in prompt
    assert "Excerpts" not in prompt
    assert HONESTY in prompt
