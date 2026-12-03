import json

import pytest
from langchain_core.runnables import RunnableLambda

from neurosearch.evaluation import (
    NO_ANSWER,
    Judgement,
    Question,
    Record,
    compare,
    generate_answers,
    judge_records,
    label_records,
    load_questions,
    load_run,
    main,
    make_judge,
    save_run,
    summarize,
)
from neurosearch.pdf import ParsedPdf

PDF = ParsedPdf(doc_id="abc", filename="contract.pdf", pages=["Scope.", "Records are kept seven years."])
DOCS = {"contract.pdf": PDF}


def _record(
    mode="rag",
    reference: str | None = "Seven years.",
    answer="a",
    verdict: str | None = None,
    correct: bool | None = None,
    qid="q",
) -> Record:
    return Record(qid, "contract.pdf", mode, "Retention?", reference, answer, verdict, correct)


def _scripted(*keys):
    it = iter(keys)
    return lambda prompt: next(it)


def _write_jsonl(tmp_path, rows):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    return path


def test_load_questions(tmp_path):
    path = _write_jsonl(
        tmp_path,
        [
            {"id": "q1", "doc": "contract.pdf", "question": "Retention?", "reference": "Seven years."},
            {"id": "q2", "doc": "contract.pdf", "question": "Governing law?", "reference": None},
        ],
    )
    questions = load_questions(path)
    assert [q.id for q in questions] == ["q1", "q2"]
    assert questions[1].reference is None


def test_load_questions_reports_the_bad_line(tmp_path):
    path = _write_jsonl(tmp_path, [{"id": "q1", "doc": "c.pdf", "question": "?", "reference": None}, {"id": "q2"}])
    with pytest.raises(ValueError, match=r"questions\.jsonl:2"):
        load_questions(path)


def test_load_questions_rejects_duplicate_ids(tmp_path):
    row = {"id": "q1", "doc": "c.pdf", "question": "?", "reference": None}
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(_write_jsonl(tmp_path, [row, row]))


def test_generate_answers_covers_every_question_in_every_mode():
    questions = [
        Question(id="q1", doc="contract.pdf", question="Retention?", reference="Seven years."),
        Question(id="q2", doc="contract.pdf", question="Governing law?", reference=None),
    ]
    answer_fns = {"closed_book": lambda q, pdf: "guess", "rag": lambda q, pdf: f"grounded {q.id}"}

    records = generate_answers(questions, DOCS, answer_fns, workers=2)

    assert [(r.question_id, r.mode) for r in records] == [
        ("q1", "closed_book"), ("q1", "rag"), ("q2", "closed_book"), ("q2", "rag"),
    ]
    assert records[3].answer == "grounded q2"
    assert records[2].answerable is False
    assert all(r.verdict is None for r in records)


def test_judge_sees_document_reference_and_answer():
    seen = []

    def fake_model(prompt):
        seen.append(prompt.to_string())
        return Judgement(reason="r", verdict="abstained", correct=True)

    judge = make_judge(RunnableLambda(fake_model))
    assert judge(PDF, _record(reference=None, answer="I can't find that.")).verdict == "abstained"
    text = seen[0]
    assert text.index("Records are kept seven years.") < text.index("Retention?")
    assert NO_ANSWER in text
    assert "I can't find that." in text


def test_judge_records_fills_in_labels():
    records = [_record("closed_book", answer="guess"), _record("rag", answer="grounded")]

    def judge(pdf, record):
        guess = record.answer == "guess"
        return Judgement(reason="r", verdict="hallucinated" if guess else "supported", correct=not guess)

    judge_records(records, DOCS, judge, "gpt-test", workers=2)
    assert [(r.verdict, r.correct, r.labelled_by) for r in records] == [
        ("hallucinated", False, "gpt-test"), ("supported", True, "gpt-test"),
    ]


def test_labelling_hides_mode_and_citations():
    records = [_record("rag", answer="Seven years [p. 2].", qid="q1"), _record("closed_book", answer="Ten years.", qid="q2")]
    shown, saves = [], []

    label_records(records, save=lambda: saves.append(1), ask=_scripted("s", "y", "h", "n"), show=shown.append)

    text = "\n".join(shown)
    assert "closed_book" not in text and "rag" not in text
    assert "[p. 2]" not in text and "Seven years." in text
    assert sorted((r.verdict, r.correct) for r in records) == [("hallucinated", False), ("supported", True)]
    assert {r.labelled_by for r in records} == {"human"}
    assert len(saves) == 2


def test_labelling_derives_correct_for_abstentions_without_asking():
    records = [_record(reference=None, qid="unanswerable"), _record(reference="Seven years.", qid="answerable")]
    label_records(records, save=lambda: None, ask=_scripted("a", "a"), show=lambda _: None)
    by_id = {r.question_id: r for r in records}
    assert by_id["unanswerable"].correct is True
    assert by_id["answerable"].correct is False


def test_labelling_reprompts_on_bad_keys_and_resumes_after_quit():
    records = [_record(qid="q1"), _record(qid="q2")]
    saves = []
    label_records(records, save=lambda: saves.append(1), ask=_scripted("x", "s", "maybe", "y", "q"), show=lambda _: None)
    assert sum(r.verdict is not None for r in records) == 1
    assert len(saves) == 1

    label_records(records, save=lambda: saves.append(1), ask=_scripted("h", "n"), show=lambda _: None)
    assert all(r.verdict is not None for r in records)


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "run.json"
    record = _record(verdict="supported", correct=True)
    save_run(path, {"provider": "ollama"}, [record])
    data, records = load_run(path)
    assert data == {"provider": "ollama"}
    assert records == [record]


def _summary_records():
    return [
        _record("closed_book", verdict="hallucinated", correct=False),
        _record("closed_book", verdict="hallucinated", correct=False),
        _record("closed_book", verdict="supported", correct=True),
        _record("closed_book", reference=None, verdict="abstained", correct=True),
        _record("rag", verdict="hallucinated", correct=False),
        _record("rag", verdict="supported", correct=True),
        _record("rag", verdict="supported", correct=True),
        _record("rag", reference=None, verdict="hallucinated", correct=False),
    ]


def test_summarize_and_compare():
    summary = summarize(_summary_records())
    assert list(summary) == ["closed_book", "rag"]
    assert summary["closed_book"]["hallucination_rate"] == 0.5
    assert summary["rag"]["hallucination_rate"] == 0.5
    assert summary["rag"]["correct_answerable"] == pytest.approx(2 / 3)
    assert summary["rag"]["correct_unanswerable"] == 0.0
    assert summary["closed_book"]["correct_unanswerable"] == 1.0
    assert compare(summary) == {
        "baseline": "closed_book", "treatment": "rag", "points_reduction": 0.0, "relative_reduction": 0.0,
    }


def test_compare_with_zero_baseline():
    summary = summarize([_record("closed_book", verdict="abstained", correct=False), _record("rag", verdict="supported")])
    assert compare(summary)["relative_reduction"] is None


def test_score_command_writes_the_summary(tmp_path, capsys):
    path = tmp_path / "run.json"
    records = [
        _record("closed_book", verdict="hallucinated", correct=False),
        _record("closed_book", verdict="supported", correct=True),
        _record("rag", verdict="supported", correct=True),
        _record("rag", verdict="supported", correct=True),
    ]
    save_run(path, {"provider": "ollama"}, records)

    main(["score", str(path)])

    assert "50.0 points reduction, 100% relative reduction" in capsys.readouterr().out
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["comparison"]["relative_reduction"] == 1.0
    assert data["provider"] == "ollama"
    assert len(data["records"]) == 4


def test_score_refuses_a_partly_labelled_run(tmp_path):
    path = tmp_path / "run.json"
    save_run(path, {}, [_record(verdict="supported", correct=True), _record()])
    with pytest.raises(SystemExit, match="1 of 2 answers are unlabelled"):
        main(["score", str(path)])
