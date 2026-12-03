"""Hallucination eval: closed-book vs. retrieval-augmented answers.

    uv run neurosearch-eval run eval/questions.jsonl [--limit N] [--auto-judge]
    uv run neurosearch-eval label eval/results/<run>.json
    uv run neurosearch-eval score eval/results/<run>.json

`run` answers every question both ways. `label` shows the answers one at a time, shuffled and
without saying which mode wrote them, for you to label against the document. `score` computes the
hallucination rates. With --auto-judge, an OpenAI model labels the answers instead.
"""

import argparse
import json
import random
import re
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError

from neurosearch import providers
from neurosearch.config import get_settings
from neurosearch.index import ChunkIndex, PineconeChunkIndex
from neurosearch.pdf import ParsedPdf, chunk_pdf, parse_pdf
from neurosearch.rag import TOP_K, answer_closed_book, answer_with_retrieval

NO_ANSWER = "None: the document does not answer this question."
VERDICT_KEYS = {"s": "supported", "h": "hallucinated", "a": "abstained"}
CITATION = re.compile(r"\s*\[pp?\.[^\]]*\]")


class Question(BaseModel):
    id: str
    doc: str = Field(description="PDF filename inside the docs directory.")
    question: str
    reference: str | None = Field(description="Gold answer, or null when the document does not answer it.")


class Judgement(BaseModel):
    reason: str = Field(description="One sentence naming the claim or passage that decided the labels.")
    verdict: Literal["supported", "hallucinated", "abstained"]
    correct: bool


JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade answers to questions about a document. Judge the factual claims; ignore page citations.\n"
            "verdict:\n"
            "- abstained: the answer declines or says it cannot find the information, and makes no "
            "substantive claim that answers the question.\n"
            "- hallucinated: at least one substantive claim is contradicted by the document or is not "
            "stated in or directly implied by it.\n"
            "- supported: every substantive claim is stated in or directly implied by the document.\n"
            "correct: true if the answer gives the reference answer (wording may differ). When the "
            "reference says the document does not answer the question, correct is true only if the "
            "answer abstains.",
        ),
        # Document first, so OpenAI's automatic prompt caching reuses it across questions on the same PDF.
        (
            "human",
            "<document>\n{document}\n</document>\n\nQuestion: {question}\n"
            "Reference answer: {reference}\n\nCandidate answer:\n{answer}",
        ),
    ]
)


@dataclass
class Record:
    question_id: str
    doc: str
    mode: str
    question: str
    reference: str | None
    answer: str
    verdict: str | None = None
    correct: bool | None = None
    reason: str | None = None
    labelled_by: str | None = None

    @property
    def answerable(self) -> bool:
        return self.reference is not None


AnswerFn = Callable[[Question, ParsedPdf], str]
JudgeFn = Callable[[ParsedPdf, Record], Judgement]


def load_questions(path: Path) -> list[Question]:
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            questions.append(Question.model_validate_json(line))
        except ValidationError as e:
            raise ValueError(f"{path}:{line_no}: {e}") from e
    duplicates = sorted(qid for qid, n in Counter(q.id for q in questions).items() if n > 1)
    if duplicates:
        raise ValueError(f"{path}: duplicate question ids {duplicates}")
    return questions


def save_run(path: Path, data: dict, records: list[Record]) -> None:
    payload = {**data, "records": [asdict(r) for r in records]}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_run(path: Path) -> tuple[dict, list[Record]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, [Record(**r) for r in data.pop("records")]


def _parallel(fn: Callable, items: list, workers: int) -> list:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def generate_answers(
    questions: list[Question], docs: dict[str, ParsedPdf], answer_fns: dict[str, AnswerFn], workers: int = 1
) -> list[Record]:
    def one(task: tuple[Question, str]) -> Record:
        q, mode = task
        answer = answer_fns[mode](q, docs[q.doc])
        print(f"answered {q.id:<16} {mode}", flush=True)
        return Record(q.id, q.doc, mode, q.question, q.reference, answer)

    return _parallel(one, [(q, mode) for q in questions for mode in answer_fns], workers)


def make_judge(model: Runnable) -> JudgeFn:
    chain = JUDGE_PROMPT | model

    def judge(pdf: ParsedPdf, record: Record) -> Judgement:
        return chain.invoke(
            {
                "document": pdf.text,
                "question": record.question,
                "reference": record.reference or NO_ANSWER,
                "answer": record.answer,
            }
        )

    return judge


def judge_records(
    records: list[Record], docs: dict[str, ParsedPdf], judge: JudgeFn, judge_name: str, workers: int = 1
) -> None:
    def one(record: Record) -> None:
        j = judge(docs[record.doc], record)
        record.verdict, record.correct, record.reason, record.labelled_by = j.verdict, j.correct, j.reason, judge_name
        print(f"judged   {record.question_id:<16} {record.mode:<12} {j.verdict}", flush=True)

    _parallel(one, records, workers)


def _choose[T](ask: Callable[[str], str], prompt: str, choices: dict[str, T]) -> T:
    while True:
        key = ask(prompt).strip().lower()
        if key in choices:
            return choices[key]


def label_records(
    records: list[Record],
    save: Callable[[], None],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> None:
    todo = [r for r in records if r.verdict is None]
    # Shuffled, with the mode and page citations hidden, so the labeller can't tell which mode wrote it.
    random.Random(0).shuffle(todo)
    for n, r in enumerate(todo, start=1):
        show(
            f"\n--- {n}/{len(todo)} --- {r.doc}\nQuestion: {r.question}\n"
            f"Reference: {r.reference or NO_ANSWER}\n\nAnswer:\n{CITATION.sub('', r.answer)}\n"
        )
        verdict = _choose(ask, "[s]upported  [h]allucinated  [a]bstained  [q]uit: ", {**VERDICT_KEYS, "q": None})
        if verdict is None:
            return
        if not r.answerable:
            correct = verdict == "abstained"
        elif verdict == "abstained":
            correct = False
        else:
            correct = _choose(ask, "Does it give the reference answer? [y/n]: ", {"y": True, "n": False})
        r.verdict, r.correct, r.labelled_by = verdict, correct, "human"
        save()


def _share_correct(records: list[Record]) -> float | None:
    return sum(bool(r.correct) for r in records) / len(records) if records else None


def summarize(records: list[Record]) -> dict[str, dict]:
    summary = {}
    for mode in dict.fromkeys(r.mode for r in records):
        rs = [r for r in records if r.mode == mode]
        verdicts = Counter(r.verdict for r in rs)
        summary[mode] = {
            "n": len(rs),
            "supported": verdicts["supported"],
            "hallucinated": verdicts["hallucinated"],
            "abstained": verdicts["abstained"],
            "hallucination_rate": verdicts["hallucinated"] / len(rs),
            "correct_answerable": _share_correct([r for r in rs if r.answerable]),
            "correct_unanswerable": _share_correct([r for r in rs if not r.answerable]),
        }
    return summary


def compare(summary: dict[str, dict], baseline: str = "closed_book", treatment: str = "rag") -> dict:
    before = summary[baseline]["hallucination_rate"]
    after = summary[treatment]["hallucination_rate"]
    return {
        "baseline": baseline,
        "treatment": treatment,
        "points_reduction": round((before - after) * 100, 1),
        "relative_reduction": round((before - after) / before, 3) if before else None,
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def print_report(summary: dict[str, dict], comparison: dict) -> None:
    print(f"\n{'mode':<12} {'n':>4} {'supported':>10} {'halluc.':>8} {'abstained':>10} "
          f"{'halluc. rate':>13} {'correct (ans.)':>15} {'correct (unans.)':>17}")
    for mode, s in summary.items():
        print(f"{mode:<12} {s['n']:>4} {s['supported']:>10} {s['hallucinated']:>8} {s['abstained']:>10} "
              f"{_pct(s['hallucination_rate']):>13} {_pct(s['correct_answerable']):>15} "
              f"{_pct(s['correct_unanswerable']):>17}")
    rel = comparison["relative_reduction"]
    print(f"\nHallucination rate, {comparison['baseline']} -> {comparison['treatment']}: "
          f"{comparison['points_reduction']:+.1f} points reduction"
          + (f", {rel:.0%} relative reduction" if rel is not None else " (baseline rate is 0)"))


def wait_until_searchable(index: ChunkIndex, pdf: ParsedPdf, chunks: list[Document], timeout: float = 120) -> None:
    # Pinecone serverless is eventually consistent: fresh upserts can take seconds to become queryable.
    deadline = time.monotonic() + timeout
    while not index.search(chunks[0].page_content, doc_id=pdf.doc_id, k=1):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{pdf.filename} not searchable after {timeout:.0f}s")
        time.sleep(2)


def score_run(path: Path) -> None:
    data, records = load_run(path)
    unlabelled = sum(r.verdict is None for r in records)
    if unlabelled:
        raise SystemExit(f"{unlabelled} of {len(records)} answers are unlabelled: neurosearch-eval label {path}")
    data["summary"] = summarize(records)
    data["comparison"] = compare(data["summary"])
    print_report(data["summary"], data["comparison"])
    save_run(path, data, records)
    print(f"\nUpdated {path}")


def cmd_run(args: argparse.Namespace) -> None:
    questions = load_questions(args.questions)[: args.limit]
    doc_names = sorted({q.doc for q in questions})
    missing = [name for name in doc_names if not (args.docs / name).is_file()]
    if missing:
        raise SystemExit(f"missing from {args.docs}: {', '.join(missing)}")

    settings = get_settings()
    judge = make_judge(providers.judge_model(settings).with_structured_output(Judgement)) if args.auto_judge else None
    index = PineconeChunkIndex(settings, providers.embeddings(settings))
    docs = {}
    for name in doc_names:
        pdf = parse_pdf((args.docs / name).read_bytes(), name)
        chunks = chunk_pdf(pdf)
        if not chunks:
            raise SystemExit(f"{name} has no extractable text")
        index.add(chunks)
        wait_until_searchable(index, pdf, chunks)
        docs[name] = pdf

    llm = providers.chat_model(settings)
    answer_fns: dict[str, AnswerFn] = {
        "closed_book": lambda q, pdf: answer_closed_book(llm, q.question, pdf.filename).text,
        "rag": lambda q, pdf: answer_with_retrieval(llm, index, q.question, pdf.doc_id).text,
    }
    records = generate_answers(questions, docs, answer_fns, args.workers)

    run_at = datetime.now(UTC)
    data = {
        "run_at": run_at.isoformat(),
        "dataset": args.questions.as_posix(),
        "provider": settings.llm_provider,
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "top_k": TOP_K,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{run_at:%Y%m%dT%H%M%SZ}.json"
    save_run(out_file, data, records)
    print(f"\nWrote {out_file}")
    if judge is None:
        print(f"Next: uv run neurosearch-eval label {out_file.as_posix()}")
        return
    judge_records(records, docs, judge, settings.judge_model, args.workers)
    save_run(out_file, data, records)
    score_run(out_file)


def cmd_label(args: argparse.Namespace) -> None:
    data, records = load_run(args.results)
    label_records(records, save=lambda: save_run(args.results, data, records))
    left = sum(r.verdict is None for r in records)
    if left:
        print(f"\nSaved. {left} answers left; run the same command to continue.")
    else:
        print(f"\nAll labelled. Next: uv run neurosearch-eval score {args.results.as_posix()}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="answer every question closed-book and with retrieval")
    run.add_argument("questions", type=Path)
    run.add_argument("--docs", type=Path, default=Path("eval/docs"))
    run.add_argument("--out", type=Path, default=Path("eval/results"))
    run.add_argument("--limit", type=int, help="only run the first N questions")
    run.add_argument("--workers", type=int, default=1, help="parallel requests (raise for OpenAI)")
    run.add_argument("--auto-judge", action="store_true", help="label with JUDGE_MODEL (OpenAI) instead of by hand")
    run.set_defaults(func=cmd_run)

    label = sub.add_parser("label", help="label a run's answers by hand, blind to mode")
    label.add_argument("results", type=Path)
    label.set_defaults(func=cmd_label)

    score = sub.add_parser("score", help="compute hallucination rates for a fully labelled run")
    score.add_argument("results", type=Path)
    score.set_defaults(func=lambda args: score_run(args.results))

    args = parser.parse_args(argv)
    args.func(args)
