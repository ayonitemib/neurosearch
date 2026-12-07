"""Build eval/questions.jsonl, checking every reference against the PDF text first.

Each answerable question lists (page, quote) evidence that must appear on that PDF page.
Each unanswerable question lists regexes that must not match anywhere in the document.
Nothing is written if any check fails.

Usage: uv run python eval/build_questions.py
"""

import json
import re
import sys
from pathlib import Path

from neurosearch.evaluation import load_questions
from neurosearch.pdf import parse_pdf

DOCS = Path(__file__).parent / "docs"
OUT = Path(__file__).parent / "questions.jsonl"

GDP = "ECONI-2026-10-Pg1.pdf"
LABOR = "ECONI-2026-10-Pg11.pdf"
RULES = "CRPT-119hrpt1.pdf"
CREC = "CREC-2026-11-20-dailydigest.pdf"
BUDGET = "BUDGET-2026-BUD.pdf"
CONST = "CDOC-116sdoc3 Declaration of independece.pdf"
BUDRES = "CRPT-119hrpt4.pdf"
ENR = "BIG BEAUTIFUL BILLS-119hr1enr.pdf"
RH = "BILLS-119hr1rh.pdf"

# (id, doc, question, reference or None, evidence [(page, quote)] or absent [regex])
QUESTIONS = [
    ("gdp-01", GDP, "According to the advance estimates, at what annual rate did real GDP grow in the third quarter of 2026?",
     "3.4 percent at an annual rate (real GDP in chained 2017 dollars). (PDF p. 1)",
     [(1, "dollars rose 3.4 percent (annual rate)")]),
    ("gdp-02", GDP, "How much did current-dollar GDP and the chained price index rise in the third quarter of 2026?",
     "Current-dollar GDP rose 5.6 percent and the chained price index rose 2.3 percent (annual rates). (PDF p. 1)",
     [(1, "current dollar GDP rose 5.6 percent, and the chained price index rose 2.3 percent")]),
    ("gdp-03", GDP, "What was U.S. gross domestic product for the full year 2025, in current dollars?",
     "$30,861.3 billion. (PDF p. 1)",
     [(1, "30,861")]),
    ("gdp-04", GDP, "What was real GDP growth in the fourth quarter of 2026?", None,
     [r"fourth quarter of 2026"]),

    ("labor-01", LABOR, "How did unemployment, as measured by the household survey, change in October 2026?",
     "It fell 41,000 to 7.1 million. (PDF p. 1)",
     [(1, "fell 41,000 to 7.1 million")]),
    ("labor-02", LABOR, "What was the unemployment rate in October 2026?",
     "4.1 percent. (PDF p. 1, October 2026 row of the table)",
     [(1, "275,682 170,683 163,615")]),
    ("labor-03", LABOR, "Why is there no data for October 2025 in the labor force table?",
     "Data for October 2025 are unavailable due to the 2025 lapse in appropriations. (PDF p. 1)",
     [(1, "Data for October 2025 are unavailable due to the 2025 lapse in appropriations")]),
    ("labor-04", LABOR, "How much did average hourly earnings grow in October 2026?", None,
     [r"hourly"]),

    ("rules-01", RULES, "By what record vote did the Committee on Rules report House Resolution 53?",
     "9 to 3. (PDF p. 1)",
     [(1, "by a record vote of 9 to 3")]),
    ("rules-02", RULES, "Under what kind of rule does the resolution provide for consideration of S. 5, the Laken Riley Act?",
     "A closed rule. (PDF p. 1)",
     [(1, "under a closed rule")]),
    ("rules-03", RULES, "What did amendment #2 to H.R. 471, offered by Representative Neguse, propose, and what happened to the motion to make it in order?",
     "It would insert the updated text of the Tim Hart Wildland Firefighter Classification and Pay Parity Act to improve "
     "pay and benefits for federal wildland firefighters; Mr. McGovern's motion to make it in order was defeated 3-9. (PDF p. 2)",
     [(2, "Tim Hart Wildland Fire"), (2, "Defeated: 3–9")]),
    ("rules-04", RULES, "What would Representative Carbajal's amendment to H.R. 471 allow?",
     "It would let the Forest Service give electrical utilities permission to cut and remove trees or other vegetation near "
     "power lines on National Forest System land without requiring a separate timber sale (new Sec. 309, Fire Safe "
     "Electrical Corridors); it is debatable for 10 minutes. (PDF pp. 3-4)",
     [(4, "without requiring a separate timber sale"), (4, "FIRE SAFE ELECTRICAL CORRIDORS")]),
    ("rules-05", RULES, "What was the final House vote on passage of H.R. 471?", None,
     [r"passage", r"final vote"]),

    ("crec-01", CREC, "Which nominations did the Senate confirm on November 20, 2026, and by what votes?",
     "Richard Wesley Bennett of Texas, U.S. District Judge for the Southern District of Texas, 49 yeas to 43 nays "
     "(Vote No. EX. 272); and Courtney Leigh Coker of Texas, U.S. District Judge for the Northern District of Texas, "
     "49 yeas to 41 nays (Vote No. EX. 274). (PDF p. 2)",
     [(2, "ard Wesley Bennett, of Texas"), (2, "By 49 yeas to 43 nays (Vote No. EX. 272)"),
      (2, "Courtney Leigh Coker, of Texas"), (2, "By 49 yeas to 41 nays (Vote No. EX. 274)")]),
    ("crec-02", CREC, "What did S. Res. 967 do?",
     "It honored the life and legacy of Fiona the hippopotamus of the Cincinnati Zoo and Botanical Garden and thanked "
     "the zoo's staff; the Senate agreed to it. (PDF p. 1)",
     [(1, "Fiona the hippopotamus")]),
    ("crec-03", CREC, "When did the House meet and adjourn on November 20, 2026?",
     "It met at 10:30 a.m. and adjourned at 10:32 a.m. (PDF p. 3)",
     [(3, "The House met at 10:30 a.m. and"), (3, "adjourned at 10:32 a.m.")]),
    ("crec-04", CREC, "How many record votes did the Senate take on November 20, 2026?",
     "Eight, bringing the total to 279. (PDF p. 3)",
     [(3, "Eight record votes were taken today")]),
    ("crec-05", CREC, "Which appropriations bill did the Senate begin considering a motion to proceed to?",
     "H.R. 8469, making appropriations for military construction, the Department of Veterans Affairs, and related "
     "agencies for the fiscal year ending September 30, 2027. (PDF p. 2)",
     [(2, "H.R. 8469")]),
    ("crec-06", CREC, "By what vote did the Senate confirm Kyle Frederick Reardon as a U.S. District Judge?", None,
     [r"Reardon[^.]{0,80}\bconfirmed\b"]),

    ("budget-01", BUDGET, "Who signed the letter presenting the President's FY 2026 discretionary funding recommendations, to whom was it addressed, and when?",
     "Russell T. Vought, Director of the Office of Management and Budget, wrote to Senator Susan Collins, Chair of the "
     "Senate Committee on Appropriations, on May 2, 2025. (PDF pp. 1-2)",
     [(1, "Dear Chair Collins"), (1, "May 2, 2025"), (2, "Russell T. Vought")]),
    ("budget-02", BUDGET, "How much does the President propose to cut base non-defense discretionary budget authority for FY 2026?",
     "$163 billion, or 22.6 percent below current-year spending. (PDF p. 1)",
     [(1, "$163 billion"), (1, "22.6")]),
    ("budget-03", BUDGET, "What level of defense spending does the Budget propose for FY 2026?",
     "An increase of 13 percent, to $1.01 trillion. (PDF p. 1)",
     [(1, "increase of 13 percent to $1.01 trillion")]),
    ("budget-04", BUDGET, "How much would the Budget cut the National Institutes of Health, and how would it reorganize NIH research?",
     "$17,965 million below 2025 enacted; it consolidates programs into five new focus areas. (PDF p. 14)",
     [(14, "-17,965"), (14, "five new focus areas")]),
    ("budget-05", BUDGET, "By what percentage would National Science Foundation funding change under the request?",
     "A 55.8 percent cut, from $8.8 billion to $3.9 billion. (PDF p. 44)",
     [(44, "8.8 3.9 -4.9 -55.8%")]),
    ("budget-06", BUDGET, "What does the Budget propose for the Low Income Home Energy Assistance Program, and why?",
     "A $4,025 million cut; it argues LIHEAP is unnecessary because States have policies preventing utility "
     "disconnection for low-income households, and cites GAO fraud concerns. (PDF p. 11)",
     [(11, "LIHEAP -4,025"), (11, "States have policies preventing utility disconnection")]),
    ("budget-07", BUDGET, "What federal deficit does the Budget project for fiscal year 2026?", None,
     [r"projected deficit", r"deficit (of|for|in) (fiscal|FY|20)"]),

    ("const-01", CONST, "Which edition of this publication is it, and under whose direction was it printed?",
     "The twenty-sixth edition, printed under the direction of the Joint Committee on Printing. (PDF p. 5)",
     [(5, "TWENTY-SIXTH EDITION"), (5, "JOINT COMMITTEE ON PRINTING")]),
    ("const-02", CONST, "Who chaired the Joint Committee on Printing listed in this document?",
     "Zoe Lofgren of California, Chairperson. (PDF p. 6)",
     [(6, "Zoe Lofgren, California"), (6, "Chairperson")]),
    ("const-03", CONST, "What age and citizenship requirements does the Constitution set for members of the House of Representatives?",
     "At least twenty-five years old, seven years a citizen of the United States, and an inhabitant of the state they "
     "are chosen in when elected. (PDF p. 7)",
     [(7, "Age of twenty five Years"), (7, "seven Years a Citizen")]),
    ("const-04", CONST, "Under the Constitution's original apportionment, how many Representatives was Virginia entitled to choose?",
     "Ten. (PDF p. 8)",
     [(8, "Virginia ten")]),
    ("const-05", CONST, "According to the Declaration of Independence, why are governments instituted?",
     "To secure the unalienable rights of Life, Liberty, and the Pursuit of Happiness, deriving their just powers from "
     "the consent of the governed. (PDF p. 41)",
     [(41, "Governments are instituted among Men"), (41, "That to secure these Rights")]),
    ("const-06", CONST, "When was the Twenty-Seventh Amendment ratified?",
     "May 7, 1992, by the vote of Michigan; Congress had submitted it to the states on September 25, 1789. (PDF p. 40)",
     [(40, "ratified on May 7, 1992")]),
    ("const-07", CONST, "According to this document, who was the first person to sign the Declaration of Independence?", None,
     [r"Hancock", r"Jefferson"]),
    ("const-08", CONST, "What does this document say about the Equal Rights Amendment?", None,
     [r"Equal Rights"]),

    ("budres-01", BUDRES, "Who chairs the House Committee on the Budget that submitted this report?",
     "Jodey C. Arrington of Texas. (PDF p. 4)",
     [(4, "JODEY C. ARRINGTON, Texas, Chairman")]),
    ("budres-02", BUDRES, "By what vote did the Budget Committee order the fiscal year 2025 budget resolution reported?",
     "21 ayes to 16 nays. (PDF p. 108)",
     [(108, "Fiscal Year 2025—passed 21 ayes to 16 nays")]),
    ("budres-03", BUDRES, "How much deficit reduction is the Committee on Energy and Commerce instructed to find?",
     "Not less than $880 billion over fiscal years 2025 through 2034. (PDF p. 153)",
     [(153, "$880,000,000,000")]),
    ("budres-04", BUDRES, "What do the reconciliation instructions allow or require of the Committee on Ways and Means?",
     "Changes that increase the deficit by not more than $4.5 trillion over fiscal years 2025 through 2034, and an "
     "increase in the statutory debt limit of $4 trillion. (PDF p. 153)",
     [(153, "$4,500,000,000,000"), (153, "debt limit by $4,000,000,000,000")]),
    ("budres-05", BUDRES, "By what date did committees have to submit their reconciliation recommendations?",
     "Not later than March 27, 2025. (PDF p. 152)",
     [(152, "Not later than March 27, 2025")]),
    ("budres-06", BUDRES, "How much deficit reduction does the reconciliation section instruct the Committee on Veterans' Affairs to achieve?", None,
     # p. 51 names the committee only as having jurisdiction over Function 700, not in an instruction.
     [r"VETERANS.{1,3}AFFAIRS\.—", r"Veterans.{1,3}Affairs shall submit"]),

    ("hr1enr-01", ENR, "By how much does this Act increase the statutory limit on the public debt?",
     "$5 trillion ($5,000,000,000,000). (PDF p. 261)",
     [(261, "is increased by $5,000,000,000,000")]),
    ("hr1enr-02", ENR, "What child tax credit amount per child does this Act set?",
     "$2,200, replacing $2,000. (PDF p. 89)",
     [(89, "$2,200"), (89, "$2,000")]),
    ("hr1enr-03", ENR, "What is the maximum annual deduction for qualified tips?",
     "$25,000 per taxable year. (PDF p. 99)",
     [(99, "shall not exceed $25,000")]),
    ("hr1enr-04", ENR, "What is the cap on the deduction for qualified overtime compensation?",
     "$12,500 per taxable year ($25,000 for a joint return). (PDF p. 103)",
     [(103, "shall not exceed $12,500"), (103, "($25,000 in the case of a joint return)")]),
    ("hr1enr-05", ENR, "What are the new children's accounts created by this Act called, and how much does the contribution pilot program provide?",
     "Trump accounts; under the pilot program an eligible child is treated as making a $1,000 payment against tax. "
     "(PDF pp. 108, 116)",
     [(108, "TRUMP ACCOUNTS"), (116, "TRUMP ACCOUNTS CONTRIBUTION PILOT PROGRAM")]),
    ("hr1enr-06", ENR, "How much funding does this Act provide for California high-speed rail?", None,
     [r"high.speed"]),

    ("hr1rh-01", RH, "What short title does this bill give itself?",
     "The One Big Beautiful Bill Act. (PDF p. 3)",
     [(3, "One Big Beautiful Bill")]),
    ("hr1rh-02", RH, "By how much would this bill increase the statutory debt limit?",
     "$4 trillion ($4,000,000,000,000). (PDF p. 1116)",
     [(1116, "increased by $4,000,000,000,000")]),
    ("hr1rh-03", RH, "What child tax credit amount does this bill set, and for which years?",
     "$2,500 per child for taxable years beginning after December 31, 2024 and before December 31, 2028; $2,000 "
     "afterward. (PDF p. 732)",
     [(732, "$2,500"), (732, "$2,000"), (732, "31, 2028")]),
    ("hr1rh-04", RH, "What are the new children's accounts in this bill called, and what does the contribution pilot program provide?",
     "MAGA accounts; the pilot program allows a one-time $1,000 credit for each eligible qualifying child. "
     "(PDF pp. 806, 821)",
     [(806, "MAGA ACCOUNTS"), (821, "one-time credit of $1,000")]),
    ("hr1rh-05", RH, "What does this bill require of TikTok or its parent company?", None,
     [r"TikTok", r"ByteDance"]),
]


def main() -> None:
    pdfs = {}
    problems = []
    for qid, doc, _question, reference, checks in QUESTIONS:
        if doc not in pdfs:
            pdfs[doc] = parse_pdf((DOCS / doc).read_bytes(), doc)
        pages = pdfs[doc].pages
        if reference is None:
            for pattern in checks:
                for n, text in enumerate(pages, start=1):
                    if re.search(pattern, text, re.IGNORECASE):
                        problems.append(f"{qid}: unanswerable but /{pattern}/ matches PDF p. {n}")
                        break
        else:
            for page, quote in checks:
                if quote not in pages[page - 1]:
                    problems.append(f"{qid}: {quote!r} not on PDF p. {page}")
    if problems:
        sys.exit("NOT WRITTEN:\n" + "\n".join(problems))

    rows = [{"id": qid, "doc": doc, "question": q, "reference": ref} for qid, doc, q, ref, _ in QUESTIONS]
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    questions = load_questions(OUT)
    unanswerable = sum(q.reference is None for q in questions)
    print(f"wrote {OUT}: {len(questions)} questions, {unanswerable} unanswerable, {len(pdfs)} documents; all evidence checks passed")


if __name__ == "__main__":
    main()
