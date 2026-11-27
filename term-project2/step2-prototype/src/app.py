"""연구실 인수인계 노트 - 명령줄 프로토타입.

python src/app.py note "오늘 532 20초 5mW DE 70%" [--date 2025-03-04] [--author 이름]
python src/app.py ask "532 기준 노출 조건은?"
python src/app.py handover
노트는 notebook/ 폴더에 쌓인다 (연구노트 초안 JSON + 원문 메모).
"""
import argparse, datetime, json
import pipeline as P
from llm import ROOT

NB = ROOT / "notebook"


def load_notes():
    notes = {}
    for p in sorted(NB.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        notes[p.stem] = P.render_note(p.stem, d["record"], d["memo"])
    return notes


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("note"); n.add_argument("memo"); n.add_argument("--date", default=str(datetime.date.today()))
    n.add_argument("--author", default="사용자")
    a = sub.add_parser("ask"); a.add_argument("question")
    sub.add_parser("handover")
    args = ap.parse_args()
    NB.mkdir(exist_ok=True)

    if args.cmd == "note":
        rec = P.structure_memo(args.memo, args.date, args.author)
        nid = f"L{len(list(NB.glob('*.json'))) + 1:03d}"
        print(P.render_note(nid, rec))
        for q in rec["missing_questions"]:
            print("  ? " + q)
        if input("이 초안으로 저장할까요? (y/n) ").strip().lower() == "y":
            (NB / f"{nid}.json").write_text(json.dumps({"memo": args.memo, "record": rec}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
            print(f"저장됨: {nid}")
    elif args.cmd == "ask":
        notes = load_notes()
        if not notes:
            print("저장된 연구노트가 없습니다."); return
        out = P.answer(args.question, P.Index(notes))
        print(out["answer"], "\n근거:", ", ".join(out["citations"]) or "-")
    else:
        notes = load_notes()
        if not notes:
            print("저장된 연구노트가 없습니다."); return
        md = P.handover_markdown(P.handover(notes))
        (ROOT / "handover.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
