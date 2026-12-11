"""Step 3 학습용 합성 데이터 생성기: (메모, 정답 연구노트) 쌍을 규칙으로 만든다.

설계 원칙
- 정답은 '메모에 적힌 값만'. 적히지 않은 항목은 null (Step 2의 정답 기준과 같음).
- 항목마다 메모에 나올 확률을 따로 두어, 값이 빠진 메모가 많이 나오게 한다.
- "같은조건", "기준조건대로" 같은 참조 표현을 넣고, 그 항목의 정답은 null로 둔다 (Step 2의 대표 오류인 '지어낸 값'을 겨냥).
- 표기 변형(약어·단위·어순·날짜 형식)과 판단·교훈 문장을 섞는다.
- 평가용 Step 2 메모 24건과는 별개로 생성하며, 그 문장을 재사용하지 않는다.

python data/gen_synth.py [--v2 | --v3]  ->  data/train[_v2|_v3].jsonl (1000), data/dev[_v2|_v3].jsonl (100)
"""
import json, random, pathlib

ROOT = pathlib.Path(__file__).parent
NAMES = ["김민준", "이서연", "박지훈", "최유진", "정하늘", "강도윤", "윤서아", "임재현", "한지우", "오세린"]
REQUIRED = ["date", "experimenter", "experiment", "laser", "wavelength_nm", "material", "exposure_time_s", "outcome"]
QUESTION = {
    "date": "실험 날짜가 언제인가요?", "experiment": "어떤 실험이었나요?", "laser": "어떤 레이저를 사용했나요?",
    "wavelength_nm": "기록 파장은 몇 nm였나요?", "material": "기록 매질은 무엇이었나요?",
    "exposure_time_s": "노출 시간은 몇 초였나요?", "outcome": "결과는 어땠나요?", "experimenter": "실험자는 누구인가요?",
}
LASERS = [  # (메모 표기 후보, 정답 laser, 정답 파장)
    (["532", "532nm", "532 DPSS", "그린 532"], "532 nm DPSS", 532),
    (["633", "633nm", "633 HeNe", "HeNe 633"], "633 nm HeNe", 633),
    (["473", "473nm", "473 DPSS", "블루 473"], "473 nm DPSS", 473),
    (["520", "520nm 다이오드", "520 LD"], "520 nm 다이오드", 520),
    (["457", "457nm", "457 DPSS"], "457 nm DPSS", 457),
]
MATERIALS = [(["PP필름", "포토폴리머 필름", "PP"], "포토폴리머 필름"), (["필름"], "필름"),
             (["DCG", "DCG 건판"], "DCG"), (["은염건판", "은염 건판"], "은염 건판")]
EXPERIMENTS = [(["HOE 기록", "HOE 찍음", "홀로그램 기록"], "HOE 기록"), (["반사형 HOE 기록", "반사형 기록"], "반사형 HOE 기록"),
               (["투과형 HOE 기록", "투과형 기록"], "투과형 HOE 기록"), (["효율 측정", "DE 측정"], "회절 효율 측정")]
REFS = ["같은조건", "나머지 지난번이랑 같음", "기준조건대로", "어제랑 동일 세팅", "조건 그대로"]


# v3: 원인·다음 할 일을 자유 문장으로 쓴다 (v1/v2는 정해진 문구 6종뿐이라 파인튜닝 모델이 자유 문장 서술을 버렸다).
# test3(v3 학습 전에 작성)에 쓴 원인(워밍업, 홀더, 현상액, 미러 각도, 베이킹 온도, 633 노출 배수, 투과형 노출)은 일부러 넣지 않았다.
V3 = False
NARR = {  # DE 구간별 (원인, 다음 할 일). 한쪽만 쓰는 경우도 생성한다.
    "low": [("바닥 진동", "테이블 공기압 확인 후 재기록"), ("셔터 오작동", "셔터 점검"), ("편광 방향 불일치", "반파장판으로 편광 맞추기"),
            ("레이저 모드 호핑", "레이저 안정화 확인"), ("공조기 바람", "커튼 치고 기록"), ("빔 정렬 틀어짐", "정렬 다시 하고 재시도")],
    "mid": [("노출 부족", "노출 시간 늘리기"), ("과노출", "노출 시간 줄이기"), ("빔 세기 비 불균형", "빔비 1:1로 맞추기"),
            ("실내 온도 변화", "온도 안정된 뒤 기록"), ("렌즈 먼지", "렌즈 닦고 재시도"), ("UV 경화 부족", "경화 시간 늘리기"),
            ("두 빔 경로차", "두 빔 경로 길이 맞추기"), ("라미네이트 기포", "라미네이트 다시 하기"), ("습도 높음", "습도 낮추고 재시도")],
    "high": [("빔비 조정", "이 빔비 유지"), ("진동 차단", "이 방식 유지"), ("조건 적절", "이 조건 유지"), ("경화 시간 늘림", "경화 시간 고정")],
}
C_TPL = ["{c} 때문인 듯", "아마 {c} 때문인 것 같다", "원인: {c}", "{c} 탓인 것 같음", "생각해보니 {c} 문제였음", "{c} 의심", "{c} 영향인 듯"]
A_TPL = ["다음엔 {a}", "{a} 해볼 것", "앞으로는 {a}부터", "{a} 필요", "-> {a}", "교훈: {a}", "{a} 하자"]


def free_narrative(g, tail):
    de = g["efficiency_pct"]
    band = "any" if de is None else ("low" if de < 15 else "mid" if de < 65 else "high")
    c, a = random.choice(NARR["mid"] if band == "any" else NARR[band])
    mode = random.choice(["both", "both", "cause", "action"])
    bits = []
    if mode in ("both", "cause"):
        g["cause"] = c; bits.append(random.choice(C_TPL).format(c=c))
    if mode in ("both", "action"):
        g["next_action"] = a; bits.append(random.choice(A_TPL).format(a=a))
    tail.append(random.choice([". ", ", ", " "]).join(bits))


def pick(p):
    return random.random() < p


def make_sample(idx: int, v2: bool = False):
    if v2 and pick(0.06):
        return multi_wavelength_sample(idx)
    g = {k: None for k in ["date", "experimenter", "experiment", "laser", "wavelength_nm", "material", "material_lot",
                           "exposure_time_s", "power_mw", "beam_ratio", "angle_deg", "temperature_c", "humidity_pct",
                           "post_process", "efficiency_pct", "outcome", "cause", "next_action"]}
    year = random.choice([2023, 2024, 2025]); author = random.choice(NAMES)
    g["experimenter"] = author
    parts = []
    m, d = random.randint(1, 12), random.randint(1, 28)
    if pick(0.9):
        g["date"] = f"{year}-{m:02d}-{d:02d}"
        head = random.choice([f"{m}/{d}", f"{m}월 {d}일", f"{m}.{d}"])
    else:
        head = ""
    if pick(0.7):
        txt, g["experiment"] = random.choice(EXPERIMENTS); parts.append(random.choice(txt))
    ref_used = pick(0.18)  # 참조 표현을 쓰면 일부 조건은 메모에 숫자로 나오지 않는다
    hidden = set(random.sample(["exposure_time_s", "power_mw", "beam_ratio", "angle_deg", "laser"], k=random.randint(2, 4))) if ref_used else set()
    if "laser" not in hidden and pick(0.85):
        txts, g["laser"], g["wavelength_nm"] = random.choice(LASERS)
        t = random.choice(txts); parts.append(t)
        if t.replace("nm", "").isdigit():  # 숫자만 적은 경우 레이저 종류는 알 수 없음
            g["laser"] = f"{g['wavelength_nm']} nm"
    if pick(0.5):
        txt, g["material"] = random.choice(MATERIALS); mt = random.choice(txt)
        if "필름" in g["material"] and pick(0.5):  # 필름 상태는 필름 매질에만 붙인다
            if pick(0.5):
                lot = random.choice(["새거", "새필름", "새 거"]); g["material_lot"] = "새 필름"
            else:
                mo = random.randint(2, 8); lot = f"개봉 {mo}개월 된거"; g["material_lot"] = f"개봉 {mo}개월 된 필름"
            parts.append(f"{mt} {lot}")
        else:
            parts.append(mt)
    if "exposure_time_s" not in hidden and pick(0.8):
        t = random.choice([5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]); g["exposure_time_s"] = t
        parts.append(random.choice([f"{t}초", f"{t}s", f"노광 {t}초", f"노출 {t}초", f"{t}초 노광"]))
    if "power_mw" not in hidden and pick(0.6):
        p = random.choice([2, 3, 3.5, 4, 5, 8, 10, 12]); g["power_mw"] = p
        if v2 and pick(0.3):  # v2: 설정값과 측정값이 함께 나오면 측정값이 정답
            ps = random.choice([x for x in [3, 4, 5, 6, 8, 10] if x != p])
            parts.append(random.choice([f"출력 설정 {ps}mW인데 측정 {p}mW", f"{ps}mW 설정, 실측 {p}mW"]))
        else:
            parts.append(random.choice([f"{p}mW", f"{p} mW", f"출력 {p}mW"]))
    if "beam_ratio" not in hidden and pick(0.55):
        r = random.choice(["1:1", "1:1", "1:2", "1:3", "2:1"]); g["beam_ratio"] = r
        parts.append(random.choice([f"R:O {r}", r, f"빔비 {r}"]))
    if "angle_deg" not in hidden and pick(0.45):
        a, o = random.choice([(45, 0), (40, 0), (50, 0), (30, 10)]); g["angle_deg"] = f"기준파 {a} / 물체파 {o}"
        parts.append(random.choice([f"{a}/{o}", f"{a}/{o}도", f"기준파 {a} 물체파 {o}"]))
    if pick(0.4):
        t = random.choice([18, 20, 22, 23, 24, 26]); g["temperature_c"] = t
        parts.append(random.choice([f"온도 {t}", f"{t}도", f"실온 {t}도"]))
    if pick(0.45):
        h = random.choice([35, 40, 45, 50, 55, 62, 68, 72]); g["humidity_pct"] = h
        parts.append(random.choice([f"습도 {h}", f"습도 {h}%"]))
    if pick(0.5):
        pp = random.choice([("UV경화 2분", "UV 경화 2분"), ("UV 2분", "UV 경화 2분"), ("UV경화 5분", "UV 경화 5분"),
                            ("경화 안함", "UV 경화 안 함"), ("베이킹 10분", "베이킹 10분")])
        parts.append(pp[0]); g["post_process"] = pp[1]
    if ref_used:
        parts.insert(random.randint(0, len(parts)), random.choice(REFS))
    if v2 and pick(0.35):  # v2: 실험 조건이 아닌 숫자(대기 시간, 제습 시간 등)는 어떤 항목에도 넣지 않는다
        n = random.choice([5, 10, 15, 20, 30]); h = random.choice([1, 2, 3, 4])
        parts.append(random.choice([f"테이블 띄우고 {n}분 대기", f"에어컨 끄고 {n}분 기다림", f"제습기 {h}시간 돌림",
                                    f"정렬에 {n}분 걸림", f"{random.randint(2, 5)}번째 시도", "재생시 회절각 바뀜"]))
    random.shuffle(parts)
    # 결과와 판정
    tail = []
    if pick(0.9):
        de = random.choice([3, 5, 12, 18, 25, 31, 39, 44, 48, 52, 58, 63, 66, 69, 70, 72, 75, 80]); g["efficiency_pct"] = de
        if v2 and pick(0.15):  # v2: 처음 값과 재측정 값이 있으면 마지막(재측정) 값이 정답
            first = de + random.choice([8, 12, 16])
            tail.append(random.choice([f"DE {first}% 나왔는데 다음날 재측정하니 {de}%", f"처음 {first}%, 재측정 {de}%"]))
        else:
            tail.append(random.choice([f"DE {de}%", f"효율 {de}%", f"{de}% 나옴", f"DE {de}"]))
        if de < 15:
            g["outcome"] = "실패"; tail.append(random.choice(["실패", "망함", "줄무늬 다 뭉개짐"]))
        elif de < 65:
            g["outcome"] = "부분 성공"; tail.append(random.choice(["애매", "아쉬움", "좀 낮음", ""]))
        else:
            g["outcome"] = "성공"; tail.append(random.choice(["굿", "잘 나옴", "이 조건 기억", ""]))
    else:
        g["outcome"] = "미정"; tail.append(random.choice(["측정은 내일", "결과 아직", "측정 못함"]))
    if v2 and g["exposure_time_s"] and pick(0.2):  # v2: 다른 노출 시간을 언급하는 비교 문장은 정답을 바꾸지 않는다
        other = random.choice([x for x in [10, 15, 20, 25, 30] if x != g["exposure_time_s"]])
        tail.append(random.choice([f"{other}초가 맞는듯", f"{other}초보다 나은지 모르겠음"]))
    if v2 and g["outcome"] == "성공" and pick(0.3):  # v2: 중립적인 부정어가 있어도 효율 기준으로 판정
        tail.append(random.choice(["2분이랑 차이없음", "전보다 조금 떨어짐", "재생 각도는 바뀜"]))
    if V3 and pick(0.75):
        free_narrative(g, tail)
    elif not V3 and pick(0.55):  # 판단과 교훈
        de = g["efficiency_pct"]
        if de is not None and de < 15:
            c, n = random.choice([("진동 의심", "테이블 안정화 후 재시도"), ("빔 정렬 틀어짐", "정렬 다시 하고 재시도")])
        elif de is not None and de < 65 and g["exposure_time_s"] and g["exposure_time_s"] <= 12:
            c, n = "노출 부족 추정", "노출 시간 늘리기"
        elif de is not None and de < 65 and g["exposure_time_s"] and g["exposure_time_s"] >= 40:
            c, n = "과노출 추정", "노출 시간 줄이기"
        elif de is not None and de < 65 and g["humidity_pct"] and g["humidity_pct"] > 60:
            c, n = "습도 높아서 그런듯", "습도 낮추고 재시도"
        elif de is not None and de >= 65:
            c, n = "조건 적절", "이 조건 유지"
        else:
            c, n = None, None
        if c:
            g["cause"], g["next_action"] = c, n
            tail.append(random.choice([f"{c}. {n}", f"{c} -> {n}", f"원인: {c}, 다음엔 {n}"]))
    sep = random.choice([". ", ", ", " "])
    memo = (head + " " if head else "") + sep.join(x for x in parts if x) + ". " + " ".join(x for x in tail if x)
    g["missing_questions"] = [QUESTION[k] for k in REQUIRED if g[k] is None]
    return {"id": f"S{idx:04d}", "file_year": f"{year}년", "author": author, "memo": memo.strip(), "gold": g}


def multi_wavelength_sample(idx: int):
    """v2: 여러 파장을 한 메모에 기록하면 파장·노출·효율은 하나로 정할 수 없으므로 null (Step 2 정답 기준과 같음)."""
    year = random.choice([2023, 2024, 2025]); author = random.choice(NAMES); m, d = random.randint(1, 12), random.randint(1, 28)
    wls = random.sample([633, 532, 473, 457, 520], k=random.choice([2, 3]))
    ts = [random.choice([8, 10, 14, 20, 35]) for _ in wls]; des = [random.choice([22, 35, 46, 48, 51, 60]) for _ in wls]
    good = min(des) >= 40
    memo = (f"{m}/{d} {len(wls)}파장 순차기록 " + "→".join(map(str, wls)) + ". 노출 " + "/".join(f"{t}s" for t in ts) +
            ". DE " + "/".join(map(str, des)) + "%. " + ("균형 맞음" if good else "마지막 파장이 낮음"))
    g = {k: None for k in ["date", "experimenter", "experiment", "laser", "wavelength_nm", "material", "material_lot",
                           "exposure_time_s", "power_mw", "beam_ratio", "angle_deg", "temperature_c", "humidity_pct",
                           "post_process", "efficiency_pct", "outcome", "cause", "next_action"]}
    g.update(date=f"{year}-{m:02d}-{d:02d}", experimenter=author, experiment=f"{len(wls)}파장 순차 기록",
             laser="/".join(map(str, wls)) + " nm", outcome="성공" if good else "부분 성공")
    g["missing_questions"] = [QUESTION[k] for k in REQUIRED if g[k] is None]
    return {"id": f"S{idx:04d}", "file_year": f"{year}년", "author": author, "memo": memo, "gold": g}


def main():
    import sys
    global V3
    V3 = "--v3" in sys.argv  # v3 = v2 유형 + 자유 문장 서술
    v2 = "--v2" in sys.argv or V3
    random.seed(2028 if V3 else 2027 if v2 else 2026)
    suffix = "_v3" if V3 else "_v2" if v2 else ""
    for name, n, start in [("train", 1000, 0), ("dev", 100, 1000)]:
        with open(ROOT / f"{name}{suffix}.jsonl", "w", encoding="utf-8") as f:
            for i in range(start, start + n):
                f.write(json.dumps(make_sample(i, v2), ensure_ascii=False) + "\n")
    print("ok", suffix or "v1")


if __name__ == "__main__":
    main()
