"""독립 평가 세트 2: 생성기 규칙과 무관하게 손으로 쓴, 문체가 다른 메모 12건 (가상 기록자 '최유진', 2025년).
영어 약어 혼용, 문장형, 슬래시 나열, 참조 표현 등. 정답은 '메모에 적힌 값만' 기준.

python data/build_test2.py -> data/test2.jsonl
"""
import json, pathlib

ROOT = pathlib.Path(__file__).parent
REQ = ["date", "experimenter", "experiment", "laser", "wavelength_nm", "material", "exposure_time_s", "outcome"]
Q = {"date": "실험 날짜가 언제인가요?", "experiment": "어떤 실험이었나요?", "laser": "어떤 레이저를 사용했나요?",
     "wavelength_nm": "기록 파장은 몇 nm였나요?", "material": "기록 매질은 무엇이었나요?",
     "exposure_time_s": "노출 시간은 몇 초였나요?", "outcome": "결과는 어땠나요?", "experimenter": "실험자는 누구인가요?"}
BLANK = dict(experiment=None, laser=None, wavelength_nm=None, material=None, material_lot=None, exposure_time_s=None,
             power_mw=None, beam_ratio=None, angle_deg=None, temperature_c=None, humidity_pct=None, post_process=None,
             efficiency_pct=None, outcome="미정", cause=None, next_action=None)

ITEMS = [
 ("Mar 4 — 반사형 HOE 기록함. laser 532, exp 15s, P=4mW, R/O=1:1. RH 48%, 22C. UV cure 2min. DE=67%. ok",
  dict(date="2025-03-04", experiment="반사형 HOE 기록", laser="532 nm", wavelength_nm=532, exposure_time_s=15, power_mw=4,
       beam_ratio="1:1", humidity_pct=48, temperature_c=22, post_process="UV 경화 2분", efficiency_pct=67, outcome="성공")),
 ("3/6 오늘은 633으로 해봤는데 노출을 15초밖에 안 줘서 그런지 효율이 21%밖에 안 나왔다. 다음엔 시간 두 배로.",
  dict(date="2025-03-06", laser="633 nm", wavelength_nm=633, exposure_time_s=15, efficiency_pct=21, outcome="부분 성공",
       cause="노출 부족", next_action="노출 시간 두 배로 늘리기")),
 ("3/7 어제 세팅 그대로, 노출만 30초. DE 54%.",
  dict(date="2025-03-07", exposure_time_s=30, efficiency_pct=54, outcome="부분 성공")),
 ("3/10 PP film (opened ~5 months ago) 사용. 473 DPSS 10s 3mW. DE 38. 필름 탓인듯",
  dict(date="2025-03-10", material="포토폴리머 필름", material_lot="개봉 5개월 된 필름", laser="473 nm DPSS", wavelength_nm=473,
       exposure_time_s=10, power_mw=3, efficiency_pct=38, outcome="부분 성공", cause="필름 노화 추정")),
 ("3/12 테이블 띄우자마자 찍어서 실패. 줄무늬 없음. DE 2%.",
  dict(date="2025-03-12", efficiency_pct=2, outcome="실패", cause="테이블 띄운 직후 기록")),
 ("3/13 520 다이오드 처음 써봄. 출력 측정해보니 6.2mW. 20초. 45/0. 습도 52. DE 59%",
  dict(date="2025-03-13", laser="520 nm 다이오드", wavelength_nm=520, power_mw=6.2, exposure_time_s=20,
       angle_deg="기준파 45 / 물체파 0", humidity_pct=52, efficiency_pct=59, outcome="부분 성공")),
 ("3/17 은염 건판 사용. 532, 8초. 현상 3분. DE 44%.",
  dict(date="2025-03-17", material="은염 건판", laser="532 nm", wavelength_nm=532, exposure_time_s=8, post_process="현상 3분",
       efficiency_pct=44, outcome="부분 성공")),
 ("3/18 기준조건으로 재현 시도, 습도만 65%로 높았음. DE 47%. 습도 영향 확인 필요",
  dict(date="2025-03-18", humidity_pct=65, efficiency_pct=47, outcome="부분 성공", cause="습도 높음", next_action="습도 영향 확인")),
 ("3/19 투과형으로 바꿈. 532 / 25초 / 5mW / 빔비 2:1 / 각도 30/10. UV경화 생략. DE 71%",
  dict(date="2025-03-19", experiment="투과형 HOE 기록", laser="532 nm", wavelength_nm=532, exposure_time_s=25, power_mw=5,
       beam_ratio="2:1", angle_deg="기준파 30 / 물체파 10", post_process="UV 경화 안 함", efficiency_pct=71, outcome="성공")),
 ("3/20 실온 19도, 히터 고장. 633 HeNe 45s 10mW 1:1. 효율 52%",
  dict(date="2025-03-20", temperature_c=19, laser="633 nm HeNe", wavelength_nm=633, exposure_time_s=45, power_mw=10,
       beam_ratio="1:1", efficiency_pct=52, outcome="부분 성공")),
 ("3/24 DCG 건판으로 457nm 기록. 노광 60초, 베이킹 15분. 측정 아직",
  dict(date="2025-03-24", material="DCG", laser="457 nm", wavelength_nm=457, exposure_time_s=60, post_process="베이킹 15분",
       outcome="미정")),
 ("3/25 같은 조건 반복 (3번째). 이번엔 78% 최고기록!! 에어컨 끄고 10분 대기한게 효과있는듯",
  dict(date="2025-03-25", efficiency_pct=78, outcome="성공", cause="에어컨 끄고 10분 대기")),
]


def main():
    with open(ROOT / "test2.jsonl", "w", encoding="utf-8") as f:
        for k, (memo, g) in enumerate(ITEMS):
            gold = {"experimenter": "최유진", **BLANK, **g}
            gold["missing_questions"] = [Q[x] for x in REQ if gold.get(x) is None]
            f.write(json.dumps({"id": f"T{k + 1:02d}", "file_year": "2025년", "author": "최유진", "memo": memo, "gold": gold},
                               ensure_ascii=False) + "\n")
    print(len(ITEMS), "items")


if __name__ == "__main__":
    main()
