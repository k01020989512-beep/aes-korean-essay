"""독립 평가 세트 3: v3 학습 전에 작성해 고정한 메모 16건 (가상 기록자 '한도윤', 2026년).
v1/v2 모델이 원인·다음 할 일(서술 항목)을 비워 두는 문제를 확인하려고, 자유 문장으로 적힌 원인·교훈을 많이 넣었다.
서술이 없는 메모도 섞어 원인을 지어내는지도 본다. 정답은 '메모에 적힌 값만' 기준.

python data/build_test3.py -> data/test3.jsonl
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
 ("1/8 532 12초 4mW 1:1. DE 33%. 레이저 켜고 바로 찍었더니 출력이 계속 흔들렸음. 앞으로는 30분 워밍업하고 기록할 것",
  dict(date="2026-01-08", laser="532 nm", wavelength_nm=532, exposure_time_s=12, power_mw=4, beam_ratio="1:1",
       efficiency_pct=33, outcome="부분 성공", cause="레이저 워밍업 없이 기록해 출력이 흔들림",
       next_action="30분 워밍업 후 기록")),
 ("1/9 워밍업 30분 하고 같은조건. DE 61%",
  dict(date="2026-01-09", efficiency_pct=61, outcome="부분 성공")),
 ("1/12 포토폴리머 필름 새로 뜯음. 633 HeNe 40초. 효율 66%. 633은 확실히 시간이 오래 걸린다, 532 기준의 3배쯤 잡아야 할 듯",
  dict(date="2026-01-12", material="포토폴리머 필름", material_lot="새 필름", laser="633 nm HeNe", wavelength_nm=633,
       exposure_time_s=40, efficiency_pct=66, outcome="성공", cause="633 nm는 감도가 낮아 노출이 오래 필요",
       next_action="633 nm는 532 nm 기준의 3배 노출")),
 ("1/13 473 DPSS 10s 3mW. 결과 아직 안 봄",
  dict(date="2026-01-13", laser="473 nm DPSS", wavelength_nm=473, exposure_time_s=10, power_mw=3, outcome="미정")),
 ("1/15 532, 20초. DE 9%. 홀더 나사가 풀려 있었다. 기록 전에 홀더 고정 꼭 확인",
  dict(date="2026-01-15", laser="532 nm", wavelength_nm=532, exposure_time_s=20, efficiency_pct=9, outcome="실패",
       cause="홀더 나사가 풀려 있음", next_action="기록 전 홀더 고정 확인")),
 ("1/16 반사형 HOE. 532 20s 5mW, 빔비 1:2, 45/0도, 습도 41 온도 22. UV 3분. DE 74%",
  dict(date="2026-01-16", experiment="반사형 HOE 기록", laser="532 nm", wavelength_nm=532, exposure_time_s=20, power_mw=5,
       beam_ratio="1:2", angle_deg="기준파 45 / 물체파 0", humidity_pct=41, temperature_c=22, post_process="UV 경화 3분",
       efficiency_pct=74, outcome="성공")),
 ("1/19 습도가 58까지 올라감. 532 20초. 효율 48%로 뚝 떨어짐. 아무래도 습도 때문인 것 같으니 제습기 먼저 돌리고 50 아래에서 하자",
  dict(date="2026-01-19", humidity_pct=58, laser="532 nm", wavelength_nm=532, exposure_time_s=20, efficiency_pct=48,
       outcome="부분 성공", cause="습도 상승", next_action="제습기로 습도 50 아래로 낮춘 뒤 기록")),
 ("1/20 은염 건판 532 6초. 현상 4분. DE 52%. 현상액이 오래돼서 그런지 색이 탁함. 현상액 새로 만들어서 다시",
  dict(date="2026-01-20", material="은염 건판", laser="532 nm", wavelength_nm=532, exposure_time_s=6, post_process="현상 4분",
       efficiency_pct=52, outcome="부분 성공", cause="현상액이 오래됨", next_action="현상액 새로 만들어 재시도")),
 ("1/21 새 현상액으로 어제랑 동일하게. DE 70%. 현상액 교체 주기 2주로 정함",
  dict(date="2026-01-21", efficiency_pct=70, outcome="성공", cause="현상액 교체", next_action="현상액 2주마다 교체")),
 ("1/22 520 다이오드 25초 6mW. 테이블 띄우고 5분 기다림. DE 63%",
  dict(date="2026-01-22", laser="520 nm 다이오드", wavelength_nm=520, exposure_time_s=25, power_mw=6, efficiency_pct=63,
       outcome="부분 성공")),
 ("1/26 개봉 4개월 된 필름 남은 거 소진용. 532 20초. DE 41%. 오래된 필름은 테스트용으로만 쓰는 게 낫겠다",
  dict(date="2026-01-26", material="필름", material_lot="개봉 4개월 된 필름", laser="532 nm", wavelength_nm=532,
       exposure_time_s=20, efficiency_pct=41, outcome="부분 성공", cause="오래된 필름",
       next_action="오래된 필름은 테스트용으로만 사용")),
 ("1/27 빔 경로 다시 정렬함. 물체파 쪽 미러 각도가 틀어져 있었음. 정렬 후 532 20s DE 68%",
  dict(date="2026-01-27", laser="532 nm", wavelength_nm=532, exposure_time_s=20, efficiency_pct=68, outcome="성공",
       cause="물체파 미러 각도 틀어짐을 재정렬")),
 ("1/28 투과형 HOE. 532 / 15s / 4mW / 30-10도. DE 57%",
  dict(date="2026-01-28", experiment="투과형 HOE 기록", laser="532 nm", wavelength_nm=532, exposure_time_s=15, power_mw=4,
       angle_deg="기준파 30 / 물체파 10", efficiency_pct=57, outcome="부분 성공")),
 ("1/29 투과형 같은 세팅에 노출만 25초로. DE 69%. 투과형은 반사형보다 노출 좀 더 줘야 함",
  dict(date="2026-01-29", experiment="투과형 HOE 기록", exposure_time_s=25, efficiency_pct=69, outcome="성공",
       cause="노출 증가", next_action="투과형은 반사형보다 노출을 더 길게")),
 ("2/2 DCG 457nm 50초 베이킹 10분. DE 4%. 베이킹 온도를 너무 높게 잡은 듯, 다음엔 온도 낮춰서",
  dict(date="2026-02-02", material="DCG", laser="457 nm", wavelength_nm=457, exposure_time_s=50, post_process="베이킹 10분",
       efficiency_pct=4, outcome="실패", cause="베이킹 온도가 너무 높음", next_action="베이킹 온도 낮추기")),
 ("2/3 532 20초 5mW 1:1 습도 45. DE 72%. 특이사항 없음",
  dict(date="2026-02-03", laser="532 nm", wavelength_nm=532, exposure_time_s=20, power_mw=5, beam_ratio="1:1",
       humidity_pct=45, efficiency_pct=72, outcome="성공")),
]


def main():
    with open(ROOT / "test3.jsonl", "w", encoding="utf-8") as f:
        for k, (memo, g) in enumerate(ITEMS):
            gold = {"experimenter": "한도윤", **BLANK, **g}
            gold["missing_questions"] = [Q[x] for x in REQ if gold.get(x) is None]
            f.write(json.dumps({"id": f"U{k + 1:02d}", "file_year": "2026년", "author": "한도윤", "memo": memo, "gold": gold},
                               ensure_ascii=False) + "\n")
    print(len(ITEMS), "items")


if __name__ == "__main__":
    main()
