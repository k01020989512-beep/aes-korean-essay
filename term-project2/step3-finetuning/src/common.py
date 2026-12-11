"""Step 3 공통: 경로, 프롬프트, 메시지 구성, JSON 파싱."""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
STEP2 = next((p for p in (ROOT.parent / "step2", ROOT.parent / "step2-prototype") if p.exists()), ROOT.parent / "step2")  # 로컬 폴더명 / 저장소 폴더명
sys.path.insert(0, str(STEP2 / "src"))  # Step 2의 분야 팩·채점 함수를 그대로 쓴다

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_DIR = ROOT / "outputs" / "lora_qwen3b"
KEYS = ["date", "experimenter", "experiment", "laser", "wavelength_nm", "material", "material_lot", "exposure_time_s",
        "power_mw", "beam_ratio", "angle_deg", "temperature_c", "humidity_pct", "post_process", "efficiency_pct",
        "outcome", "cause", "next_action", "missing_questions"]

# 파인튜닝 모델용 짧은 지시문: 항목 정의는 학습으로 익힌다
SHORT_SYSTEM = ("실험 메모를 연구노트 JSON으로 정리한다. 메모에 적힌 값만 쓰고, 적히지 않은 항목은 null로 둔다. "
                "'같은조건'처럼 값을 가리키기만 하면 null. 빠진 필수 항목은 missing_questions에 질문으로 쓴다.")


def user_msg(memo: str, file_year: str, author: str) -> str:
    return f"기록 파일 날짜: {file_year}\n기록자: {author}\n\n메모:\n{memo}"


def target_json(g: dict) -> str:
    return json.dumps({k: g.get(k) for k in KEYS}, ensure_ascii=False)


def parse_json(text: str):
    """모델 출력에서 첫 JSON 객체를 꺼낸다. 실패하면 None."""
    text = re.sub(r"```(?:json)?", "", text)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]
