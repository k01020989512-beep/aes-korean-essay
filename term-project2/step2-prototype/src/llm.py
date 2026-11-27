"""LLM 호출 공통 모듈.

기본값은 로컬 오픈소스 모델(Ollama + Qwen2.5 7B)이라 비용이 들지 않고, 연구실 데이터가 PC 밖으로 나가지 않는다.
- LLM_BACKEND=ollama (기본) : http://127.0.0.1:11434, 모델 OLLAMA_MODEL (기본 qwen2.5:7b)
- LLM_BACKEND=claude        : Claude API (ANTHROPIC_API_KEY 필요, 모델 CLAUDE_MODEL)
두 경우 모두 JSON schema로 출력 형식을 고정한다. 설정은 환경변수나 프로젝트 루트의 .env 파일로 한다.
"""
import json, os, pathlib, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "usage.jsonl"


def _load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


_load_env()
BACKEND = os.environ.get("LLM_BACKEND", "ollama")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b") if BACKEND == "ollama" else os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")


def _log(**kw):
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")


def _ollama(system, user, schema, max_tokens, num_ctx, tag, temperature=0.0, seed=None):
    body = {"model": MODEL, "stream": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx,
                        **({"seed": seed} if seed is not None else {})}}
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read().decode("utf-8"))
    _log(tag=tag, model=MODEL, input=out.get("prompt_eval_count"), output=out.get("eval_count"),
         sec=round(time.time() - t0, 1), done=out.get("done_reason"))
    if out.get("done_reason") == "length":
        raise RuntimeError("출력 길이 제한에 도달해 응답이 잘림")
    return json.loads(out["message"]["content"])


def _claude(system, user, schema, effort, max_tokens, tag):
    import anthropic
    client = anthropic.Anthropic()
    # Haiku는 서버 측 대체 모델(fallbacks)을 지원하지 않으므로 Opus/Sonnet에서만 켠다
    fb = {} if "haiku" in MODEL else {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    resp = client.beta.messages.create(
        model=MODEL, max_tokens=max_tokens, **fb, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    _log(tag=tag, model=resp.model, input=resp.usage.input_tokens, output=resp.usage.output_tokens, done=resp.stop_reason)
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"요청 거절됨: {resp.stop_details}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("max_tokens 도달로 응답이 잘림")
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def call_json(system: str, user: str, schema: dict, effort: str = "medium", max_tokens: int = 4096,
              num_ctx: int = 8192, tag: str = "", temperature: float = 0.0, seed: int | None = None):
    """system/user 프롬프트를 보내고 schema에 맞는 JSON(dict)을 돌려준다."""
    if BACKEND == "ollama":
        return _ollama(system, user, schema, max_tokens, num_ctx, tag, temperature, seed)
    return _claude(system, user, schema, effort, max_tokens, tag)


def nullable(t: str) -> dict:
    return {"type": [t, "null"]}
