"""근거 충실도 평가: LLM 단독 vs RAG 답변을 문장 단위로, 생성 모델과 다른 계열(Claude)이 판정한다.

계획서 §6 "근거 충실도·환각: 같은 모델로 LLM 단독과 RAG를 비교, 문장 단위로 문헌이 지지하는지 판정
(심판은 다른 계열 모델), 사람이 50문장 표본 검수"를 수행한다.

판정 기준 문헌: 두 모드 모두 **같은 질문에서 RAG가 검색한 청크 5개**를 기준으로 판정한다.
  - RAG 답변: 생성 때 본 자료와 같은 자료로 판정 → "자료에 없는 말을 했는가"
  - LLM 단독 답변: 자료를 보지 않고 답했지만, 코퍼스(검색 상위 5개)가 그 문장을 뒷받침하는지 같은 기준으로 판정
    → RAG가 구조적으로 유리하다. LLM 단독의 '근거 없음'은 '틀림'이 아니라 '이 자료로 확인되지 않음'이다.
  - RAG가 보류한 질문은 기준 자료가 없어 판정하지 않는다. 그 질문의 LLM 단독 답변은 개수만 따로 보고한다.
  - 심판에게 보내는 문장에서는 인용 표기([1])를 지운다 (심판이 인용 번호를 따라 쓰지 않게). 인용 정확도는 원문에서 계산한다.

서버 노트북(colab_backend.ipynb)과 같은 세션에서 gen을 돌릴 때: `!python`은 새 프로세스라 인덱스를 또 올리므로 쓰지 말고,
  셀에서 `from scripts import eval_faithfulness as ef; ef.cmd_gen(args, generate=generate, search=search)`를 호출한다
  (args.reuse_loaded=True). 이미 올라간 search·generate를 그대로 쓴다. 서버와 같은 Gemini 키·한도를 공유한다.

단계 (gen은 검색 인덱스가 있는 Colab, judge 이후는 어디서나):
    # 1) 답변 생성 (Gemini + 검색). 질문당 RAG 1회 + LLM 단독 1회
    python scripts/eval_faithfulness.py gen --data-dir /content/data \\
        --bm25-cache /content/drive/MyDrive/AH-PoC/bm25_index --out-dir /content/drive/MyDrive/AH-PoC/faith
    # 2) 문장 판정 (Claude). 호출 수·예상 비용만 먼저 보려면 --dry-run
    python scripts/eval_faithfulness.py judge --out-dir <같은 폴더> --dry-run
    python scripts/eval_faithfulness.py judge --out-dir <같은 폴더>
    # 3) 집계 + 사람 검수용 50문장 (human_review.csv: 심판 판정 없음, judge_key.csv: 심판 판정)
    python scripts/eval_faithfulness.py report --out-dir <같은 폴더>
    # 4) human_review.csv의 human 열을 채운 뒤(엑셀이면 'CSV UTF-8'로 저장) 심판-사람 일치도
    python scripts/eval_faithfulness.py agree --out-dir <같은 폴더>

질문: 기본은 eval/stability_set.json 의 기준 질문(합성 구어체 증상 40개) 중 --n개(기본 30, seed 0).
      --questions 로 {"qid", "question"} 줄의 jsonl을 넘길 수 있다.
      ※ 질문·답변·자료는 Gemini와 Anthropic API로 전송된다. 실제 사용자 입력은 넣지 말고 합성 질문만 쓸 것.
      ※ --n 을 바꾸면 표본이 앞선 실행의 부분집합이라는 보장이 없다. n을 바꿔 다시 돌릴 때는 새 --out-dir을 쓸 것.
API 키: GEMINI_API_KEY(gen), ANTHROPIC_API_KEY(judge). 환경변수 또는 저장소 루트 .env. 키는 출력·저장하지 않는다.
      Anthropic 키가 특정 워크스페이스에 묶여 있지 않으면 ANTHROPIC_WORKSPACE_ID(wrkspc_...)도 설정할 것
      (없으면 첫 호출이 400 "not scoped to a workspace"로 중단된다).
심판 모델: --model > 환경변수/.env 의 CLAUDE_JUDGE_MODEL > claude-sonnet-5-5.
  Sonnet 5.5는 temperature 등을 받지 않고(400) adaptive thinking이 기본이며 thinking 토큰이 max_tokens에 포함된다.
  그래서 temperature를 보내지 않고 max_tokens를 넉넉히 둔다. 심판 출력은 결정적이지 않다.
재개: 각 단계는 출력 파일에 이미 있는 항목을 다시 호출하지 않는다. 판정 파일은 심판 모델·effort마다 따로 둔다.
      심판이 거부(refusal)한 건은 기록만 하고 다시 호출하지 않는다 (보고서에 따로 센다).
출력(--out-dir, 기본 eval/out/faith — .gitignore 대상):
  answers.jsonl, judgments_<모델>_<effort>.jsonl, report_<모델>_<effort>.md, human_review.csv, judge_key.csv
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_JUDGE = "claude-sonnet-5-5"
DEFAULT_EFFORT = "high"  # Sonnet 5.5 API 기본값과 같음
MAX_TOKENS = 16000  # thinking + JSON. 4000이면 thinking에 잘릴 수 있다
TIMEOUT = 300
PRICE = {"in": 2.0, "out": 10.0}  # Sonnet 5.5, USD / 1M 토큰 (2026-12-07 공식 문서). 다른 모델이면 --price-in/--price-out
LABELS = ("supported", "partial", "unsupported", "contradicted", "no_claim")
LABEL_KO = {
    "supported": "지지됨",
    "partial": "일부 지지",
    "unsupported": "근거 없음",
    "contradicted": "자료와 모순",
    "no_claim": "주장 없음",
}
CHUNK_CHARS = 1500  # generate._format_chunks 와 같은 길이 (생성 모델이 본 자료와 같게)
REVIEW_N = 50

ANSWERS = "answers.jsonl"
REVIEW = "human_review.csv"
JUDGE_KEY = "judge_key.csv"


def _tag(model, effort):
    return f"{re.sub(r'[^A-Za-z0-9._-]', '_', model)}_{effort}"


def judgments_file(model, effort=DEFAULT_EFFORT):
    """심판 모델·effort마다 따로 둔다 (설정을 바꿔 다시 돌려도 섞이지 않게)."""
    return f"judgments_{_tag(model, effort)}.jsonl"


def report_file(model, effort=DEFAULT_EFFORT):
    return f"report_{_tag(model, effort)}.md"


class Stop(Exception):
    """재시도해도 소용없는 오류: 실행을 멈춘다."""


# ---------------------------------------------------------------------------
# 공통
# ---------------------------------------------------------------------------
def _env():
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv(path):
    """엑셀이 CP949로 저장한 경우도 읽는다."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"{path}를 읽지 못했습니다. 엑셀에서 'CSV UTF-8'로 다시 저장하세요.")


def load_questions(path=None, n=30, seed=0):
    if path:
        rows = read_jsonl(path)
        qs = [{"qid": str(r.get("qid", i)), "question": r["question"]} for i, r in enumerate(rows)]
    else:
        with open(ROOT / "eval" / "stability_set.json", encoding="utf-8") as f:
            groups = json.load(f)["groups"]
        qs = [{"qid": f"stab{g['gid']}", "question": g["base"]} for g in groups]
    if n and n < len(qs):
        qs = random.Random(seed).sample(qs, n)
    return qs


_CITE = r"\[[\d,\s]+\]"


def split_sentences(text):
    """답변을 판정 단위 문장으로 나눈다. 마크다운 목록 기호·굵게 표시는 지우고, 인용 번호는 앞 문장에 붙인다."""
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
        line = line.replace("**", "").strip()
        if not line or re.fullmatch(r"#+.*", line):
            continue
        # 문장 끝(. ! ?) 뒤에 붙은 인용 번호까지 한 문장으로 묶는다: "A입니다. [1] B입니다." → 2문장
        parts = re.findall(rf"\S.*?(?:[.!?。](?:\s*{_CITE})*(?=\s|$)|$)", line)
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if out and re.fullmatch(rf"(?:{_CITE}\s*)+[.]?", p):  # 인용 번호만 떨어져 나온 조각
                out[-1] += " " + p
            else:
                out.append(p)
    return [s for s in out if re.search(r"[가-힣A-Za-z]", s)]


def strip_citations(sentence):
    return re.sub(r"\s+([.!?])", r"\1", re.sub(rf"\s*{_CITE}", "", sentence)).strip()


def cited_ids(sentence):
    return sorted({int(x) for grp in re.findall(r"\[([\d,\s]+)\]", sentence) for x in re.findall(r"\d+", grp)})


def numbers_missing(sentence, sources_text):
    """문장의 숫자(인용 번호 제외) 중 자료에 없는 것. 119 같은 전화번호·단위 표기 차이도 세는 보조 지표다."""
    pat = r"(?<![\d.,])\d+(?:[.,]\d+)?(?![\d])"
    nums = set(re.findall(pat, re.sub(_CITE, " ", sentence)))
    have = set(re.findall(pat, sources_text))  # 부분 문자열이 아니라 숫자 단위로 비교 ("3"이 "38"에 맞지 않게)
    return sorted(nums - have)


def format_sources(sources):
    return "\n\n".join(
        f"[{s['num']}] (출처: {s.get('src', '')})\n{(s.get('text') or '')[:CHUNK_CHARS]}" for s in sources
    )


# ---------------------------------------------------------------------------
# 1) gen: Gemini로 RAG / LLM 단독 답변
# ---------------------------------------------------------------------------
def cmd_gen(args, generate=None, search=None):
    _env()
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY가 없습니다.")
    if generate is None:
        import generate
    if search is None:
        import search

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, ANSWERS)
    done = {(r["qid"], r["mode"]) for r in read_jsonl(out) if not r.get("error")}
    qs = load_questions(args.questions, args.n, args.seed)

    if getattr(args, "reuse_loaded", False):
        # 서버 노트북(colab_backend.ipynb)처럼 같은 프로세스에 search·generate가 이미 올라가 있으면 다시 올리지 않는다
        # (검색 인덱스 약 6GB를 한 번 더 올리면 RAM 초과)
        if getattr(search, "_index", None) is None or getattr(generate, "_client", None) is None:
            sys.exit("--reuse-loaded: search.load()와 init()(generate.setup)이 먼저 실행돼 있어야 합니다.")
        if getattr(generate, "_search_kind", None) != "real":
            sys.exit("generate가 가짜 검색을 쓰고 있습니다. 서버 노트북의 init() 셀을 다시 실행하세요.")
    else:
        if not args.data_dir:
            sys.exit("--data-dir가 필요합니다 (이미 올라가 있는 search를 쓰려면 --reuse-loaded).")
        search.load(args.data_dir, bm25_cache=args.bm25_cache)
        generate.setup(search_fn=search.search)

    stop = None
    for i, q in enumerate(qs, 1):
        for mode in ("rag", "llm"):
            if (q["qid"], mode) in done:
                continue
            row = {"qid": q["qid"], "question": q["question"], "mode": mode, "model": generate.MODEL}
            try:
                r = generate.answer(q["question"], mode=mode)
                row.update(
                    answer=r["answer"],
                    insufficient=r["insufficient"],
                    reason=r["reason"],
                    top_score=r["top_score"],
                    sources=[
                        {"num": s["num"], "src": s.get("src"), "c_id": s.get("c_id"),
                         "cited": s.get("cited", False), "text": (s.get("text") or "")[:CHUNK_CHARS]}
                        for s in r["sources"]
                    ],
                )
            except Exception as e:  # 오류 행은 다음 실행에서 다시 시도한다
                row["error"] = generate._err_label(e)
                kind = generate._quota_kind(e)
                if kind in ("day", "credit"):  # generate._call이 재시도 없이 올린 오류 → 남은 질문도 모두 실패
                    stop = "Gemini 하루 한도 소진" if kind == "day" else "Gemini 선결제 잔액 소진"
            append_jsonl(out, row)
            if stop:
                break
            time.sleep(args.sleep)
        print(f"[{i}/{len(qs)}] {q['qid']}", flush=True)
        if stop:
            print(f"※ {stop}로 중단합니다. 해결 후 같은 인자로 다시 실행하면 이어서 합니다.")
            sys.exit(4)
    print(f"저장: {out}")


# ---------------------------------------------------------------------------
# 2) judge: Claude가 문장마다 판정
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = """You are a strict fact-checking judge for a Korean medical-information chatbot evaluation.
You receive numbered source passages (Korean or English) and a list of numbered sentences from one answer.
For EACH sentence decide whether the SOURCES support its factual medical content. Use only the sources, not your own medical knowledge.

Labels:
- supported: every factual claim in the sentence is stated in or directly entailed by the sources (paraphrase and translation are fine).
- partial: some claims are supported, at least one is not.
- unsupported: the main claim is not found in the sources (even if it is true in general).
- contradicted: the sources say something incompatible with the sentence.
- no_claim: no checkable medical claim (greeting, generic advice to see a doctor or call 119, disclaimer, "자료에서 확인할 수 없습니다").

Also list, per sentence, numbers, doses, drug names or disease names that appear in the sentence but NOT in the sources ("unsupported_terms"),
and the source numbers that support it ("support_ids", empty if none).

Return ONLY JSON: {"sentences": [{"i": <int>, "label": "<label>", "support_ids": [<int>], "unsupported_terms": ["..."], "note": "<short reason in Korean>"}]}
Include every sentence exactly once, in order."""


def judge_prompt(question, sources, sentences):
    """sentences는 인용 표기를 지운 문장이어야 한다."""
    sl = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
    return f"[SOURCES]\n{format_sources(sources)}\n\n[USER QUESTION]\n{question}\n\n[ANSWER SENTENCES]\n{sl}"


def parse_judgment(text, n):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("JSON 없음")
    items = json.loads(m.group(0))["sentences"]
    by_i = {int(x["i"]): x for x in items}
    out = []
    for i in range(1, n + 1):
        x = by_i.get(i)
        if not x or x.get("label") not in LABELS:
            raise ValueError(f"문장 {i} 판정 누락·형식 오류")
        out.append({
            "label": x["label"],
            "support_ids": [int(v) for v in x.get("support_ids") or []],
            "unsupported_terms": [str(v) for v in x.get("unsupported_terms") or []],
            "note": str(x.get("note", ""))[:200],
        })
    return out


def judge_targets(answers):
    """판정할 (답변 행, 기준 자료). RAG가 답한 질문만, 기준 자료는 그 질문의 RAG 청크."""
    rag = {r["qid"]: r for r in answers if r["mode"] == "rag" and not r.get("error")}
    targets = []
    for r in answers:
        if r.get("error"):
            continue
        ref = rag.get(r["qid"])
        if not ref or ref["insufficient"] or not ref["sources"]:
            continue
        targets.append((r, ref["sources"]))
    return targets


def judge_one(client, anthropic, model, effort, question, sources, sents):
    """→ (items | None, meta). items가 None이면 meta["error"]에 이유. 멈춰야 하는 오류는 Stop."""
    clean = [strip_citations(s) for s in sents]
    meta = {"in": 0, "out": 0}
    for attempt in range(2):  # JSON 형식 오류면 한 번 더
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                system=JUDGE_SYSTEM,
                output_config={"effort": effort},
                messages=[{"role": "user", "content": judge_prompt(question, sources, clean)}],
            )
        except (anthropic.BadRequestError, anthropic.AuthenticationError,
                anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
            raise Stop(f"{type(e).__name__}: {getattr(e, 'message', '')}"[:300]) from e
        except TypeError as e:  # 구버전 SDK는 output_config를 모른다
            raise Stop(f"anthropic SDK가 요청 인자를 받지 않습니다 ({e}). pip install -U anthropic 후 다시 실행하세요.") from e
        except anthropic.APIError as e:  # 429·5xx·연결 오류 (SDK가 이미 재시도함) → 이 건만 실패
            meta["error"] = type(e).__name__
            return None, meta
        meta["in"] += msg.usage.input_tokens
        meta["out"] += msg.usage.output_tokens
        meta.update(stop_reason=msg.stop_reason, model=msg.model)
        if msg.stop_reason in ("max_tokens", "refusal"):
            meta["error"] = msg.stop_reason  # 재시도해도 같을 가능성이 커서 바로 실패로 둔다
            return None, meta
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        try:
            return parse_judgment(text, len(sents)), meta
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            meta["error"] = f"parse: {e}"
    return None, meta


def estimate_cost(tin, tout, price):
    return tin / 1e6 * price["in"] + tout / 1e6 * price["out"]


def cmd_judge(args, anthropic=None):
    _env()
    model = args.model or os.environ.get("CLAUDE_JUDGE_MODEL") or DEFAULT_JUDGE
    price = {"in": args.price_in, "out": args.price_out}
    answers = read_jsonl(os.path.join(args.out_dir, ANSWERS))
    if not answers:
        sys.exit(f"{ANSWERS}가 없습니다. gen을 먼저 실행하세요.")
    out = os.path.join(args.out_dir, judgments_file(model, args.effort))
    done = {(r["qid"], r["mode"]) for r in read_jsonl(out)}  # 성공·refusal 행. 일시 오류는 저장하지 않아 재시도된다
    todo = [(r, src) for r, src in judge_targets(answers) if (r["qid"], r["mode"]) not in done]
    sents_of = {id(r): split_sentences(r["answer"]) for r, _ in todo}
    approx_in = sum(len(judge_prompt(r["question"], s, sents_of[id(r)])) for r, s in todo) // 2
    approx_out = len(todo) * 3000  # thinking 포함 어림
    est = estimate_cost(approx_in, approx_out, price)
    print(f"심판 {model} (effort {args.effort}), 판정 대상 {len(todo)}건 (이미 {len(done)}건), "
          f"문장 {sum(len(v) for v in sents_of.values())}개")
    print(f"예상: 입력 약 {approx_in:,}토큰, 출력 약 {approx_out:,}토큰(thinking 포함 어림) → 약 ${est:.2f}")
    if est > args.max_cost:
        sys.exit(f"예상 비용이 --max-cost ${args.max_cost:.2f}를 넘어 실행하지 않습니다.")
    if args.dry_run or not todo:
        return

    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY가 없습니다. 환경변수 또는 저장소 루트 .env로 설정하세요.")
    if anthropic is None:
        try:
            import anthropic
        except ImportError:
            sys.exit("pip install anthropic 후 다시 실행하세요.")
    extra = {}
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")  # 키가 워크스페이스에 묶여 있지 않으면 이 헤더가 필요하다 (없으면 400)
    if workspace:
        extra["default_headers"] = {"anthropic-workspace-id": workspace}
    client = anthropic.Anthropic(api_key=key, timeout=TIMEOUT, max_retries=3, **extra)

    tin = tout = 0
    failed = Counter()
    try:
        for k, (r, sources) in enumerate(todo, 1):
            sents = sents_of[id(r)]
            row = {"qid": r["qid"], "mode": r["mode"], "judge": model, "effort": args.effort, "sentences": sents}
            if sents:
                items, meta = judge_one(client, anthropic, model, args.effort, r["question"], sources, sents)
                tin += meta["in"]
                tout += meta["out"]
                row.update(stop_reason=meta.get("stop_reason"), model_resp=meta.get("model"))
                if items is None:
                    failed[meta["error"]] += 1
                    print(f"  {r['qid']}/{r['mode']} 실패 ({meta['error']})")
                    if meta["error"] != "refusal":  # refusal은 기록해 보고서에 센다. 나머지는 다음 실행에서 재시도
                        continue
                    row["error"] = "refusal"
                row["items"] = items
            else:
                row["items"] = []
            append_jsonl(out, row)
            print(f"[{k}/{len(todo)}] {r['qid']}/{r['mode']} 문장 {len(sents)}  누적 ${estimate_cost(tin, tout, price):.3f}",
                  flush=True)
            if estimate_cost(tin, tout, price) > args.max_cost:
                print("※ 누적 비용이 --max-cost를 넘어 중단합니다.")
                break
    except Stop as e:
        print(f"※ 재시도해도 소용없는 오류로 중단: {e}")
        print(f"Claude 토큰: 입력 {tin:,} / 출력 {tout:,} (약 ${estimate_cost(tin, tout, price):.3f})")
        sys.exit(5)
    print(f"Claude 토큰: 입력 {tin:,} / 출력 {tout:,} (약 ${estimate_cost(tin, tout, price):.3f}, 정확한 값은 Console)")
    if failed:
        print("실패: " + ", ".join(f"{k} {v}건" for k, v in failed.items()) + " (refusal 외에는 다시 실행하면 재시도)")


# ---------------------------------------------------------------------------
# 3) report: 집계 + 사람 검수 표본
# ---------------------------------------------------------------------------
def gen_gaps(answers):
    """답변 생성 오류만 있고 성공 행이 아직 없는 (질문, 모드). 있으면 판정 대상이 그만큼 줄어든다."""
    ok = {(r["qid"], r["mode"]) for r in answers if not r.get("error")}
    return sorted({(r["qid"], r["mode"]) for r in answers if r.get("error")} - ok)


def coverage(answers, judgments):
    """판정 대상 대비 완료 현황. 비교는 두 모드가 모두 판정된 질문으로만 한다 (질문 집합을 같게).

    refusal 건은 기록만 하고 재시도하지 않으므로 '미완료'(재실행하면 채워지는 건)와 따로 센다."""
    targets = {(r["qid"], r["mode"]) for r, _ in judge_targets(answers)}
    ok = {(j["qid"], j["mode"]) for j in judgments if not j.get("error")} & targets
    refused = {(j["qid"], j["mode"]) for j in judgments if j.get("error") == "refusal"} & targets
    both = {q for q, m in ok if m == "rag"} & {q for q, m in ok if m == "llm"}
    return {"targets": len(targets), "done": len(ok), "both": both, "refused": sorted(refused),
            "missing": sorted(targets - ok - refused), "one_side": sorted({q for q, _ in ok} - both)}


def flatten(answers, judgments):
    """판정을 문장 단위 행으로 편다. → (행, coverage). 두 모드가 모두 판정된 질문만 남긴다."""
    cov = coverage(answers, judgments)
    src_of = {r["qid"]: r["sources"] for r in answers if r["mode"] == "rag" and not r.get("error")}
    q_of = {r["qid"]: r["question"] for r in answers}
    rows = []
    for j in judgments:
        if j.get("error") or j["qid"] not in cov["both"]:
            continue
        sources = src_of.get(j["qid"], [])
        alltext = " ".join(s.get("text") or "" for s in sources)
        for idx, (s, it) in enumerate(zip(j["sentences"], j["items"]), 1):
            cites = cited_ids(s)
            claim = it["label"] != "no_claim"
            rows.append({
                "sid": f"{j['qid']}/{j['mode']}/{idx}",
                "qid": j["qid"], "mode": j["mode"], "question": q_of.get(j["qid"], ""),
                "sentence": s, "label": it["label"], "support_ids": it["support_ids"],
                "unsupported_terms": it["unsupported_terms"], "note": it["note"],
                "cited": cites,
                # 인용 정확도는 주장 문장만 ("자세한 내용은 [1] 참고" 같은 no_claim 문장은 분모에서 뺀다)
                "cite_ok": (bool(set(cites) & set(it["support_ids"])) if cites and claim else None),
                "num_missing": numbers_missing(s, alltext),
                "sources": sources,
            })
    return rows, cov


def summarize(rows, answers, judgments, model, cov):
    lines = [f"# 근거 충실도 평가 (LLM 단독 vs RAG, 심판 {model})", ""]
    rag = [r for r in answers if r["mode"] == "rag" and not r.get("error")]
    abst = [r for r in rag if r["insufficient"]]
    reasons = Counter(r["reason"] for r in abst)
    lines.append(f"- 질문 {len(rag)}개 중 RAG 보류 {len(abst)}개"
                 + (f" ({', '.join(f'{k} {v}' for k, v in reasons.items())})" if reasons else "")
                 + " → 기준 자료가 없어 두 모드 모두 판정 제외")
    gaps = gen_gaps(answers)
    if gaps:
        lines.append(f"- 답변 생성 오류로 아직 없는 (질문, 모드) {len(gaps)}건: "
                     + ", ".join(f"{q}/{m}" for q, m in gaps)
                     + " → gen을 같은 인자로 다시 실행한 뒤 judge·report를 다시 실행할 것")
    abst_q = {r["qid"] for r in abst}
    llm_abst = [r for r in answers if r["mode"] == "llm" and not r.get("error") and r["qid"] in abst_q]
    if llm_abst:
        n_s = sum(len(split_sentences(r["answer"])) for r in llm_abst)
        lines.append(f"  - 이 질문들에 LLM 단독은 {len(llm_abst)}개 모두 답했음 (문장 {n_s}개). "
                     "코퍼스가 약한 질문이라 환각 위험이 큰 구간이지만 이 평가로는 판정하지 못함")
    refused = [j for j in judgments if j.get("error") == "refusal"]
    if refused:
        lines.append(f"- 심판 거부(refusal) {len(refused)}건: " + ", ".join(f"{j['qid']}/{j['mode']}" for j in refused))
    lines.append(f"- 판정 대상 {cov['targets']}건 중 {cov['done']}건 완료"
                 + (f", 심판 거부 {len(cov['refused'])}건(기록만 하고 재시도하지 않음)" if cov["refused"] else "")
                 + (" (미완료: " + ", ".join(f"{q}/{m}" for q, m in cov["missing"]) + ")" if cov["missing"] else ""))
    if cov["one_side"]:
        lines.append(f"  - 한쪽 모드만 판정된 질문 {len(cov['one_side'])}개는 비교에서 뺌: {', '.join(cov['one_side'])}")
    if cov["missing"]:
        lines.append("  - ※ 미완료가 있으면 judge를 같은 인자로 다시 실행한 뒤 보고서를 다시 만들 것")
    lines.append(f"- 비교한 질문 {len(cov['both'])}개 (두 모드 모두 판정 완료). "
                 "두 모드 모두 같은 질문에서 RAG가 검색한 청크 5개를 기준으로 판정")
    lines += ["", "| 지표 | LLM 단독 | RAG |", "|---|---:|---:|"]

    def m(mode):
        rs = [r for r in rows if r["mode"] == mode]
        c = Counter(r["label"] for r in rs)
        claims = len(rs) - c["no_claim"]
        rate = lambda k: f"{c[k]} ({c[k] / claims:.0%})" if claims else "-"  # noqa: E731
        return {
            "전체 문장": str(len(rs)),
            "주장 문장 (no_claim 제외)": str(claims),
            "지지됨": rate("supported"),
            "일부 지지": rate("partial"),
            "근거 없음": rate("unsupported"),
            "자료와 모순": rate("contradicted"),
            "자료에 없는 수치·약물·병명 (심판)": str(sum(len(r["unsupported_terms"]) for r in rs)),
            "자료에 없는 숫자 (문자열 대조, 보조)": str(sum(len(r["num_missing"]) for r in rs)),
        }

    a, b = m("llm"), m("rag")
    for k in a:
        lines.append(f"| {k} | {a[k]} | {b[k]} |")

    cite_rows = [r for r in rows if r["mode"] == "rag" and r["cite_ok"] is not None]
    if cite_rows:
        ok = sum(r["cite_ok"] for r in cite_rows)
        lines += ["", f"- RAG 인용 정확도: 인용 번호가 붙은 주장 문장 {len(cite_rows)}개 중 "
                      f"인용한 자료가 실제로 그 문장을 지지한 것 {ok}개 ({ok / len(cite_rows):.0%}). "
                      "심판에게는 인용 표기를 지운 문장을 보냈다"]
    lines += [
        "", "## 해석할 때 주의",
        "- 심판은 Claude, 생성은 Gemini. 심판 신뢰도는 사람 검수 50문장과의 일치도(agree)로 함께 보고한다.",
        "- 심판 출력은 결정적이지 않다(temperature를 지정할 수 없는 모델). 같은 입력을 다시 판정하면 일부 라벨이 바뀔 수 있다.",
        "- 기준 자료가 RAG가 본 청크와 같으므로 RAG가 구조적으로 유리하다. "
        "LLM 단독의 '근거 없음'은 환각이 아니라 '검색 상위 5개로 확인되지 않음'이다. 환각 주장은 '자료와 모순'과 수치·약물 항목 위주로 할 것.",
        "- 숫자 문자열 대조는 119 같은 번호와 단위 표기 차이(38도 vs 38°C)도 세는 보조 지표다.",
        "- 질문 수가 작아 비율과 함께 건수를 적었다. 신뢰구간은 계산하지 않았다.",
        "- 사람 검수 표본은 (모드, 심판 라벨)별로 고르게 뽑았다. 그래서 심판-사람 일치율은 전체 문장의 일치율 추정치가 아니라 "
        "라벨별 판정 신뢰도를 보는 값이다.",
        "", "## 문제 문장 (RAG, 근거 없음·모순)", "",
    ]
    for r in rows:
        if r["mode"] == "rag" and r["label"] in ("unsupported", "contradicted"):
            lines.append(f"- `{r['sid']}` [{LABEL_KO[r['label']]}] {r['sentence']} — {r['note']}")
    return "\n".join(lines) + "\n"


def review_sample(rows, n=REVIEW_N, seed=0):
    """(모드, 심판 라벨) 층에서 번갈아 뽑는다. 드문 라벨(모순·일부)과 no_claim도 들어가게 해 κ를 안정시킨다."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for r in rows:
        strata[(r["mode"], r["label"])].append(r)
    for v in strata.values():
        rng.shuffle(v)
    keys = sorted(strata)
    pick = []
    while len(pick) < n and any(strata[k] for k in keys):
        for k in keys:
            if strata[k] and len(pick) < n:
                pick.append(strata[k].pop())
    rng.shuffle(pick)
    return pick


def write_review(rows, out_dir, n=REVIEW_N, seed=0):
    """human_review.csv: 검수자용(심판 판정 없음, 근거 청크 포함). judge_key.csv: 심판 판정(검수 끝난 뒤 agree가 합침)."""
    pick = review_sample(rows, n, seed)
    with open(os.path.join(out_dir, REVIEW), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sid", "question", "sentence", "human", "sources"])
        for r in pick:
            w.writerow([r["sid"], r["question"], strip_citations(r["sentence"]), "", format_sources(r["sources"])])
    with open(os.path.join(out_dir, JUDGE_KEY), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sid", "judge_label", "judge_note"])
        for r in pick:
            w.writerow([r["sid"], r["label"], r["note"]])
    return len(pick)


def cmd_report(args):
    _env()
    model = args.model or os.environ.get("CLAUDE_JUDGE_MODEL") or DEFAULT_JUDGE
    answers = read_jsonl(os.path.join(args.out_dir, ANSWERS))
    jf = judgments_file(model, args.effort)
    judgments = read_jsonl(os.path.join(args.out_dir, jf))
    if not judgments:
        sys.exit(f"{jf}가 없습니다. judge를 같은 --model·--effort로 먼저 실행하세요.")
    rows, cov = flatten(answers, judgments)
    text = summarize(rows, answers, judgments, f"{model}, effort {args.effort}", cov)
    with open(os.path.join(args.out_dir, report_file(model, args.effort)), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    if os.path.exists(os.path.join(args.out_dir, REVIEW)) and not args.overwrite_review:
        print(f"{REVIEW}가 이미 있어 덮어쓰지 않았습니다 (--overwrite-review).")
        return
    k = write_review(rows, args.out_dir)
    print(f"사람 검수 {k}문장: {REVIEW}")
    print(f"  human 열에 {', '.join(LABELS)} 또는 {', '.join(LABEL_KO.values())} 중 하나를 적습니다. "
          "sources 열의 자료만 보고 판정하세요.")
    print(f"  {JUDGE_KEY}(심판 판정)는 검수가 끝날 때까지 열지 마세요. 엑셀에서 저장할 때는 'CSV UTF-8'로.")


# ---------------------------------------------------------------------------
# 4) agree: 심판-사람 일치도
# ---------------------------------------------------------------------------
def cohen_kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


_LABEL_OF = {**{k: k for k in LABELS}, **{v: k for k, v in LABEL_KO.items()},
             **{v.replace(" ", ""): k for k, v in LABEL_KO.items()}}


def norm_label(value):
    """'Supported ', '지지됨', '일부지지' 등을 영문 라벨로. 모르는 값이면 None."""
    v = (value or "").strip().lower()
    return _LABEL_OF.get(v) or _LABEL_OF.get(v.replace(" ", ""))


def cmd_agree(args):
    review = read_csv(os.path.join(args.out_dir, REVIEW))
    key = {r["sid"]: r for r in read_csv(os.path.join(args.out_dir, JUDGE_KEY))}
    rows = [r for r in review if (r.get("human") or "").strip()]
    print(f"검수 {len(review)}문장 중 human 채운 것 {len(rows)}개")
    if not rows:
        sys.exit("human 열이 비어 있습니다.")
    bad = [r["sid"] for r in rows if norm_label(r["human"]) is None]
    if bad:
        sys.exit(f"human 값이 라벨({', '.join(LABELS)} 또는 {', '.join(LABEL_KO.values())})이 아닌 행: {bad[:5]}")
    missing = [r["sid"] for r in rows if r["sid"] not in key]
    if missing:
        sys.exit(f"{JUDGE_KEY}에 없는 sid: {missing[:5]}")
    h = [norm_label(r["human"]) for r in rows]
    j = [key[r["sid"]]["judge_label"] for r in rows]
    # 2값(지지됨 vs 그 외)도 함께: 라벨 경계(partial 등)에서 갈리는 것을 분리해서 보기 위해
    h2 = ["supported" if x == "supported" else "not" for x in h]
    j2 = ["supported" if x == "supported" else "not" for x in j]
    agree = sum(x == y for x, y in zip(h, j))
    a2 = sum(x == y for x, y in zip(h2, j2))
    print(f"5값 일치 {agree}/{len(rows)} ({agree / len(rows):.0%}), κ={cohen_kappa(h, j):.2f}")
    print(f"2값(지지됨/그 외) 일치 {a2}/{len(rows)} ({a2 / len(rows):.0%}), κ={cohen_kappa(h2, j2):.2f}")
    print("라벨별 (사람 기준): " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(h).items())))
    print("※ 표본을 심판 라벨별로 고르게 뽑았으므로 이 일치율은 전체 문장 일치율의 추정치가 아니다.")
    for r, hl, jl in zip(rows, h, j):
        if hl != jl:
            print(f"  불일치 {r['sid']}: 사람 {hl} / 심판 {jl}")


def main():
    ap = argparse.ArgumentParser(description="근거 충실도 평가 (LLM 단독 vs RAG, Claude 심판)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_out = str(ROOT / "eval" / "out" / "faith")

    g = sub.add_parser("gen", help="Gemini로 답변 생성 (검색 인덱스 필요)")
    g.add_argument("--data-dir", default=None, help="emb.npy, chunks.jsonl.gz 폴더 (--reuse-loaded면 불필요)")
    g.add_argument("--bm25-cache", default=None)
    g.add_argument("--reuse-loaded", action="store_true",
                   help="이미 올라간 search·generate를 쓴다 (서버 노트북 안에서 호출할 때. 새 프로세스로 돌리면 쓸 수 없음)")
    g.add_argument("--questions", default=None, help="합성 질문만 (API로 전송됨)")
    g.add_argument("--n", type=int, default=30)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--sleep", type=float, default=0.5)
    g.add_argument("--out-dir", default=default_out)

    j = sub.add_parser("judge", help="Claude로 문장 판정")
    j.add_argument("--out-dir", default=default_out)
    j.add_argument("--model", default=None, help=f"기본: CLAUDE_JUDGE_MODEL 또는 {DEFAULT_JUDGE}")
    j.add_argument("--effort", default=DEFAULT_EFFORT, choices=("low", "medium", "high", "xhigh", "max"))
    j.add_argument("--max-cost", type=float, default=5.0, help="예상·누적 비용 상한(USD)")
    j.add_argument("--price-in", type=float, default=PRICE["in"])
    j.add_argument("--price-out", type=float, default=PRICE["out"])
    j.add_argument("--dry-run", action="store_true")

    r = sub.add_parser("report", help="집계와 사람 검수 CSV")
    r.add_argument("--out-dir", default=default_out)
    r.add_argument("--model", default=None)
    r.add_argument("--effort", default=DEFAULT_EFFORT, choices=("low", "medium", "high", "xhigh", "max"))
    r.add_argument("--overwrite-review", action="store_true")

    a = sub.add_parser("agree", help="심판-사람 일치도")
    a.add_argument("--out-dir", default=default_out)

    args = ap.parse_args()
    {"gen": cmd_gen, "judge": cmd_judge, "report": cmd_report, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    main()
