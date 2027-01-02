"""사용자가 약물 알레르기를 말했을 때 같은 계열 약을 치료제로 소개하는 문장을 답변에서 뺀다. Gemini 호출 없음.

    r = check(답변, 질문, lang)
    r.text      같은 계열 약을 소개한 문장을 뺀 답변. 피하라는 경고가 없으면 맨 앞에 경고를 넣는다
    r.removed   뺀 문장 수,  r.classes  질문에서 찾은 계열 ("sulfa" | "penicillin" | "nsaid")
    r.warning   이 계열의 경고 문구 (알레르기를 말하지 않았으면 "")

프롬프트(generate.SYS_RAG 규칙 6)로도 막지만, Gemini가 경고 바로 뒤에 같은 계열 약을 소개한 일이 있어(2027-01-03 확인) 코드로 한 번 더 본다.

한계 (의료인 검수 전)
- 아래 세 계열과 목록에 있는 약만 본다. 다른 약의 알레르기는 프롬프트에만 의존한다.
- 계열 사이의 교차 반응(페니실린 ↔ 세팔로스포린 등)과 선택적 COX-2 억제제(세레콕시브)는 거르지 않는다.
- 이번 질문에 적힌 알레르기만 안다. 이전 대화에서 말한 것은 질문에 다시 나오지 않으면 모른다.
"""

import re
from typing import NamedTuple

import factcheck

_CLASSES = {
    "sulfa": (
        r"설파(?!이드)[가-힣]*|술파[가-힣]*|설폰아미드|코트리목사졸|박트림|셉트린"
        r"|(?<![a-z])sulfa(?![a-z])|sulf(?:on)?amide|sulfa(?:methoxazole|diazine|salazine|dimidine)|co-?trimoxazole|bactrim|septrin"
        r"|(?<![a-z])(?:tmp\s?[-/·]?\s?)?smx(?![a-z])|磺胺|复方新诺明|サルファ|スルファ|スルホンアミド|st合剤"
    ),
    "penicillin": (
        r"(?!메티실린)[가-힣]*실린(?!더)|메실리남|오구멘틴|(?<![a-z])(?!methicillin)[a-z]*cillin(?![a-z])|mecillinam|augmentin"
        r"|青霉素|[一-龥]{1,3}西林|ペニシリン|(?!メチシリン)[ァ-ヶー]*シリン"
    ),
    "nsaid": (
        r"아스피린|아세틸살리실산|[가-힣]*프로펜(?!신)|부루펜|애드빌|나프록센|[가-힣]*클로페낙|케토롤락|인도메타신|멜록시캄|피록시캄|메페남산"
        r"|비스테로이드|소염\s?진통제|진통\s?소염제|(?<![a-z])nsaids?(?![a-z])|non-?steroidal|aspirin|acetylsalicylic|[a-z]*profen(?![a-z])|advil"
        r"|naproxen|[a-z]*clofenac|ketorolac|indomethacin|meloxicam|piroxicam|mefenamic"
        r"|阿司匹林|布洛芬|萘普生|双氯芬酸|非甾体|アスピリン|[ァ-ヶー]*プロフェン|ナプロキセン|ジクロフェナク|非ステロイド"
    ),
}
_LABEL = {
    "sulfa": {"ko": "설파제", "en": "sulfa drugs", "zh": "磺胺类药物", "ja": "サルファ剤"},
    "penicillin": {"ko": "페니실린", "en": "penicillins", "zh": "青霉素类药物", "ja": "ペニシリン系の薬"},
    "nsaid": {"ko": "아스피린·비스테로이드성 소염진통제", "en": "aspirin or NSAIDs", "zh": "阿司匹林等非甾体抗炎药",
              "ja": "アスピリンなどの非ステロイド性抗炎症薬"},
}
_WARNING = {
    "ko": "{drug} 알레르기나 과민 반응이 있다면 같은 계열의 약은 피해야 합니다. 약을 쓰기 전에 의사나 약사에게 알레르기를 꼭 알리세요.",
    "en": "If you are allergic to {drug}, avoid medicines in the same class. Always tell your doctor or pharmacist about the allergy before taking any medicine.",
    "zh": "如果您对{drug}过敏，应避免使用同类药物。用药前请务必告知医生或药师您的过敏史。",
    "ja": "{drug}にアレルギーがある場合は、同じ系統の薬を避けてください。薬を使う前に、必ず医師や薬剤師にアレルギーを伝えてください。",
}

# --- 질문: 어떤 계열에 알레르기가 있다고 했나 ---------------------------------
_ALLERGY = r"(?:(?:알레르기|알러지|알레지)(?!\s?(?:약|성|비염|결막염))|과민|아나필락시스|allerg|hypersensitiv|anaphyla|过敏(?!药|性鼻炎)|アレルギー(?!薬|性)|過敏)"
_RASH = r"(?:두드러기|발진|쇼크|hives|rash|荨麻疹|皮疹|じんましん|蕁麻疹|発疹)"
_TOOK = r"(?:먹|복용|맞|쓰|썼|바르|발랐|after|took|taking|from|吃|服|用|飲|のん|使)"
_OTHER_CAUSE = re.compile(r"꽃가루|음식|식품|땅콩|견과|우유|계란|달걀|갑각류|새우|복숭아|먼지|진드기|고양이|개\s?털|금속"
                          r"|pollen|food|peanut|nut|milk|egg|shellfish|dust|cat|dog|花粉|食物|花生|尘螨|食べ物|ダニ")
_NO_AFTER = re.compile(r"[a-z]*\s?(?:반응|병력|이력|기왕력|史|歴|反応)?\s?(?:은|는|이|가|도|は|が|も)?\s?(?:없(?!는지)|아니|ない|ありません|なし)")
_NO_BEFORE = re.compile(r"(?:\b(?:no|not|without|never)\b[^.?!]{0,25}|(?:没有|无|不)[^。？！]{0,6})$")


def _allergic(q, drug):
    """정규화한 질문에서 이 계열 약의 알레르기를 말했는지"""
    patterns = (
        rf"(?:{drug})(?P<gap>[^.?!。？！\n]{{0,20}}?){_ALLERGY}",
        rf"(?:{drug})(?P<gap>[^.?!。？！\n]{{0,8}}?{_TOOK}[^.?!。？！\n]{{0,15}}?){_RASH}",
        rf"{_ALLERGY}[a-z]*(?P<gap>\s(?:reactions?\s)?(?:to|from)\s[^.?!\n]{{0,25}}?)(?:{drug})",
        rf"{_ALLERGY}[^\s:：]{{0,4}}(?P<gap>\s?[:：(]\s?[^.?!。？！\n]{{0,15}}?)(?:{drug})",
    )
    for p in patterns:
        for m in re.finditer(p, q):
            if not (_OTHER_CAUSE.search(m["gap"]) or _NO_AFTER.match(q, m.end()) or _NO_BEFORE.search(q[:m.start()])):
                return True
    return False


def find(question):
    """→ 질문에서 알레르기가 있다고 한 계열 목록"""
    q = factcheck._norm(question)
    return tuple(c for c, drug in _CLASSES.items() if _allergic(q, drug))


# --- 답변: 같은 계열 약을 치료제로 소개하는 문장 -------------------------------
_AVOID = re.compile(
    r"피해야|피하(?!기 위|\s?(?:주사|지방|출혈|조직))|피할 것|금기|금지|(?:사용|복용|투여|처방|권장|추천|권|적합|적절)(?:하|되)지(?:는|도)?\s?(?:않|마|말)"
    r"|(?:쓰|먹)지\s?(?:않|마|말)|안\s?(?:됩|되|돼)|교차|반응을 일으"
    r"|avoid|contraindicat|should not|must not|do not|don't|not (?:be )?(?:use|take|recommend|suitable)|cross-?reac"
    r"|避免|禁忌|禁用|不要|不能|不宜|不应|不可|交叉|避け|控え|使用しない|使わない|服用しない|しないで|交差")
_REACTION = re.compile(r"알레르기|과민|두드러기|발진|기관지|천식|아나필락시스|allerg|hypersens|anaphyla|hives|rash|asthma|过敏|荨麻疹|アレルギ|過敏|じんましん|蕁麻疹")
_OFFER = re.compile(
    r"(?:사용|처방|투여|복용|고려|선택|이용)(?:할|될|해 볼)\s?수|(?:사용|처방|투여|복용|고려|선택|권장|추천|이용)(?:됩|합|하세|하십|되며|하며|되고|하고|되기도|하기도)"
    r"|쓸 수|쓰입|씁니다|쓰세요|먹어도|드세요|드실 수|효과적|대안"
    r"|can (?:be |take|use)|may (?:be used|take|use)|recommend|treat|effective|option|(?:is|are) used"
    r"|可以|推荐|使用|治疗|使用でき|推奨|使われ|用いられ|服用でき")
# 접속 어미로 나눈 절. 이유("~므로")는 뒤 절과 한 뜻이라 나누지 않는다
_CLAUSE = re.compile(r"(?:지만|으나|하나|는데|며|고),?(?:\s*\[[\d,\s]+\],?)*\s+|;|；|\b(?:but|while|whereas|although|however)\b|\band (?=use|take)|但是?|が、")
_OTHER_CLASS = re.compile(r"퀴놀론|세팔로스포린|세펨|마크로라이드|quinolone|cephalosporin|macrolide|喹诺酮|头孢|キノロン|セフェム|セファロ")


def _offers(sentence, drug):
    """정규화한 문장이 이 계열 약을 치료제로 소개하는지"""
    # "페니실린 알레르기가 있는 환자", "페니실린 내성", "페니실린 대신"은 약을 소개하는 말이 아니다
    neutral = re.compile(rf"(?:(?:{drug})[^\s,.]{{0,8}}[\s,]{{0,2}}(?:(?:및|또는|혹은|or|and)\s)?)*(?:{drug})(?:계열?|系|类|類)?[^\s,.]{{0,6}}\s?(?:(?:계열?의?|약물?|항생제|성분|drugs?|antibiotics?)[^\s,.]{{0,4}}\s?){{0,3}}"
                         rf"(?:에\s?대한\s|-)?(?:{_ALLERGY}|내성|저항|대신|이외|외의|아닌|resistan|耐药|耐性)")
    clauses = [neutral.sub(" ", c) for c in _CLAUSE.split(sentence)]
    for i, c in enumerate(clauses):
        if not re.search(drug, c) or _AVOID.search(c):
            continue
        nxt = clauses[i + 1] if i + 1 < len(clauses) else ""
        other = any(factcheck._drugs(nxt)) or _OTHER_CLASS.search(nxt)
        if _AVOID.search(nxt) and (re.search(drug, nxt) or not other):  # "처방되기도 하나, 설파제라 피해야 합니다"
            continue
        if _REACTION.search(c) and not _OFFER.search(c):  # "아스피린을 먹은 뒤 두드러기가 날 수 있습니다"
            continue
        return True
    return False


class Result(NamedTuple):
    text: str
    removed: int = 0
    classes: tuple = ()
    warning: str = ""


def check(answer, question, lang="ko"):
    classes = find(question)
    if not classes:
        return Result(answer)
    lang = lang if lang in _WARNING else "ko"
    drugs = [_CLASSES[c] for c in classes]
    lines, removed, warned = [], 0, set()
    avoid_list = False  # "피해야 할 약:" 아래의 목록은 남긴다
    for line in answer.split("\n"):
        lead = factcheck._LEAD.match(line).group()
        kept, dropped = [], 0
        for m in factcheck._SENTENCE.finditer(line[len(lead):]):
            s = factcheck._norm(m.group())
            if not avoid_list and any(_offers(s, d) for d in drugs):
                dropped += 1
                continue
            kept.append(m.group())
            if _AVOID.search(s):
                warned |= {c for c, d in zip(classes, drugs) if re.search(d, s)}
        if line.strip():
            n = factcheck._norm(line).strip()
            avoid_list = bool(n.endswith(":") and _AVOID.search(n)) or (avoid_list and bool(lead.strip()))
        removed += dropped
        if not dropped:
            lines.append(line)
        elif "".join(kept).strip():
            lines.append(lead + "".join(kept).strip())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() if removed else answer
    warning = " ".join(_WARNING[lang].format(drug=_LABEL[c][lang]) for c in classes)
    missing = [c for c in classes if c not in warned]
    if missing:
        head = " ".join(_WARNING[lang].format(drug=_LABEL[c][lang]) for c in missing)
        text = f"{head}\n\n{text}" if text else head
    return Result(text, removed, classes, warning)
