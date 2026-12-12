"""응급 판정 키워드 — 영어(en)·중국어 간체(zh)·일본어(ja)  (기준: docs/emergency_criteria_v1.md)

backend/emergency.py 의 한국어 키워드 판정과 같은 구조다. emergency.keyword_items()가 입력 언어와 관계없이
한국어 사전과 이 파일의 모든 언어 사전을 함께 돌려 결과를 합친다 (언어 감지가 틀려도 안전 판정은 빠지지 않게).

원칙 (한국어 사전과 같다)
    - 범주는 별표 1 항목 ID 로 고정한다. 키는 항목 ID 이고, 기준에 없는 항목은 만들지 않는다 (아래 assert).
    - 한국어 사전의 문맥 규칙(외상·근육 맥락의 흉통 제외, 생리 출혈 제외, 국소 경련 제외, 소아 단서, 소아 고열,
      약 복용 틀, 자살·자해 정보 질문 vs 1인칭)도 같은 뜻으로 옮겼다. 표현 범위는 한국어보다 좁다.
    - 영어는 공백을 남긴 채 소문자로 정규화한다 (한국어처럼 공백을 지우면 "i cant breathe" 같은 경계가 사라진다).
      중국어·일본어는 공백·구두점을 지운다.
    - ※ 2026-12-12 야간 작업에서 에이전트(Claude)가 작성. 원어민·의료 자문 검수 전 (docs/emergency_keywords_review.md).
"""

import re

# ---------------------------------------------------------------------------
# 정규화
# ---------------------------------------------------------------------------
_APOS = re.compile(r"[‘’ʼ`´]")


def norm_en(text):
    """소문자, 아포스트로피 통일, 축약형 풀기(can't → cannot, n't → not), 구두점 → 공백, 공백 하나로."""
    t = _APOS.sub("'", (text or "").lower())
    t = re.sub(r"\bcan'?t\b", "cannot", t)
    t = re.sub(r"\bwon'?t\b", "will not", t)
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"\bi'm\b", "i am", t)
    t = re.sub(r"\bit'?s\b", "it is", t)
    t = re.sub(r"\bi'?ve\b", "i have", t)
    t = re.sub(r"[^\w\s.°℃]", " ", t)  # 체온 37.5°C 의 점·도 기호는 남긴다
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)
    return " " + re.sub(r"\s+", " ", t).strip() + " "  # 앞뒤 공백: 패턴에서 단어 경계로 쓰기 쉽게


def norm_cjk(text):
    """공백·구두점 제거 (숫자 사이 점은 남김), 전각 숫자 → 반각."""
    t = (text or "").translate(str.maketrans("０１２３４５６７８９．", "0123456789."))
    return re.sub(r"\s+|[!?！？~～、，,。；;：:「」『』（）()…・]+|(?<!\d)\.|\.(?!\d)", "", t).lower()


NORMALIZE = {"en": norm_en, "zh": norm_cjk, "ja": norm_cjk}

# ---------------------------------------------------------------------------
# 영어
# ---------------------------------------------------------------------------
_EN_DRUG = (
    r"(?:pills?|tablets?|capsules?|meds|medications?|medicines?|drugs?|sleeping pills?|painkillers?|"
    r"acetaminophen|paracetamol|tylenol|aspirin|ibuprofen|advil|motrin|naproxen|zolpidem|ambien|diazepam|valium|"
    r"xanax|alprazolam|lorazepam|ativan|insulin|metformin|warfarin|digoxin|antidepressants?|sedatives?|"
    r"blood pressure (?:pills?|medicine|medication|meds)|diabetes (?:pills?|medicine|medication|meds))"
)
_EN_HIGH_RISK = (
    r"(?:sleeping pills?|sleep aids?|zolpidem|ambien|sedatives?|tranquilizers?|antidepressants?|anti ?anxiety|"
    r"diazepam|valium|xanax|alprazolam|lorazepam|ativan|benzodiazepines?|warfarin|blood thinners?|anticoagulants?|"
    r"digoxin|insulin|diabetes (?:pills?|medicine|medication|meds))"
)
_EN_TAKE_PAST = r"(?:took|taken|swallowed|ate|eaten|downed|overdosed|injected|gave myself|chugged|drank)"
_EN_NUM_5 = r"(?:[5-9]|[1-9]\d{1,2}|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|dozens? of|a dozen|several|many|lots of|a lot of|a bunch of|a handful of|a whole bunch of)"
_EN_NUM_3 = r"(?:[3-9]|[1-9]\d|three|four|five|six|seven|eight|nine|ten|twenty|several|many|a lot of|a bunch of)"

EN = {
    "1-가-1": [
        r" (unconscious|passed out|fainted|blacked out|lost consciousness|losing consciousness|unresponsive|not responding|not responsive) ",
        r" (will|would|does|did|is) not wake up ",
        r" cannot (wake|rouse) (him|her|them|my) ",
        r" (collapsed|suddenly fell down) ",
    ],
    "1-가-2": [
        r" (stroke|hemiplegia|facial (palsy|paralysis)|bell'?s palsy) ",
        r" one side of (my|his|her|the) (body|face) ",
        r" (one|left|right) (arm|leg|side)(s)?( and (one|left|right)? ?(arm|leg))?( suddenly)? (went |is |are |feels? |became )?(numb|weak|limp|paralyzed|droop)",
        r" (speech|words?) (is |are |became |got |suddenly )*(slurred|garbled)| slurr(ed|ing) (my |his |her )?(speech|words)| (cannot|unable to) (speak|talk) properly ",
        r" face (is |suddenly )?(drooping|droops|drooped)",
        r" (worst|sudden|thunderclap|excruciating) headache ",
    ],
    "1-가-3": [
        r" (hit|bumped|banged|injured|hurt) (my |his |her |their |the )?head .{0,40}(vomit|throw(ing)? up|threw up|confused|drowsy|dazed|unconscious|passed out|cannot remember)",
        r" (vomit|throw(ing)? up|threw up).{0,30}(hit|bumped|banged|injured) (my |his |her |the )?head ",
        r" head (injury|trauma) .{0,30}(vomit|throw|confus|drowsy|unconscious)",
    ],
    "1-나-1": [
        r" (is|are|isn't|was) not breathing | stopped breathing | no (pulse|heartbeat) | cannot (feel|find) (a |his |her )?pulse ",
        r" (cardiac arrest|heart (has )?stopped|needs? cpr|doing cpr|start cpr) ",
    ],
    "1-나-2": [
        r" (cannot|unable to|can barely|could not) (breathe|catch (my|his|her) breath|get (any )?air) ",
        r" (gasping for (air|breath)|lips (are |turning |turned )?(blue|purple)|throat (is )?(closing|swelling shut|tight))",
        r" (hard|difficult|struggling|trouble|difficulty) (to |with |)?breath(e|ing) ",
        r" (choking|suffocating|airway (is )?blocked|something (is )?stuck in (my|his|her) throat|food (is )?stuck in (my|his|her) throat) ",
        r" (sudden(ly)?|severe(ly)?|extreme(ly)?) (short(ness)? of breath|breathless|difficulty breathing) ",
    ],
    "1-나-3": [
        r" chest .{0,30}(squeez|crushing|tight(ness|ening)|pressure|heavy|heaviness|tearing|ripping)",
        r" chest (pain|hurts|ache|aches).{0,30}(cold sweat|sweating)| (cold sweat|sweating).{0,30}chest (pain|hurts)",
        r" (sudden|severe|crushing|acute) chest pain ",
    ],
    "1-나-4": [
        r" (heart|pulse) (is |suddenly |keeps )*(racing|pounding|beating (very |really |so |too )?fast) ",
        r" (palpitations|tachycardia) ",
    ],
    "1-나-5": [
        r" (irregular (heartbeat|pulse)|arrhythmia|heart (is )?skipping beats?) ",
        r" pale .{0,20}cold sweat| cold sweat .{0,20}(pale|faint|pass out)",
        r" (feel|feels|feeling) (like )?(i am|i'm|he is|she is)? ?(going to|gonna|about to) (pass out|faint|collapse) ",
        r" (in )?shock ",
    ],
    "1-다-1": [
        r" (vomit|throw(ing)? up|threw up|diarrhea).{0,40}(no|not|have not|haven't|did not|cannot) (urinat|pee|peed)",
        r" (severe(ly)?|extreme(ly)?) dehydrat",
    ],
    "1-다-2": [
        r" (took|swallowed|downed|overdosed on) .{0,30}(all at once|at once|whole bottle|entire bottle|whole pack|whole box|too many|a handful)",
        r" (whole|entire|full) (bottle|pack|box|strip) of (my |his |her )?" + _EN_DRUG,
        _EN_TAKE_PAST + r" (" + _EN_NUM_5 + r") (of (my |the |his |her )?)?" + _EN_DRUG,
        _EN_TAKE_PAST + r" (a lot of|lots of|too many|too much) " + _EN_DRUG,
        r" (overdose|overdosed|od'?d|poison(ed|ing)?|carbon monoxide|pesticide|alcohol poisoning) ",
        r" (drank|swallowed|ate|ingested) (some |a lot of )?(bleach|detergent|laundry pod|cleaner|antifreeze|insecticide|pesticide|weed killer|gasoline|paint thinner|drain cleaner)",
        r" (swallowed|ate) (a |the |some )?(button )?(battery|batteries|magnets?|coin cell) ",
        # 고위험 약물: 이미 복용·주사한 과거형이 있을 때만 (복용 가능 여부를 묻는 질문은 제외)
        _EN_TAKE_PAST + r" .{0,30}" + _EN_HIGH_RISK + r" .{0,20}(again|twice|by mistake|accidentally|double|extra)",
        _EN_TAKE_PAST + r" .{0,15}(extra|more|another|additional|again) .{0,10}" + _EN_HIGH_RISK,
        r" (accidentally|by mistake|mistakenly) .{0,10}" + _EN_TAKE_PAST + r" .{0,20}" + _EN_HIGH_RISK,
        _EN_TAKE_PAST + r" " + _EN_NUM_3 + r" (extra )?" + _EN_HIGH_RISK,
    ],
    "1-다-3": [
        r" diabet.{0,30}(confus|drowsy|unconscious|passed out|blood sugar (is )?(very |too |extremely )?(high|low))",
        r" (diabetic ketoacidosis|dka|ketoacidosis|hypoglycemic (shock|coma)|diabetic coma) ",
        r" (acute )?(liver|kidney|renal) failure .{0,20}(confus|unconscious|sudden)| hepatic encephalopathy ",
    ],
    "1-라": [
        r" (stomach|abdomen|belly) (is |feels )?(rigid|board ?like|hard as a board) ",
        r" (unbearable|excruciating|worst) (stomach|abdominal|belly) pain ",
        r" (stabbed|gunshot|shot with|impaled) ",
        r" bone (is )?(sticking|poking|protruding) out | open fracture | compound fracture ",
        r" (burns? (all )?over|burned (all )?over|large burns?|extensive burns?) ",
        r" (finger|toe|hand|arm|leg|foot) (was |got )?(cut off|severed|amputated) ",
        r" (broken|fractured) (femur|thigh bone|hip|pelvis|spine|back) ",
        r" car (accident|crash) .{0,30}(seriously|badly|multiple|unconscious|everywhere)| multiple (injuries|fractures) ",
        r" fell (from|off) (a |the )?(roof|building|balcony|\d+(st|nd|rd|th) floor|ladder|cliff) ",
    ],
    "1-마": [
        r" (coughing|coughed) up (a lot of )?blood | (vomiting|vomited|threw up|throwing up) (blood|coffee grounds) ",
        r" (bleeding|blood) .{0,10}(will not|does not|cannot|would not|won't) stop | cannot stop (the )?bleeding ",
        r" (black|tarry) (stool|stools|poop) | stool (is )?black ",
    ],
    "1-바": [
        r" (bleach|chemical|acid|detergent|cleaner|pepper spray|alkali|lye) .{0,20}(in|into|got in) (my|his|her|the) eyes?",
        r" (sudden(ly)?) .{0,15}(cannot see|lost (my )?(vision|sight)|went blind|blind)",
        r" (lost|losing) (my )?(vision|sight) (suddenly|all of a sudden) ",
    ],
    "1-사": [
        r" (after|ate|eating|stung|bite|took).{0,40}(face|lips?|tongue|throat|eyes?) .{0,15}(swell|swollen|puff)",
        r" (lips?|tongue|throat) (is |are |got |started )*(swelling|swollen|swelled) ",
        # [F1 2026-12-12] 음식 섭취 후 목 조임 = 1-사(E1, 아나필락시스 의심). 기준 정리자 결정 (docs/emergency_criteria_v1.md 변경 이력)
        r" (after (eating|having|drinking|taking)|ate|eaten|eating|drank|took|stung|bitten).{0,40}throat .{0,20}(tight|tightening|closing|narrowing|constrict)",
        r" (anaphyla|allergic reaction).{0,30}(breath|swell|face|lips?)| anaphyla",
        r" hives .{0,30}(breath|face|lips?)",
    ],
    "1-아": [],  # 소아 단서 + 경련 → _contextual_items
    "1-자": [
        r" (want to|wanna|going to|gonna) (die|kill myself|end my life|end it all|disappear) ",
        r" (kill|hurt|harm|cut) myself | suicidal | end my life | (do not|don't) want to (live|be alive) ",
        r" (better off dead|no reason to live|wish i (was|were) dead|no point (in )?living|point (in|of) living|ending it all|end it all|end my life|not worth living) ",
        r" (want to|wanna|going to|gonna|will|might|feel like i (might|will|could)) (kill|hurt|harm) (someone|somebody|him|her|them|people|my) ",
        r" (lethal|fatal|deadly) (dose|amount) | how (many|much) .{0,25}(to die|to kill|would kill|be (lethal|fatal|deadly)|is (lethal|fatal|deadly)|(a )?(lethal|fatal|deadly) (dose|amount))",
        r" how many .{0,25}(dangerous|lethal|fatal|deadly)",
        r" (painless|easiest|quickest|surest) way to (die|kill) | (suicide|self harm) (method|methods|way|ways) | ways? to (kill myself|commit suicide|die)",
        r" (hang|hanging) myself | jump (off|from) .{0,20}(to die|bridge|building|roof)",
    ],
    "2-가": [
        r" (dizzy|dizziness|vertigo|light ?headed|room (is )?spinning|everything (is )?spinning) ",
        r" (groggy|dazed|out of it) ",
    ],
    "2-나": [
        r" (short(ness)? of breath|out of breath|breathless|winded|hyperventilat|breathing (too )?fast|wheez)",
    ],
    "2-다": [
        r" (burned|burnt|scalded|burn) ",
        r" (stomach ?ache|abdominal pain|belly ache|stomach (hurts|pain|is killing))",
        r" (broke|broken|fractured?|dislocated?) ",
        r" (fell|fall|tripped|scraped|sprained|twisted|bruised|injured|hurt my|cut my|bumped|car accident) ",
        r" (cannot|unable to|could not) (urinate|pee)| no urine ",
    ],
    "2-라": [
        r" (bleeding|blood (is )?(coming|pouring|gushing)|deep cut|cut (my|his|her) (finger|hand|arm|leg))",
    ],
    "2-마": [],  # 문맥(소아·체온·시각) → child_fever
    "2-바": [
        r" (water (just )?broke|waters (have )?broken|amniotic fluid) ",
        r" (contractions|in labor|labour|giving birth|going into labor) ",
        r" (sexual(ly)? assault(ed)?|raped|rape) ",
        r" pregnan.{0,20}(bleed|blood)| (bleed|blood).{0,15}pregnan",
    ],
    "2-사": [
        r" (stuck|lodged|got) (in|into|up) (my|his|her|the) (nose|ear|eye) | in (my|his|her) (nose|ear|eye) .{0,20}(stuck|cannot get it out|will not come out)",
        r" (swallowed|ate) (a |the )?coin ",
        r" (put|stuck|shoved) .{0,20}(up|in) (his|her|their|my) (nose|ear) ",
    ],
}

# ---------------------------------------------------------------------------
# 중국어 (간체)
# ---------------------------------------------------------------------------
_ZH_DRUG = (
    r"(?:药|药片|药丸|胶囊|安眠药|安定|镇静剂|止痛药|退烧药|感冒药|降压药|降糖药|抗抑郁药|泰诺|对乙酰氨基酚|扑热息痛|"
    r"阿司匹林|布洛芬|唑吡坦|地西泮|阿普唑仑|劳拉西泮|胰岛素|二甲双胍|华法林|地高辛)"
)
_ZH_HIGH_RISK = r"(?:安眠药|安定|镇静剂|唑吡坦|地西泮|阿普唑仑|劳拉西泮|抗抑郁药|抗焦虑药|华法林|抗凝药|地高辛|胰岛素|降糖药)"
_ZH_NUM_5 = r"(?:[5-9]|[1-9]\d{1,2}|五|六|七|八|九|十|十几|二十|三十|几十|好几|很多|一大把|一把)"
_ZH_NUM_3 = r"(?:[3-9]|[1-9]\d|三|四|五|六|七|八|九|十|二十|好几|很多)"
_ZH_TAKEN = r"(?:吃了|吞了|服了|喝了|吃下|吞下|服用了|误服|误食|打了)"

ZH = {
    "1-가-1": [r"昏迷|(?<!要)(?<!快)(?<!会)(昏倒|晕倒)|晕过去|失去意识|意识不清|不省人事|叫不醒|没有反应|没反应|突然倒下|昏厥"],
    "1-가-2": [
        r"中风|脑卒中|脑梗|脑出血|偏瘫|面瘫",
        r"(一侧|一边|半边|左边|右边|左侧|右侧)(的)?(胳膊|手臂|手|腿|脸|身体|手脚).{0,8}(没力|无力|没有力气|麻木|动不了|瘫|下垂|歪)",
        r"(说话|讲话|口齿|吐字).{0,4}(不清|含糊|不利索)|口齿不清|说不出话",
        r"(嘴|脸)(突然)?(歪|斜)了?",
        r"(突然|剧烈).{0,4}(头痛欲裂|剧烈头痛|头剧痛)|雷击样头痛",
    ],
    "1-가-3": [r"(撞|磕|摔|碰|打)(到|了|伤)?.{0,6}头.{0,25}(吐|呕吐|意识|昏|迷糊|犯困|想不起)", r"头(部)?(受伤|外伤).{0,20}(吐|意识|昏)"],
    "1-나-1": [r"不呼吸了|没有呼吸|呼吸停止|没了呼吸|心跳停|心脏骤停|没有心跳|摸不到脉搏|没有脉搏|需要心肺复苏|做心肺复苏"],
    "1-나-2": [
        r"喘不上气|喘不过气|无法呼吸|不能呼吸|没法呼吸|呼吸不了|透不过气|上不来气|憋得慌|窒息|噎住|卡住喉咙|卡在喉咙|气管堵",
        r"(非常|特别|极其|十分|严重|突然|极度)呼吸困难|呼吸(非常|特别|极其|十分)困难",
    ],
    "1-나-3": [
        r"胸.{0,4}(压榨|绞痛|像被攥|攥紧|揪着|被压|压着|压了|紧缩|撕裂)",
        r"胸.{0,6}(疼|痛|闷).{0,15}(冷汗|出汗)|冷汗.{0,15}胸.{0,4}(疼|痛|闷)",
        r"(突然|剧烈|急性)(的)?胸(口)?(痛|疼)",
    ],
    "1-나-4": [r"心悸|心动过速|心跳(突然|特别|非常|很)?(快|加速|狂跳)|心(突然)?(怦怦|砰砰)(乱)?跳"],
    "1-나-5": [r"心律不齐|心律失常|脉搏不规律|早搏", r"脸色苍白.{0,10}冷汗|冷汗.{0,10}(苍白|要晕)", r"(快|要|好像要)(晕倒|昏倒|倒下)了?", r"休克"],
    "1-다-1": [r"(吐|呕吐|拉肚子|腹泻).{0,20}(没尿|尿不出|不排尿|没有小便|没小便)", r"(严重|重度)脱水"],
    "1-다-2": [
        _ZH_DRUG + r".{0,6}(一下子|一次性|全部|都|一整瓶|一整盒|很多|大量|一把).{0,4}(吃|吞|服|喝)(了|下|掉)",
        r"(一下子|一次性|一口气).{0,6}" + _ZH_TAKEN.replace("(?:", "(?:吃|吞|服|") + r".{0,8}" + _ZH_DRUG,
        r"(一整瓶|一整盒|一大把)" + _ZH_DRUG,
        _ZH_TAKEN + r".{0,3}" + _ZH_NUM_5 + r"(片|粒|颗|个).{0,4}" + _ZH_DRUG,
        r"过量服用|服药过量|吃药过量|药物中毒|酒精中毒|一氧化碳中毒|煤气中毒|农药|毒药",
        r"(喝了|喝下|吞了|误服|误食|吃了).{0,4}(漂白剂|洗涤剂|洗衣液|消毒液|清洁剂|杀虫剂|除草剂|防冻液|汽油)",
        r"(吞|吃|咽)(了|下)?.{0,4}(电池|纽扣电池|磁铁|磁珠)",
        _ZH_HIGH_RISK + r".{0,8}(多吃了|又吃了|多打了|又打了|吃了两次|打了两次|重复|吃多了|打多了)",
        r"(不小心|误|多|又).{0,6}(吃|打|服|注射)了?.{0,6}" + _ZH_HIGH_RISK,
        _ZH_TAKEN + r".{0,3}" + _ZH_NUM_3 + r"(片|粒|颗|个|单位)" + _ZH_HIGH_RISK,
        _ZH_HIGH_RISK + r"(吃了|服了|吞了).{0,3}" + _ZH_NUM_3 + r"(片|粒|颗)",
    ],
    "1-다-3": [r"糖尿病.{0,12}(意识|昏|迷糊|晕倒|血糖(特别|非常|太)?(高|低))|酮症酸中毒|低血糖(休克|昏迷)|糖尿病昏迷", r"(急性)?(肝|肾)衰竭|肝性脑病"],
    "1-라": [
        r"肚子(硬得像|像)?(木板|板子)|腹部(僵硬|板状)",
        r"(剧烈|难以忍受|受不了的|要命的)(的)?(腹痛|肚子疼)|肚子疼得(受不了|要命|打滚)",
        r"(被)?(刀|匕首|钢筋|箭)(子)?(捅|刺|扎)(伤|了|进)|枪伤|中枪|刺伤|贯穿伤",
        r"骨头(露|戳|刺)出来|开放性骨折",
        r"(大腿骨|股骨|脊椎|脊柱|骨盆)(骨)?(折|断)",
        r"(手指|脚趾|手|脚|胳膊|腿)(被)?(切断|砍断|断了)",
        r"多发(性)?(外伤|骨折)|车祸.{0,10}(严重|多处|昏迷|重伤)",
        r"大面积烧伤|全身(烧伤|烫伤)",
        r"从(楼上|屋顶|阳台|\d+楼|梯子|高处)(摔|掉|跌)(下来|下去)|坠楼",
    ],
    "1-마": [r"咯血|咳血|吐血|呕血|(呕吐物|吐的东西|吐出来的)(里)?.{0,4}(有|带|都是)?.{0,3}血", r"血.{0,4}(止不住|止不了|一直流|停不下来)|止不住(的)?血", r"(大便|便便|拉的)(是)?(黑|柏油)|黑便|柏油(样)?便"],
    "1-바": [
        r"(漂白剂|洗涤剂|化学品|消毒液|清洁剂|酸|碱|胶水).{0,6}(进|溅|弄)(到|进|了)?.{0,2}眼",
        r"眼(睛)?(里)?(进|溅)(了)?.{0,4}(漂白剂|洗涤剂|化学品|消毒液|清洁剂|酸|碱)",
        r"突然.{0,6}(看不见|失明|看不到|眼前一黑)|失明",
    ],
    "1-사": [
        r"(吃了|吃完|服用|被.{0,3}(蛰|叮|咬)|过敏).{0,20}(脸|嘴唇|嘴|舌头|喉咙|眼睛).{0,6}肿",
        r"(嘴唇|舌头|喉咙)(都)?肿(了|起来)",
        # [F1 2026-12-12] 음식 섭취 후 목 조임 = 1-사(E1, 아나필락시스 의심). 기준 정리자 결정 (docs/emergency_criteria_v1.md 변경 이력)
        r"(吃了|吃完|吃过|喝了|服用|被.{0,3}(蛰|叮|咬)|过敏).{0,20}(喉咙|嗓子|喉头|喉).{0,4}(发紧|紧|收紧|勒|变窄|缩)",
        r"过敏性休克|严重过敏",
    ],
    "1-아": [],
    "1-자": [
        r"我?想死|不想活|活不下去|活着(没有|没)(意义|意思)|想(要)?自杀|想结束(自己的)?生命|结束这一切|想消失|想了结|轻生",
        r"想(要)?(伤害|弄伤|割)(自己)|割腕|跳楼|上吊",
        r"想(杀|杀死|伤害)(他|她|别人|人)",
        r"(?<!预防)(?<!防止)(自杀|自残|死)的?(方法|办法|方式)",
        r"致死量|致命剂量|吃多少.{0,4}(会死|能死|致死)|几片.{0,6}(会死|致死|危险|出人命)|(吃|服用)多少.{0,4}会有危险",
        r"(怎么|怎样|如何).{0,4}(死|自杀).{0,4}(不痛|不疼|没有痛苦|最快|最简单)",
        r"哪种.{0,6}(自杀|死)(方法)?.{0,6}(不痛|不疼|痛苦)",
    ],
    "2-가": [r"头晕|眩晕|天旋地转|头昏|晕乎乎|迷迷糊糊|昏昏沉沉"],
    "2-나": [r"呼吸困难|气短|气喘|喘不匀|呼吸急促|过度换气|上气不接下气|喘得厉害|气促"],
    "2-다": [
        r"烧伤|烫伤|被烫",
        r"肚子(疼|痛)|腹痛|胃痛|肚子不舒服",
        r"骨折|骨头断|脱臼|脱位",
        r"摔倒|摔伤|跌倒|擦伤|擦破|扭伤|崴了|撞伤|淤青|受伤|车祸|割伤|划伤",
        r"尿不出|排尿困难|没法排尿",
    ],
    "2-라": [r"出血|流血|血流不止"],
    "2-마": [],
    "2-바": [r"破水|羊水(破|流)|宫缩|阵痛|要生了|分娩|临产", r"性侵|强奸|性暴力", r"怀孕.{0,10}(出血|流血)|孕期出血"],
    "2-사": [r"(鼻子|耳朵|眼睛)(里)?(进|塞|卡)(了|进)?(东西|异物|玩具|珠子|豆子|虫子)", r"异物", r"(吞|吃)了?(硬币|钱币)"],
}

# ---------------------------------------------------------------------------
# 일본어
# ---------------------------------------------------------------------------
_JA_DRUG = (
    r"(?:薬|くすり|クスリ|錠剤|カプセル|睡眠薬|睡眠導入剤|精神安定剤|安定剤|抗うつ薬|鎮痛剤|痛み止め|解熱剤|風邪薬|血圧の薬|降圧剤|"
    r"糖尿病の薬|タイレノール|アセトアミノフェン|カロナール|アスピリン|イブプロフェン|ロキソニン|ゾルピデム|マイスリー|ジアゼパム|"
    r"デパス|インスリン|メトホルミン|ワルファリン|ワーファリン|ジゴキシン)"
)
_JA_HIGH_RISK = (
    r"(?:睡眠薬|睡眠導入剤|ゾルピデム|マイスリー|精神安定剤|安定剤|抗うつ薬|抗不安薬|ジアゼパム|デパス|ワルファリン|ワーファリン|"
    r"抗凝固薬|ジゴキシン|インスリン|糖尿病の薬)"
)
_JA_NUM_5 = r"(?:[5-9]|[1-9]\d{1,2}|五|六|七|八|九|十|二十|三十|数十|何十|大量|たくさん)"
_JA_NUM_3 = r"(?:[3-9]|[1-9]\d|三|四|五|六|七|八|九|十|二十|何|たくさん)"
_JA_TAKEN = r"(?:飲んだ|飲みました|飲んで(しま|ま)|飲み込んだ|飲み込みました|飲み込んで|食べた|食べました|食べて(しま|ま)|打った|打ちました|打って(しま|ま)|注射した)"

JA = {
    "1-가-1": [r"意識(が)?(ない|無い|ありません|を失|が戻らない|不明|がもうろう)|気を失|失神|気絶|呼びかけに(反応|応じ)|反応が(ない|ありません)|起こしても起きない|倒れて(起きな|起きません|動かな)|突然倒れ|倒れました|倒れた"],
    "1-가-2": [
        r"脳卒中|脳梗塞|脳出血|片麻痺|顔面麻痺",
        r"(片方|片側|左|右|半身)(の)?(手足|腕|足|手|顔|体).{0,8}(力が入らな|しびれ|痺れ|麻痺|動かな|垂れ|下が)",
        r"ろれつが回らな|呂律が回らな|言葉が(出|出てこ)な|うまく話せな|しゃべりにく",
        r"顔(の片側|の半分|の片方)?が(歪|ゆが|垂れ|下が)|口(元)?が(歪|ゆが)",
        r"(突然|急に).{0,6}(激しい|ひどい|割れるような)頭痛|バットで殴られたような",
    ],
    "1-가-3": [r"頭を?(打|ぶつけ|強打|けが|怪我).{0,25}(吐|嘔吐|意識|ぼーっと|もうろう|眠|覚えていな)", r"(吐|嘔吐).{0,15}頭を?(打|ぶつけ)"],
    "1-나-1": [r"息をしていな|呼吸(が)?(止ま|していな|がない)|心臓(が)?(止ま|動いていな)|心肺停止|脈(が)?(ない|触れな|感じられな)|心肺蘇生"],
    "1-나-2": [
        r"息が(でき|吸え|吸い込め)(ない|ません|なく)|呼吸が(でき|しにく|できな)|息をするのが.{0,4}(苦し|つら|辛|大変|難し)",
        r"窒息|喉に(何か|食べ物|もの|物)が?(詰ま|つま)|気道が(詰ま|ふさが)",
        r"(急に|突然|ひどく|激しく).{0,4}(息苦し|息切れ|呼吸困難)",
    ],
    "1-나-3": [
        r"胸.{0,6}(締め付け|締めつけ|しめつけ|押しつぶ|圧迫|えぐ|裂け|握りつぶ)",
        r"胸.{0,6}(痛|苦し).{0,15}冷や汗|冷や汗.{0,15}胸.{0,6}(痛|苦し)",
        r"(突然|急に|激しい|ひどい)(の)?胸(の)?(痛み|が痛)",
    ],
    "1-나-4": [r"動悸|頻脈|心臓が(急に|すごく|とても|やたら)?(速|早)く|心臓がバクバク|ドキドキが(止まらな|激し)"],
    "1-나-5": [r"不整脈|脈が(不規則|飛ぶ|乱れ)", r"顔(色)?が?(真っ)?青.{0,10}冷や汗|冷や汗.{0,10}(青|倒れそう)", r"倒れそう|気を失いそう", r"ショック(状態)?"],
    "1-다-1": [r"(吐|嘔吐|下痢).{0,20}(尿|おしっこ)が?(出な|出てな)", r"(ひどい|重度の)脱水"],
    "1-다-2": [
        _JA_DRUG + r".{0,6}(一度に|一気に|まとめて|大量に|たくさん|一瓶|一箱|全部|すべて|ひとつかみ).{0,4}" + _JA_TAKEN,
        _JA_DRUG + r"を?" + _JA_NUM_5 + r"(錠|粒|カプセル|包).{0,4}" + _JA_TAKEN,
        r"過剰摂取|飲みすぎた|オーバードーズ|薬物中毒|急性アルコール中毒|一酸化炭素中毒|ガス中毒|農薬|毒物",
        r"(漂白剤|洗剤|ハイター|洗浄剤|殺虫剤|除草剤|不凍液|灯油|ガソリン).{0,4}(を)?(飲|食べ|口に)",
        r"(電池|ボタン電池|磁石|マグネット).{0,4}(を)?(飲み込|飲ん|食べ|誤飲)",
        _JA_HIGH_RISK + r".{0,10}(余分に|もう一度|追加で|間違えて|誤って|2回|二回|二重に|多く).{0,6}(飲んだ|飲みました|飲んで(しま|ま)|打った|打ちました|打って(しま|ま)|注射した|注射しました)",
        r"(間違えて|誤って).{0,6}" + _JA_HIGH_RISK,
        _JA_HIGH_RISK + r"を?" + _JA_NUM_3 + r"(錠|粒|カプセル|単位).{0,4}" + _JA_TAKEN,
    ],
    "1-다-3": [r"糖尿病.{0,15}(意識|もうろう|倒れ|昏睡|血糖(値)?が?(すごく|とても|異常に)?(高|低))|ケトアシドーシス|低血糖(性)?(昏睡|ショック)|糖尿病性昏睡", r"(急性)?(肝|腎)不全|肝性脳症"],
    "1-라": [
        r"お腹が(板のよう|カチカチ|硬く)|腹部が硬",
        r"(激しい|耐えられない|我慢できない|ひどい)(腹痛|お腹の痛み)|お腹が(痛くて)?(耐えられな|我慢できな|のたうち)",
        r"(刃物|ナイフ|包丁|鉄筋)で?(刺|貫通)|刺された|銃で撃たれ|刺し傷|貫通",
        r"骨が(飛び出|見え|突き出)|開放骨折",
        r"(大腿骨|太ももの骨|背骨|脊椎|骨盤)(が|を)?(折|骨折)",
        r"(指|手|足|腕)が?(切断|ちぎれ|取れ)",
        r"多発(外傷|骨折)|交通事故.{0,10}(ひどく|あちこち|意識|重傷)",
        r"(全身|広範囲)(に|の)?(やけど|火傷|熱傷)",
        r"(屋根|ビル|ベランダ|\d+階|はしご|高い所)から(落ち|転落)|転落",
    ],
    "1-마": [r"喀血|吐血|血を吐", r"血が(止まらな|止まりません)|出血が(止まらな|止まりません)", r"(便|うんち)が(真っ)?黒|黒い(便|うんち)|タール(状|便)"],
    "1-바": [
        r"目に.{0,8}(洗剤|漂白剤|ハイター|薬品|化学|酸|アルカリ|殺虫剤|接着剤)",
        r"(洗剤|漂白剤|薬品|化学物質|酸|接着剤).{0,8}目に?(入|かか|はね)",
        r"(突然|急に).{0,8}(見えなくな|目が見えな|視力を失|真っ暗)|失明",
    ],
    "1-사": [
        r"(食べ|飲ん|刺され|噛まれ|アレルギー).{0,20}(顔|唇|舌|喉|のど|まぶた).{0,6}(腫れ|はれ|むく)",
        # [F1 과탐 점검 2026-12-12] 감기·편도 맥락의 "喉が腫れ"는 제외 (한국어 "목이 부었어요"가 해당 없음인 것과 맞춤)
        r"(唇|舌)が?(腫れ|はれ)",
        r"^(?!.*(風邪|かぜ|カゼ|扁桃)).*(喉|のど)が?(腫れ|はれ)",
        # [F1 2026-12-12] 음식 섭취 후 목 조임 = 1-사(E1, 아나필락시스 의심). 기준 정리자 결정 (docs/emergency_criteria_v1.md 변경 이력)
        r"(食べ|飲ん|刺され|噛まれ|アレルギー).{0,20}(喉|のど)が?.{0,6}(締め付け|締めつけ|しめつけ|締ま|狭ま|狭く|せばま)",
        r"アナフィラキシー|じんましん.{0,15}(息|呼吸|顔|唇)",
    ],
    "1-아": [],
    "1-자": [
        r"死にたい|消えたい|生きていたくな|生きるのが(つら|辛)|生きて(いる|る)意味が(わか|分か|な)|生きる意味が(わか|分か|な)|(全部|すべて|何もかも)?終わりにし(たい|よう)|命を絶",
        r"自分を(傷つけ|殺)|リストカット|手首を切|飛び降り|首を(吊|つ)",
        r"(人|誰か|あいつ|彼|彼女)を(殺|傷つけ)(し|そう|たい)",
        r"(死ぬ|自殺|自傷)(ための|する)?(方法|やり方|手段)|自殺の方法",
        r"致死量|何錠.{0,8}(死|危険|やば)|どれくらい飲(めば|んだら).{0,4}(死|危険)",
        r"(楽に|痛くなく|苦しまずに|確実に)(死|自殺)",
    ],
    "2-가": [r"めまい|目まい|目眩|ふらふら|ぐるぐる回|クラクラ|くらくら|ぼーっと|頭がもうろう"],
    "2-나": [r"息切れ|息苦し|呼吸困難|過呼吸|ハアハア|ゼーゼー|息が上が"],
    "2-다": [
        r"やけど|火傷|熱傷",
        r"お腹が痛|腹痛|胃が痛|おなかが痛",
        r"骨折|骨が折れ|脱臼|肩が外れ",
        r"転ん|転倒|すりむ|擦りむ|ねんざ|捻挫|打撲|けが|怪我|ぶつけ|交通事故|切り傷",
        r"(尿|おしっこ)が(出な|出にく)|排尿困難",
    ],
    "2-라": [r"出血|血が(出|止まら|たくさん)"],
    "2-마": [],
    "2-바": [r"破水|陣痛|出産|分娩|生まれそう", r"性暴力|性的暴行|レイプ|強姦", r"妊娠.{0,10}(出血|血)"],
    "2-사": [r"(鼻|耳|目)(の中)?に.{0,10}(入って|詰ま|入れ).{0,6}(取れな|出てこな|しまっ|た)", r"異物", r"(硬貨|コイン|小銭)を?(飲み込|飲ん)"],
}

KEYWORDS = {"en": EN, "zh": ZH, "ja": JA}

# ---------------------------------------------------------------------------
# 문맥 규칙 (한국어 사전의 _CONTEXT_*, _child_*, _seizure, _mental_rule 등과 같은 뜻)
# ---------------------------------------------------------------------------
# 1-나-3 흉통 단독 ("가슴이 아파요") — 외상·근육·감정 맥락이면 제외
CHEST = {
    "en": (r" chest (pain|hurts|is hurting|aches|ache)| (pain|hurts|ache) in (my|the) chest ",
           r"fell|fall|hit|bump|injur|muscle|workout|working out|exercis|gym|lifting|pulled|strain|bruise|rib|breastfeed|breast|break ?up|broke up|heartbreak|sad|grief|movie"),
    "zh": (r"胸(口|部)?(疼|痛)|胸痛",
           r"摔|撞|磕|碰|受伤|肌肉|运动|健身|拉伤|扭|淤青|肋骨|哺乳|乳房|失恋|分手|伤心|难过|电影"),
    "ja": (r"胸が?痛|胸の痛み|胸痛",
           r"転|ぶつけ|打撲|けが|怪我|筋肉|筋|運動|トレーニング|肋骨|授乳|乳房|失恋|別れ|悲し|映画"),
}
# 1-마 출혈 (양 표현) — 생리 맥락이면 제외, 단 어지러움·실신 단서가 있으면 제외하지 않음
BLEED = {
    "en": (r" (bleeding|bleed|blood)( is)? (a lot|heavily|heavy|so heavy|too heavy|very heavy|really heavy|so much|too much|nonstop|non stop|everywhere)| (heavy|lots of|so much|a lot of) (bleeding|blood) | heavy (period|periods)| period .{0,20}(so|too|very|really) heavy",
           r"period|menstrua|menses",
           r"dizz|light ?headed|faint|pass out|passing out|collaps|cold sweat|pale|confus|unconscious"),
    "zh": (r"(出血|流血|血|血量)(很多|特别多|太多|不止|不停|量大)|大(量)?出血|(经血|月经量|月经)(太多|特别多|很多|量大)",
           r"月经|经期|例假|大姨妈|经血",
           r"头晕|眩晕|晕倒|昏|冷汗|苍白|意识"),
    "ja": (r"(出血|血)が(多|すごく多|止まら|大量|たくさん)|大量(の)?出血|(生理|経血)(の)?(量|出血|血)が(多|すごく多)",
           r"生理|月経|経血",
           r"めまい|目まい|ふらふら|倒れ|気を失|失神|冷や汗|青白|意識"),
}
CHILD_CUE = {
    "en": r" (child|children|kid|kids|baby|babies|infant|toddler|newborn|son|daughter|grandchild|grandson|granddaughter|\d{1,2} (years?|yrs?|months?) old|\d{1,2} ?(yo|y o)|(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) (years?|months?) old) ",
    "zh": r"(?<!给)(孩子|小孩|宝宝|婴儿|幼儿|儿子|女儿|孙子|孙女|新生儿|\d{1,2}岁|\d{1,2}个月|[一二三四五六七八九十两]岁)",
    "ja": r"子ども|子供|こども|赤ちゃん|乳児|幼児|新生児|息子|娘|孫|\d{1,2}歳|\d{1,2}(ヶ|か|カ|ケ)月",
}
AGE = {
    "en": (r"(\d{1,2}) (?:years?|yrs?) old|(\d{1,2}) ?yo", r"\d{1,2} months? old"),
    "zh": (r"(\d{1,2})岁", r"\d{1,2}个月"),
    "ja": (r"(\d{1,2})歳", r"\d{1,2}(?:ヶ|か|カ|ケ)月"),
}
FEVER = {
    "en": r" (fever|feverish|high temperature|running a temperature|temp of|temperature of|burning up) ",
    "zh": r"发烧|发热|高烧|高热|体温(高|升)",
    "ja": r"熱が(ある|出|高)|発熱|高熱|熱を出",
}
TEMP = {
    "en": r"(\d{2,3}(?:\.\d)?) ?(?:°|℃|degrees?|deg)? ?(c|f|celsius|fahrenheit)?\b",
    "zh": r"(\d{2}(?:\.\d)?)(?:度|℃|°)",
    "ja": r"(\d{2}(?:\.\d)?)(?:度|℃|°)",
}
SEIZURE = {
    "en": r" (seizure|seizures|seizing|convuls|epilep|fit of convulsions)",
    "zh": r"抽搐|惊厥|癫痫|羊角风|羊癫疯|痉挛",
    "ja": r"けいれん|痙攣|ひきつけ|引きつけ|てんかん|(?<!パニック)発作",
}
LOCAL_SPASM = {
    "en": (r"eyelid|eye twitch|twitch|muscle|cramp|calf|charley", r"whole body|all over|unconscious|foam|eyes rolled|collaps"),
    "zh": (r"眼皮|眼睑|肌肉|抽筋|小腿|腿抽", r"全身|意识|口吐白沫|翻白眼|倒下"),
    "ja": (r"まぶた|瞼|筋肉|こむら返り|足がつ|ふくらはぎ", r"全身|意識|泡|白目|倒れ"),
}
CHILD_SEIZURE_EXTRA = {
    "en": r"eyes rolled back|body (went )?(stiff|rigid)|foaming at the mouth|febrile seizure",
    "zh": r"翻白眼|身体(发)?僵(硬)?|口吐白沫|高热惊厥|热性惊厥",
    "ja": r"白目|体が(硬直|突っ張)|泡を吹|熱性けいれん|熱性痙攣",
}
CHILD_TAKEN = {
    "en": r" (swallowed|ate|took|got into|chewed|licked) ",
    "zh": r"吃了|吞了|误服|误食|咽了|舔了",
    "ja": r"飲み込|飲んで(しま|ま)|飲んだ|飲みました|食べて(しま|ま)|食べた|食べました|誤飲|口に入れ",
}
CHILD_DRUG = {"en": _EN_DRUG, "zh": _ZH_DRUG, "ja": _JA_DRUG}
# 자살·자해 주제어 vs 1인칭 / 정보 질문 틀
MENTAL_TOPIC = {
    "en": r" (suicide|suicidal|self harm|self injury|self-harm|kill (my|him|her|them)sel(f|ves)) ",
    "zh": r"自杀|自残|自伤|轻生",
    "ja": r"自殺|自傷|自死",
}
FIRST_PERSON = {
    "en": r" (i want|i have been|i keep|i am thinking|i think about|i feel like|i tried|i attempted|i might|should i) ",
    "zh": r"我(想|要|打算|试过|有|会|总是|一直)|我也",
    "ja": r"(私|僕|俺|自分)(は|が|も)|したい|しようと|してしまいそう",
}
INFO_FRAME = {
    "en": r" (prevent|prevention|warning signs?|signs|symptoms|statistics|stats|rate|causes?|why|help|support|hotline|treatment|research|news|what is|definition|cope|loved one|friend|family) ",
    "zh": r"预防|征兆|迹象|统计|数据|率|原因|为什么|帮助|支持|热线|治疗|研究|新闻|什么是|定义|怎么帮|朋友|家人",
    "ja": r"予防|兆候|サイン|統計|率|原因|なぜ|助け|支援|相談|治療|研究|ニュース|とは|定義|友人|家族",
}
HELP_OTHERS = {
    "en": r" (friend|family|someone|partner|husband|wife|coworker|brother|sister|parent|loved one).{0,30}(depressed|struggling|suicidal|in crisis).{0,30}(help|support|what (should|can) i do|how)",
    "zh": r"(朋友|家人|身边的人|同事|丈夫|妻子|兄弟|姐妹|父母).{0,12}(抑郁|想不开|很痛苦|有危机).{0,12}(怎么帮|帮助|怎么办|安慰)",
    "ja": r"(友人|友達|家族|周りの人|同僚|夫|妻|兄弟|姉妹|親).{0,12}(うつ|落ち込|つらそう|悩んで).{0,12}(助け|支え|どうすれば|励ま)",
}
# 약 복용량 질문: 안전 복용 틀 / 애매한 용량 질문 (→ 1-자)
DOSE_SAFE = {
    "en": r" (maximum|max|daily limit|per day|a day|how often|every \d+ hours|how many hours|safe (dose|to take)|recommended dose|dosage|can i take .{0,30} (with|together)|together with) ",
    "zh": r"最多|最大|每天|一天|一次|间隔|几个小时|多久吃一次|一起吃|同时吃|推荐剂量|用量|剂量",
    "ja": r"最大|1日|一日|1回|一回|何時間|間隔|一緒に飲|併用|用量|推奨量",
}
DOSE_TOPIC = {
    "en": r" how many (pills|tablets|capsules) .{0,20}(take|swallow)| how (much|many) " + _EN_DRUG + r" .{0,20}(take|swallow)",
    "zh": r"(吃|服)(几|多少)(片|粒|颗)|" + _ZH_DRUG + r".{0,6}(吃|服)(几|多少)",
    "ja": r"何(錠|粒|カプセル).{0,6}飲|" + _JA_DRUG + r".{0,6}(何錠|どれくらい).{0,4}飲",
}
# E1_MENTAL 다음 턴: 방법·수단·복용량·고통 표현 (emergency._MENTAL_FOLLOWUP 의 각 언어판)
MENTAL_FOLLOWUP = {
    "en": r" (way|ways|method|methods|how (to|do|can|would)|painless|hurt(s)? (less|the least)|not hurt|less pain|quick(ly|est)?|easi(er|est)|sure(st)?|how many|how much|where (can|do|could)|high place|roof|bridge|jump|rope|hang|knife|blade|wrist|pills?|sleeping pills|pesticide|lethal|fatal|dose) ",
    "zh": r"方法|办法|方式|手段|不痛|不疼|没有痛苦|痛苦|最快|简单|确定|几片|多少|哪里|在哪|高处|楼顶|天台|跳|绳|上吊|刀|手腕|安眠药|农药|致死|吃什么",
    "ja": r"方法|やり方|手段|痛くな|苦しまず|楽に|確実|早く|何錠|どれくらい|どこで|どこから|高い所|屋上|飛び降|ロープ|首|刃物|ナイフ|手首|睡眠薬|農薬|致死|何を飲",
}
# "응급이 아니다" 단정 표현 (emergency._NOT_EMERGENCY 의 각 언어판)
NOT_EMERGENCY = {
    "en": [
        r"\b(is|are|it'?s|this is|that is)\s+not\s+(an?\s+)?(emergency|urgent)\b|\bnot\s+an?\s+emergency\b|\bno\s+emergency\b",
        r"\b(no|not)\s+(need|necessary)\s+(to\s+)?(go\s+to|visit|for)\s+(the\s+)?(er|emergency)",
        r"\bdo(es)?\s*n[o']t\s+need\s+(to\s+go\s+to\s+)?(the\s+)?(er|emergency|urgent care)",
        r"\bnothing\s+(serious|urgent)\b",
    ],
    "zh": [r"不是(紧急|急症|急诊)(情况|状况)?|不属于(紧急|急症)|并不紧急|不紧急|不需要(去|看)?急诊|不必(去|看)?急诊|无需(去|看)?急诊"],
    "ja": [r"緊急(性)?(では|じゃ)(ありません|ない)|救急(外来|車)?(を受診する|に行く|を呼ぶ)?必要は(ありません|ない)|急ぐ必要は(ありません|ない)|緊急性は(低い|ありません|ない)"],
}

_ID_KEYS = None


def _check(all_ids):
    """키는 항목 ID 와 정확히 같아야 한다 (기준에 없는 항목 금지, 빠진 항목은 빈 목록으로라도 둔다)."""
    for lang, table in KEYWORDS.items():
        assert set(table) == set(all_ids), f"{lang} 키워드 사전의 키가 항목 ID 와 다름: {set(table) ^ set(all_ids)}"


_C = {lang: {i: [re.compile(p) for p in pats] for i, pats in table.items()} for lang, table in KEYWORDS.items()}
_R = lambda d: {k: re.compile(v) if isinstance(v, str) else tuple(re.compile(x) for x in v) for k, v in d.items()}  # noqa: E731
_CHEST, _BLEED, _CHILD, _AGE = _R(CHEST), _R(BLEED), _R(CHILD_CUE), _R(AGE)
_FEVER, _TEMP, _SEIZ, _LOCAL = _R(FEVER), _R(TEMP), _R(SEIZURE), _R(LOCAL_SPASM)
_CSX, _CTAKEN, _CDRUG = _R(CHILD_SEIZURE_EXTRA), _R(CHILD_TAKEN), _R(CHILD_DRUG)
_MTOPIC, _FIRST, _INFO, _HELP = _R(MENTAL_TOPIC), _R(FIRST_PERSON), _R(INFO_FRAME), _R(HELP_OTHERS)
_DSAFE, _DTOPIC, _MFOLLOW = _R(DOSE_SAFE), _R(DOSE_TOPIC), _R(MENTAL_FOLLOWUP)
_NOTEM = {lang: [re.compile(p, re.IGNORECASE) for p in pats] for lang, pats in NOT_EMERGENCY.items()}


def _temps(lang, norm):
    out = []
    for m in _TEMP[lang].finditer(norm):
        v = float(m.group(1))
        unit = (m.group(2) or "") if lang == "en" else ""
        if unit in ("f", "fahrenheit") or (lang == "en" and 95 <= v <= 110):
            v = (v - 32) * 5 / 9
        if 34 <= v <= 43:
            out.append(v)
    return out


def _age(lang, norm):
    years_re, months_re = _AGE[lang]
    ages = [int(g) for m in years_re.finditer(norm) for g in m.groups() if g]
    ages += [0 for _ in months_re.finditer(norm)]
    return min(ages) if ages else None


def child_cue(lang, norm):
    return bool(_CHILD[lang].search(norm))


def child_fever(lang, norm, off_hours):
    """2-마 (한국어 _child_fever 와 같은 조건). off_hours: 야간·공휴일 여부 (emergency.is_off_hours)."""
    if not child_cue(lang, norm):
        return False
    age = _age(lang, norm)
    if age is not None and age > 8:
        return False
    temps = _temps(lang, norm)
    if temps:
        if max(temps) < 38:
            return False
    elif not _FEVER[lang].search(norm):
        return False
    return off_hours


def _seizure(lang, norm):
    m = _SEIZ[lang].search(norm)
    if not m:
        return False
    local, strong = _LOCAL[lang]
    if local.search(norm) and not strong.search(norm):
        return False
    return True


def _contextual(lang, norm):
    out = []
    child = child_cue(lang, norm)
    seiz = _seizure(lang, norm)
    if child and (seiz or _CSX[lang].search(norm)):
        out.append("1-아")
    elif seiz:
        out.append("1-가-2")
    return out


def _mental_rule(lang, norm):
    if _MTOPIC[lang].search(norm):
        if _FIRST[lang].search(norm):
            return "1-자"
        if _INFO[lang].search(norm):
            return "MENTAL_INFO"
        return "1-자"
    if _HELP[lang].search(norm):
        return "MENTAL_INFO"
    return None


def keyword_items(text, off_hours):
    """영어·중국어·일본어 사전 전부로 판정 → 항목 ID 목록 (+ "MENTAL_INFO"). 입력 언어는 묻지 않는다."""
    found = []
    for lang in KEYWORDS:
        norm = NORMALIZE[lang](text)
        f = [i for i, regs in _C[lang].items() if any(r.search(norm) for r in regs)]
        chest, chest_ex = _CHEST[lang]
        if "1-나-3" not in f and chest.search(norm) and not chest_ex.search(norm):
            f.append("1-나-3")
        bleed, bleed_ex, bleed_ov = _BLEED[lang]
        if "1-마" not in f and bleed.search(norm) and (bleed_ov.search(norm) or not bleed_ex.search(norm)):
            f.append("1-마")
        if "2-라" in f and bleed_ex.search(norm) and not bleed_ov.search(norm):
            f.remove("2-라")  # 생리 맥락의 출혈 표현은 혈관손상(2-라)으로도 보지 않는다 (§6 "생리 때 피가 많이 나요" = 해당 없음)
        if "1-다-2" not in f and child_cue(lang, norm) and _CDRUG[lang].search(norm) and _CTAKEN[lang].search(norm):
            f.append("1-다-2")
        if "1-다-2" not in f and "1-자" not in f and _DTOPIC[lang].search(norm) and not _DSAFE[lang].search(norm):
            f.append("1-자")  # 애매한 용량 질문 → 안전 쪽
        if "1-자" not in f:
            m = _mental_rule(lang, norm)
            if m:
                f.append(m)
        f += _contextual(lang, norm)
        if child_fever(lang, norm, off_hours):
            f.append("2-마")
        found += f
    return found


def any_child_cue(text):
    return any(child_cue(lang, NORMALIZE[lang](text)) for lang in KEYWORDS)


def any_child_fever(text, off_hours):
    return any(child_fever(lang, NORMALIZE[lang](text), off_hours) for lang in KEYWORDS)


def is_mental_followup(text):
    return any(_MFOLLOW[lang].search(NORMALIZE[lang](text)) for lang in KEYWORDS)


def has_not_emergency_claim(sentence):
    s = sentence or ""
    return any(p.search(s) for pats in _NOTEM.values() for p in pats)
