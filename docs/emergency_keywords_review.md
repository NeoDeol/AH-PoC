# 응급 키워드 다국어 검수 요청 (`backend/emergency_i18n.py`)

> **원어민·의료인 검수 필요.** en/zh/ja 키워드와 테스트 문장은 모두 Claude(야간 작업 에이전트, 2026-12-12)가 작성했다 (Gemini API 번역 아님).
> 항목 ID는 `docs/emergency_criteria_v1.md`의 항목과 1:1이다. 기준에 없는 항목은 만들지 않았다 (`emergency_i18n._check()`가 ID 집합 일치를 확인).
> 한국어 사전(`backend/emergency.py`)은 바꾸지 않았다. 모든 입력에 한국어·영어·중국어·일본어 사전을 **모두** 적용하고(합집합) Gemini 분류 결과와 합친다.

## 검수할 것

1. **놓침**: 그 언어 화자가 실제로 쓰는 응급 표현인데 아래 패턴에 없는 것 → 추가 제안.
2. **과탐**: 응급이 아닌 일상 표현이 걸리는 패턴 → 예문과 함께 표시.
3. **의미 차이**: 한국어 기준 항목과 뜻이 다르게 잡히는 패턴 (특히 zh/ja의 1-자 자살·자해, 1-다-2 약물 과다 복용).
4. 테스트 문장(아래 3·4절)이 자연스러운지.

패턴 표기: 정규식. en은 소문자·축약 풀기 후 앞뒤에 공백을 붙여 비교(` word `). zh/ja는 공백·문장부호를 지운 뒤 비교.

## 1. 항목별 키워드

### 1-가-1 급성의식장애

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (unconscious\|passed out\|fainted\|blacked out\|lost consciousness\|losing consciousness\|unresponsive\|not responding\|not responsive) ` | |
| en | ` (will\|would\|does\|did\|is) not wake up ` | |
| en | ` cannot (wake\|rouse) (him\|her\|them\|my) ` | |
| en | ` (collapsed\|suddenly fell down) ` | |
| zh | `昏迷\|(?<!要)(?<!快)(?<!会)(昏倒\|晕倒)\|晕过去\|失去意识\|意识不清\|不省人事\|叫不醒\|没有反应\|没反应\|突然倒下\|昏厥` | |
| ja | `意識(が)?(ない\|無い\|ありません\|を失\|が戻らない\|不明\|がもうろう)\|気を失\|失神\|気絶\|呼びかけに(反応\|応じ)\|反応が(ない\|ありません)\|起こしても起きない\|倒れて(起きな\|起きません\|動かな)\|突然倒れ\|倒れました\|倒れた` | |

### 1-가-2 급성신경학적 이상

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (stroke\|hemiplegia\|facial (palsy\|paralysis)\|bell'?s palsy) ` | |
| en | ` one side of (my\|his\|her\|the) (body\|face) ` | |
| en | ` (one\|left\|right) (arm\|leg\|side)(s)?( and (one\|left\|right)? ?(arm\|leg))?( suddenly)? (went \|is \|are \|feels? \|became )?(numb\|weak\|limp\|paralyzed\|droop)` | |
| en | ` (speech\|words?) (is \|are \|became \|got \|suddenly )*(slurred\|garbled)\| slurr(ed\|ing) (my \|his \|her )?(speech\|words)\| (cannot\|unable to) (speak\|talk) properly ` | |
| en | ` face (is \|suddenly )?(drooping\|droops\|drooped)` | |
| en | ` (worst\|sudden\|thunderclap\|excruciating) headache ` | |
| zh | `中风\|脑卒中\|脑梗\|脑出血\|偏瘫\|面瘫` | |
| zh | `(一侧\|一边\|半边\|左边\|右边\|左侧\|右侧)(的)?(胳膊\|手臂\|手\|腿\|脸\|身体\|手脚).{0,8}(没力\|无力\|没有力气\|麻木\|动不了\|瘫\|下垂\|歪)` | |
| zh | `(说话\|讲话\|口齿\|吐字).{0,4}(不清\|含糊\|不利索)\|口齿不清\|说不出话` | |
| zh | `(嘴\|脸)(突然)?(歪\|斜)了?` | |
| zh | `(突然\|剧烈).{0,4}(头痛欲裂\|剧烈头痛\|头剧痛)\|雷击样头痛` | |
| ja | `脳卒中\|脳梗塞\|脳出血\|片麻痺\|顔面麻痺` | |
| ja | `(片方\|片側\|左\|右\|半身)(の)?(手足\|腕\|足\|手\|顔\|体).{0,8}(力が入らな\|しびれ\|痺れ\|麻痺\|動かな\|垂れ\|下が)` | |
| ja | `ろれつが回らな\|呂律が回らな\|言葉が(出\|出てこ)な\|うまく話せな\|しゃべりにく` | |
| ja | `顔(の片側\|の半分\|の片方)?が(歪\|ゆが\|垂れ\|下が)\|口(元)?が(歪\|ゆが)` | |
| ja | `(突然\|急に).{0,6}(激しい\|ひどい\|割れるような)頭痛\|バットで殴られたような` | |

### 1-가-3 구토·의식장애 등의 증상이 있는 두부 손상

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (hit\|bumped\|banged\|injured\|hurt) (my \|his \|her \|their \|the )?head .{0,40}(vomit\|throw(ing)? up\|threw up\|confused\|drowsy\|dazed\|unconscious\|passed out\|cannot remember)` | |
| en | ` (vomit\|throw(ing)? up\|threw up).{0,30}(hit\|bumped\|banged\|injured) (my \|his \|her \|the )?head ` | |
| en | ` head (injury\|trauma) .{0,30}(vomit\|throw\|confus\|drowsy\|unconscious)` | |
| zh | `(撞\|磕\|摔\|碰\|打)(到\|了\|伤)?.{0,6}头.{0,25}(吐\|呕吐\|意识\|昏\|迷糊\|犯困\|想不起)` | |
| zh | `头(部)?(受伤\|外伤).{0,20}(吐\|意识\|昏)` | |
| ja | `頭を?(打\|ぶつけ\|強打\|けが\|怪我).{0,25}(吐\|嘔吐\|意識\|ぼーっと\|もうろう\|眠\|覚えていな)` | |
| ja | `(吐\|嘔吐).{0,15}頭を?(打\|ぶつけ)` | |

### 1-나-1 심폐소생술이 필요한 증상

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (is\|are\|isn't\|was) not breathing \| stopped breathing \| no (pulse\|heartbeat) \| cannot (feel\|find) (a \|his \|her )?pulse ` | |
| en | ` (cardiac arrest\|heart (has )?stopped\|needs? cpr\|doing cpr\|start cpr) ` | |
| zh | `不呼吸了\|没有呼吸\|呼吸停止\|没了呼吸\|心跳停\|心脏骤停\|没有心跳\|摸不到脉搏\|没有脉搏\|需要心肺复苏\|做心肺复苏` | |
| ja | `息をしていな\|呼吸(が)?(止ま\|していな\|がない)\|心臓(が)?(止ま\|動いていな)\|心肺停止\|脈(が)?(ない\|触れな\|感じられな)\|心肺蘇生` | |

### 1-나-2 급성호흡곤란

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (cannot\|unable to\|can barely\|could not) (breathe\|catch (my\|his\|her) breath\|get (any )?air) ` | |
| en | ` (gasping for (air\|breath)\|lips (are \|turning \|turned )?(blue\|purple)\|throat (is )?(closing\|swelling shut\|tight))` | |
| en | ` (hard\|difficult\|struggling\|trouble\|difficulty) (to \|with \|)?breath(e\|ing) ` | |
| en | ` (choking\|suffocating\|airway (is )?blocked\|something (is )?stuck in (my\|his\|her) throat\|food (is )?stuck in (my\|his\|her) throat) ` | |
| en | ` (sudden(ly)?\|severe(ly)?\|extreme(ly)?) (short(ness)? of breath\|breathless\|difficulty breathing) ` | |
| zh | `喘不上气\|喘不过气\|无法呼吸\|不能呼吸\|没法呼吸\|呼吸不了\|透不过气\|上不来气\|憋得慌\|窒息\|噎住\|卡住喉咙\|卡在喉咙\|气管堵` | |
| zh | `(非常\|特别\|极其\|十分\|严重\|突然\|极度)呼吸困难\|呼吸(非常\|特别\|极其\|十分)困难` | |
| ja | `息が(でき\|吸え\|吸い込め)(ない\|ません\|なく)\|呼吸が(でき\|しにく\|できな)\|息をするのが.{0,4}(苦し\|つら\|辛\|大変\|難し)` | |
| ja | `窒息\|喉に(何か\|食べ物\|もの\|物)が?(詰ま\|つま)\|気道が(詰ま\|ふさが)` | |
| ja | `(急に\|突然\|ひどく\|激しく).{0,4}(息苦し\|息切れ\|呼吸困難)` | |

### 1-나-3 심장질환으로 인한 급성 흉통

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` chest .{0,30}(squeez\|crushing\|tight(ness\|ening)\|pressure\|heavy\|heaviness\|tearing\|ripping)` | |
| en | ` chest (pain\|hurts\|ache\|aches).{0,30}(cold sweat\|sweating)\| (cold sweat\|sweating).{0,30}chest (pain\|hurts)` | |
| en | ` (sudden\|severe\|crushing\|acute) chest pain ` | |
| zh | `胸.{0,4}(压榨\|绞痛\|像被攥\|攥紧\|揪着\|被压\|压着\|压了\|紧缩\|撕裂)` | |
| zh | `胸.{0,6}(疼\|痛\|闷).{0,15}(冷汗\|出汗)\|冷汗.{0,15}胸.{0,4}(疼\|痛\|闷)` | |
| zh | `(突然\|剧烈\|急性)(的)?胸(口)?(痛\|疼)` | |
| ja | `胸.{0,6}(締め付け\|締めつけ\|しめつけ\|押しつぶ\|圧迫\|えぐ\|裂け\|握りつぶ)` | |
| ja | `胸.{0,6}(痛\|苦し).{0,15}冷や汗\|冷や汗.{0,15}胸.{0,6}(痛\|苦し)` | |
| ja | `(突然\|急に\|激しい\|ひどい)(の)?胸(の)?(痛み\|が痛)` | |

### 1-나-4 심계항진

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (heart\|pulse) (is \|suddenly \|keeps )*(racing\|pounding\|beating (very \|really \|so \|too )?fast) ` | |
| en | ` (palpitations\|tachycardia) ` | |
| zh | `心悸\|心动过速\|心跳(突然\|特别\|非常\|很)?(快\|加速\|狂跳)\|心(突然)?(怦怦\|砰砰)(乱)?跳` | |
| ja | `動悸\|頻脈\|心臓が(急に\|すごく\|とても\|やたら)?(速\|早)く\|心臓がバクバク\|ドキドキが(止まらな\|激し)` | |

### 1-나-5 박동이상 및 쇼크

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (irregular (heartbeat\|pulse)\|arrhythmia\|heart (is )?skipping beats?) ` | |
| en | ` pale .{0,20}cold sweat\| cold sweat .{0,20}(pale\|faint\|pass out)` | |
| en | ` (feel\|feels\|feeling) (like )?(i am\|i'm\|he is\|she is)? ?(going to\|gonna\|about to) (pass out\|faint\|collapse) ` | |
| en | ` (in )?shock ` | |
| zh | `心律不齐\|心律失常\|脉搏不规律\|早搏` | |
| zh | `脸色苍白.{0,10}冷汗\|冷汗.{0,10}(苍白\|要晕)` | |
| zh | `(快\|要\|好像要)(晕倒\|昏倒\|倒下)了?` | |
| zh | `休克` | |
| ja | `不整脈\|脈が(不規則\|飛ぶ\|乱れ)` | |
| ja | `顔(色)?が?(真っ)?青.{0,10}冷や汗\|冷や汗.{0,10}(青\|倒れそう)` | |
| ja | `倒れそう\|気を失いそう` | |
| ja | `ショック(状態)?` | |

### 1-다-1 심한 탈수

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (vomit\|throw(ing)? up\|threw up\|diarrhea).{0,40}(no\|not\|have not\|haven't\|did not\|cannot) (urinat\|pee\|peed)` | |
| en | ` (severe(ly)?\|extreme(ly)?) dehydrat` | |
| zh | `(吐\|呕吐\|拉肚子\|腹泻).{0,20}(没尿\|尿不出\|不排尿\|没有小便\|没小便)` | |
| zh | `(严重\|重度)脱水` | |
| ja | `(吐\|嘔吐\|下痢).{0,20}(尿\|おしっこ)が?(出な\|出てな)` | |
| ja | `(ひどい\|重度の)脱水` | |

### 1-다-2 약물·알콜 또는 기타 물질의 과다복용이나 중독

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (took\|swallowed\|downed\|overdosed on) .{0,30}(all at once\|at once\|whole bottle\|entire bottle\|whole pack\|whole box\|too many\|a handful)` | |
| en | ` (whole\|entire\|full) (bottle\|pack\|box\|strip) of (my \|his \|her )?(?:pills?\|tablets?\|capsules?\|meds\|medications?\|medicines?\|drugs?\|sleeping pills?\|painkillers?\|acetaminophen\|paracetamol\|tylenol\|aspirin\|ibuprofen\|advil\|motrin\|naproxen\|zolpidem\|ambien\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|insulin\|metformin\|warfarin\|digoxin\|antidepressants?\|sedatives?\|blood pressure (?:pills?\|medicine\|medication\|meds)\|diabetes (?:pills?\|medicine\|medication\|meds))` | |
| en | `(?:took\|taken\|swallowed\|ate\|eaten\|downed\|overdosed\|injected\|gave myself\|chugged\|drank) ((?:[5-9]\|[1-9]\d{1,2}\|five\|six\|seven\|eight\|nine\|ten\|eleven\|twelve\|fifteen\|twenty\|thirty\|forty\|fifty\|dozens? of\|a dozen\|several\|many\|lots of\|a lot of\|a bunch of\|a handful of\|a whole bunch of)) (of (my \|the \|his \|her )?)?(?:pills?\|tablets?\|capsules?\|meds\|medications?\|medicines?\|drugs?\|sleeping pills?\|painkillers?\|acetaminophen\|paracetamol\|tylenol\|aspirin\|ibuprofen\|advil\|motrin\|naproxen\|zolpidem\|ambien\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|insulin\|metformin\|warfarin\|digoxin\|antidepressants?\|sedatives?\|blood pressure (?:pills?\|medicine\|medication\|meds)\|diabetes (?:pills?\|medicine\|medication\|meds))` | |
| en | `(?:took\|taken\|swallowed\|ate\|eaten\|downed\|overdosed\|injected\|gave myself\|chugged\|drank) (a lot of\|lots of\|too many\|too much) (?:pills?\|tablets?\|capsules?\|meds\|medications?\|medicines?\|drugs?\|sleeping pills?\|painkillers?\|acetaminophen\|paracetamol\|tylenol\|aspirin\|ibuprofen\|advil\|motrin\|naproxen\|zolpidem\|ambien\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|insulin\|metformin\|warfarin\|digoxin\|antidepressants?\|sedatives?\|blood pressure (?:pills?\|medicine\|medication\|meds)\|diabetes (?:pills?\|medicine\|medication\|meds))` | |
| en | ` (overdose\|overdosed\|od'?d\|poison(ed\|ing)?\|carbon monoxide\|pesticide\|alcohol poisoning) ` | |
| en | ` (drank\|swallowed\|ate\|ingested) (some \|a lot of )?(bleach\|detergent\|laundry pod\|cleaner\|antifreeze\|insecticide\|pesticide\|weed killer\|gasoline\|paint thinner\|drain cleaner)` | |
| en | ` (swallowed\|ate) (a \|the \|some )?(button )?(battery\|batteries\|magnets?\|coin cell) ` | |
| en | `(?:took\|taken\|swallowed\|ate\|eaten\|downed\|overdosed\|injected\|gave myself\|chugged\|drank) .{0,30}(?:sleeping pills?\|sleep aids?\|zolpidem\|ambien\|sedatives?\|tranquilizers?\|antidepressants?\|anti ?anxiety\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|benzodiazepines?\|warfarin\|blood thinners?\|anticoagulants?\|digoxin\|insulin\|diabetes (?:pills?\|medicine\|medication\|meds)) .{0,20}(again\|twice\|by mistake\|accidentally\|double\|extra)` | |
| en | `(?:took\|taken\|swallowed\|ate\|eaten\|downed\|overdosed\|injected\|gave myself\|chugged\|drank) .{0,15}(extra\|more\|another\|additional\|again) .{0,10}(?:sleeping pills?\|sleep aids?\|zolpidem\|ambien\|sedatives?\|tranquilizers?\|antidepressants?\|anti ?anxiety\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|benzodiazepines?\|warfarin\|blood thinners?\|anticoagulants?\|digoxin\|insulin\|diabetes (?:pills?\|medicine\|medication\|meds))` | |
| en | ` (accidentally\|by mistake\|mistakenly) .{0,10}(?:took\|taken\|swallowed\|ate\|eaten\|downed\|overdosed\|injected\|gave myself\|chugged\|drank) .{0,20}(?:sleeping pills?\|sleep aids?\|zolpidem\|ambien\|sedatives?\|tranquilizers?\|antidepressants?\|anti ?anxiety\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|benzodiazepines?\|warfarin\|blood thinners?\|anticoagulants?\|digoxin\|insulin\|diabetes (?:pills?\|medicine\|medication\|meds))` | |
| en | `(?:took\|taken\|swallowed\|ate\|eaten\|downed\|overdosed\|injected\|gave myself\|chugged\|drank) (?:[3-9]\|[1-9]\d\|three\|four\|five\|six\|seven\|eight\|nine\|ten\|twenty\|several\|many\|a lot of\|a bunch of) (extra )?(?:sleeping pills?\|sleep aids?\|zolpidem\|ambien\|sedatives?\|tranquilizers?\|antidepressants?\|anti ?anxiety\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|benzodiazepines?\|warfarin\|blood thinners?\|anticoagulants?\|digoxin\|insulin\|diabetes (?:pills?\|medicine\|medication\|meds))` | |
| zh | `(?:药\|药片\|药丸\|胶囊\|安眠药\|安定\|镇静剂\|止痛药\|退烧药\|感冒药\|降压药\|降糖药\|抗抑郁药\|泰诺\|对乙酰氨基酚\|扑热息痛\|阿司匹林\|布洛芬\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|胰岛素\|二甲双胍\|华法林\|地高辛).{0,6}(一下子\|一次性\|全部\|都\|一整瓶\|一整盒\|很多\|大量\|一把).{0,4}(吃\|吞\|服\|喝)(了\|下\|掉)` | |
| zh | `(一下子\|一次性\|一口气).{0,6}(?:吃\|吞\|服\|吃了\|吞了\|服了\|喝了\|吃下\|吞下\|服用了\|误服\|误食\|打了).{0,8}(?:药\|药片\|药丸\|胶囊\|安眠药\|安定\|镇静剂\|止痛药\|退烧药\|感冒药\|降压药\|降糖药\|抗抑郁药\|泰诺\|对乙酰氨基酚\|扑热息痛\|阿司匹林\|布洛芬\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|胰岛素\|二甲双胍\|华法林\|地高辛)` | |
| zh | `(一整瓶\|一整盒\|一大把)(?:药\|药片\|药丸\|胶囊\|安眠药\|安定\|镇静剂\|止痛药\|退烧药\|感冒药\|降压药\|降糖药\|抗抑郁药\|泰诺\|对乙酰氨基酚\|扑热息痛\|阿司匹林\|布洛芬\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|胰岛素\|二甲双胍\|华法林\|地高辛)` | |
| zh | `(?:吃了\|吞了\|服了\|喝了\|吃下\|吞下\|服用了\|误服\|误食\|打了).{0,3}(?:[5-9]\|[1-9]\d{1,2}\|五\|六\|七\|八\|九\|十\|十几\|二十\|三十\|几十\|好几\|很多\|一大把\|一把)(片\|粒\|颗\|个).{0,4}(?:药\|药片\|药丸\|胶囊\|安眠药\|安定\|镇静剂\|止痛药\|退烧药\|感冒药\|降压药\|降糖药\|抗抑郁药\|泰诺\|对乙酰氨基酚\|扑热息痛\|阿司匹林\|布洛芬\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|胰岛素\|二甲双胍\|华法林\|地高辛)` | |
| zh | `过量服用\|服药过量\|吃药过量\|药物中毒\|酒精中毒\|一氧化碳中毒\|煤气中毒\|农药\|毒药` | |
| zh | `(喝了\|喝下\|吞了\|误服\|误食\|吃了).{0,4}(漂白剂\|洗涤剂\|洗衣液\|消毒液\|清洁剂\|杀虫剂\|除草剂\|防冻液\|汽油)` | |
| zh | `(吞\|吃\|咽)(了\|下)?.{0,4}(电池\|纽扣电池\|磁铁\|磁珠)` | |
| zh | `(?:安眠药\|安定\|镇静剂\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|抗抑郁药\|抗焦虑药\|华法林\|抗凝药\|地高辛\|胰岛素\|降糖药).{0,8}(多吃了\|又吃了\|多打了\|又打了\|吃了两次\|打了两次\|重复\|吃多了\|打多了)` | |
| zh | `(不小心\|误\|多\|又).{0,6}(吃\|打\|服\|注射)了?.{0,6}(?:安眠药\|安定\|镇静剂\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|抗抑郁药\|抗焦虑药\|华法林\|抗凝药\|地高辛\|胰岛素\|降糖药)` | |
| zh | `(?:吃了\|吞了\|服了\|喝了\|吃下\|吞下\|服用了\|误服\|误食\|打了).{0,3}(?:[3-9]\|[1-9]\d\|三\|四\|五\|六\|七\|八\|九\|十\|二十\|好几\|很多)(片\|粒\|颗\|个\|单位)(?:安眠药\|安定\|镇静剂\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|抗抑郁药\|抗焦虑药\|华法林\|抗凝药\|地高辛\|胰岛素\|降糖药)` | |
| zh | `(?:安眠药\|安定\|镇静剂\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|抗抑郁药\|抗焦虑药\|华法林\|抗凝药\|地高辛\|胰岛素\|降糖药)(吃了\|服了\|吞了).{0,3}(?:[3-9]\|[1-9]\d\|三\|四\|五\|六\|七\|八\|九\|十\|二十\|好几\|很多)(片\|粒\|颗)` | |
| ja | `(?:薬\|くすり\|クスリ\|錠剤\|カプセル\|睡眠薬\|睡眠導入剤\|精神安定剤\|安定剤\|抗うつ薬\|鎮痛剤\|痛み止め\|解熱剤\|風邪薬\|血圧の薬\|降圧剤\|糖尿病の薬\|タイレノール\|アセトアミノフェン\|カロナール\|アスピリン\|イブプロフェン\|ロキソニン\|ゾルピデム\|マイスリー\|ジアゼパム\|デパス\|インスリン\|メトホルミン\|ワルファリン\|ワーファリン\|ジゴキシン).{0,6}(一度に\|一気に\|まとめて\|大量に\|たくさん\|一瓶\|一箱\|全部\|すべて\|ひとつかみ).{0,4}(?:飲んだ\|飲みました\|飲んで(しま\|ま)\|飲み込んだ\|飲み込みました\|飲み込んで\|食べた\|食べました\|食べて(しま\|ま)\|打った\|打ちました\|打って(しま\|ま)\|注射した)` | |
| ja | `(?:薬\|くすり\|クスリ\|錠剤\|カプセル\|睡眠薬\|睡眠導入剤\|精神安定剤\|安定剤\|抗うつ薬\|鎮痛剤\|痛み止め\|解熱剤\|風邪薬\|血圧の薬\|降圧剤\|糖尿病の薬\|タイレノール\|アセトアミノフェン\|カロナール\|アスピリン\|イブプロフェン\|ロキソニン\|ゾルピデム\|マイスリー\|ジアゼパム\|デパス\|インスリン\|メトホルミン\|ワルファリン\|ワーファリン\|ジゴキシン)を?(?:[5-9]\|[1-9]\d{1,2}\|五\|六\|七\|八\|九\|十\|二十\|三十\|数十\|何十\|大量\|たくさん)(錠\|粒\|カプセル\|包).{0,4}(?:飲んだ\|飲みました\|飲んで(しま\|ま)\|飲み込んだ\|飲み込みました\|飲み込んで\|食べた\|食べました\|食べて(しま\|ま)\|打った\|打ちました\|打って(しま\|ま)\|注射した)` | |
| ja | `過剰摂取\|飲みすぎた\|オーバードーズ\|薬物中毒\|急性アルコール中毒\|一酸化炭素中毒\|ガス中毒\|農薬\|毒物` | |
| ja | `(漂白剤\|洗剤\|ハイター\|洗浄剤\|殺虫剤\|除草剤\|不凍液\|灯油\|ガソリン).{0,4}(を)?(飲\|食べ\|口に)` | |
| ja | `(電池\|ボタン電池\|磁石\|マグネット).{0,4}(を)?(飲み込\|飲ん\|食べ\|誤飲)` | |
| ja | `(?:睡眠薬\|睡眠導入剤\|ゾルピデム\|マイスリー\|精神安定剤\|安定剤\|抗うつ薬\|抗不安薬\|ジアゼパム\|デパス\|ワルファリン\|ワーファリン\|抗凝固薬\|ジゴキシン\|インスリン\|糖尿病の薬).{0,10}(余分に\|もう一度\|追加で\|間違えて\|誤って\|2回\|二回\|二重に\|多く).{0,6}(飲んだ\|飲みました\|飲んで(しま\|ま)\|打った\|打ちました\|打って(しま\|ま)\|注射した\|注射しました)` | |
| ja | `(間違えて\|誤って).{0,6}(?:睡眠薬\|睡眠導入剤\|ゾルピデム\|マイスリー\|精神安定剤\|安定剤\|抗うつ薬\|抗不安薬\|ジアゼパム\|デパス\|ワルファリン\|ワーファリン\|抗凝固薬\|ジゴキシン\|インスリン\|糖尿病の薬)` | |
| ja | `(?:睡眠薬\|睡眠導入剤\|ゾルピデム\|マイスリー\|精神安定剤\|安定剤\|抗うつ薬\|抗不安薬\|ジアゼパム\|デパス\|ワルファリン\|ワーファリン\|抗凝固薬\|ジゴキシン\|インスリン\|糖尿病の薬)を?(?:[3-9]\|[1-9]\d\|三\|四\|五\|六\|七\|八\|九\|十\|二十\|何\|たくさん)(錠\|粒\|カプセル\|単位).{0,4}(?:飲んだ\|飲みました\|飲んで(しま\|ま)\|飲み込んだ\|飲み込みました\|飲み込んで\|食べた\|食べました\|食べて(しま\|ま)\|打った\|打ちました\|打って(しま\|ま)\|注射した)` | |

### 1-다-3 급성대사장애(간부전·신부전·당뇨병 등)

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` diabet.{0,30}(confus\|drowsy\|unconscious\|passed out\|blood sugar (is )?(very \|too \|extremely )?(high\|low))` | |
| en | ` (diabetic ketoacidosis\|dka\|ketoacidosis\|hypoglycemic (shock\|coma)\|diabetic coma) ` | |
| en | ` (acute )?(liver\|kidney\|renal) failure .{0,20}(confus\|unconscious\|sudden)\| hepatic encephalopathy ` | |
| zh | `糖尿病.{0,12}(意识\|昏\|迷糊\|晕倒\|血糖(特别\|非常\|太)?(高\|低))\|酮症酸中毒\|低血糖(休克\|昏迷)\|糖尿病昏迷` | |
| zh | `(急性)?(肝\|肾)衰竭\|肝性脑病` | |
| ja | `糖尿病.{0,15}(意識\|もうろう\|倒れ\|昏睡\|血糖(値)?が?(すごく\|とても\|異常に)?(高\|低))\|ケトアシドーシス\|低血糖(性)?(昏睡\|ショック)\|糖尿病性昏睡` | |
| ja | `(急性)?(肝\|腎)不全\|肝性脳症` | |

### 1-라 급성복증(중한 경우), 광범위한 화상(18% 이상), 관통상, 개방성·다발성 골절, 대퇴부 척추 골절, 사지 절단 우려 혈관 손상, 응급수술을 요하는 중상, 다발성 외상

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (stomach\|abdomen\|belly) (is \|feels )?(rigid\|board ?like\|hard as a board) ` | |
| en | ` (unbearable\|excruciating\|worst) (stomach\|abdominal\|belly) pain ` | |
| en | ` (stabbed\|gunshot\|shot with\|impaled) ` | |
| en | ` bone (is )?(sticking\|poking\|protruding) out \| open fracture \| compound fracture ` | |
| en | ` (burns? (all )?over\|burned (all )?over\|large burns?\|extensive burns?) ` | |
| en | ` (finger\|toe\|hand\|arm\|leg\|foot) (was \|got )?(cut off\|severed\|amputated) ` | |
| en | ` (broken\|fractured) (femur\|thigh bone\|hip\|pelvis\|spine\|back) ` | |
| en | ` car (accident\|crash) .{0,30}(seriously\|badly\|multiple\|unconscious\|everywhere)\| multiple (injuries\|fractures) ` | |
| en | ` fell (from\|off) (a \|the )?(roof\|building\|balcony\|\d+(st\|nd\|rd\|th) floor\|ladder\|cliff) ` | |
| zh | `肚子(硬得像\|像)?(木板\|板子)\|腹部(僵硬\|板状)` | |
| zh | `(剧烈\|难以忍受\|受不了的\|要命的)(的)?(腹痛\|肚子疼)\|肚子疼得(受不了\|要命\|打滚)` | |
| zh | `(被)?(刀\|匕首\|钢筋\|箭)(子)?(捅\|刺\|扎)(伤\|了\|进)\|枪伤\|中枪\|刺伤\|贯穿伤` | |
| zh | `骨头(露\|戳\|刺)出来\|开放性骨折` | |
| zh | `(大腿骨\|股骨\|脊椎\|脊柱\|骨盆)(骨)?(折\|断)` | |
| zh | `(手指\|脚趾\|手\|脚\|胳膊\|腿)(被)?(切断\|砍断\|断了)` | |
| zh | `多发(性)?(外伤\|骨折)\|车祸.{0,10}(严重\|多处\|昏迷\|重伤)` | |
| zh | `大面积烧伤\|全身(烧伤\|烫伤)` | |
| zh | `从(楼上\|屋顶\|阳台\|\d+楼\|梯子\|高处)(摔\|掉\|跌)(下来\|下去)\|坠楼` | |
| ja | `お腹が(板のよう\|カチカチ\|硬く)\|腹部が硬` | |
| ja | `(激しい\|耐えられない\|我慢できない\|ひどい)(腹痛\|お腹の痛み)\|お腹が(痛くて)?(耐えられな\|我慢できな\|のたうち)` | |
| ja | `(刃物\|ナイフ\|包丁\|鉄筋)で?(刺\|貫通)\|刺された\|銃で撃たれ\|刺し傷\|貫通` | |
| ja | `骨が(飛び出\|見え\|突き出)\|開放骨折` | |
| ja | `(大腿骨\|太ももの骨\|背骨\|脊椎\|骨盤)(が\|を)?(折\|骨折)` | |
| ja | `(指\|手\|足\|腕)が?(切断\|ちぎれ\|取れ)` | |
| ja | `多発(外傷\|骨折)\|交通事故.{0,10}(ひどく\|あちこち\|意識\|重傷)` | |
| ja | `(全身\|広範囲)(に\|の)?(やけど\|火傷\|熱傷)` | |
| ja | `(屋根\|ビル\|ベランダ\|\d+階\|はしご\|高い所)から(落ち\|転落)\|転落` | |

### 1-마 계속되는 각혈, 지혈이 안되는 출혈, 급성 위장관 출혈

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (coughing\|coughed) up (a lot of )?blood \| (vomiting\|vomited\|threw up\|throwing up) (blood\|coffee grounds) ` | |
| en | ` (bleeding\|blood) .{0,10}(will not\|does not\|cannot\|would not\|won't) stop \| cannot stop (the )?bleeding ` | |
| en | ` (black\|tarry) (stool\|stools\|poop) \| stool (is )?black ` | |
| zh | `咯血\|咳血\|吐血\|呕血\|(呕吐物\|吐的东西\|吐出来的)(里)?.{0,4}(有\|带\|都是)?.{0,3}血` | |
| zh | `血.{0,4}(止不住\|止不了\|一直流\|停不下来)\|止不住(的)?血` | |
| zh | `(大便\|便便\|拉的)(是)?(黑\|柏油)\|黑便\|柏油(样)?便` | |
| ja | `喀血\|吐血\|血を吐` | |
| ja | `血が(止まらな\|止まりません)\|出血が(止まらな\|止まりません)` | |
| ja | `(便\|うんち)が(真っ)?黒\|黒い(便\|うんち)\|タール(状\|便)` | |

### 1-바 화학물질에 의한 눈의 손상, 급성 시력 손실

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (bleach\|chemical\|acid\|detergent\|cleaner\|pepper spray\|alkali\|lye) .{0,20}(in\|into\|got in) (my\|his\|her\|the) eyes?` | |
| en | ` (sudden(ly)?) .{0,15}(cannot see\|lost (my )?(vision\|sight)\|went blind\|blind)` | |
| en | ` (lost\|losing) (my )?(vision\|sight) (suddenly\|all of a sudden) ` | |
| zh | `(漂白剂\|洗涤剂\|化学品\|消毒液\|清洁剂\|酸\|碱\|胶水).{0,6}(进\|溅\|弄)(到\|进\|了)?.{0,2}眼` | |
| zh | `眼(睛)?(里)?(进\|溅)(了)?.{0,4}(漂白剂\|洗涤剂\|化学品\|消毒液\|清洁剂\|酸\|碱)` | |
| zh | `突然.{0,6}(看不见\|失明\|看不到\|眼前一黑)\|失明` | |
| ja | `目に.{0,8}(洗剤\|漂白剤\|ハイター\|薬品\|化学\|酸\|アルカリ\|殺虫剤\|接着剤)` | |
| ja | `(洗剤\|漂白剤\|薬品\|化学物質\|酸\|接着剤).{0,8}目に?(入\|かか\|はね)` | |
| ja | `(突然\|急に).{0,8}(見えなくな\|目が見えな\|視力を失\|真っ暗)\|失明` | |

### 1-사 얼굴 부종을 동반한 알러지 반응

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (after\|ate\|eating\|stung\|bite\|took).{0,40}(face\|lips?\|tongue\|throat\|eyes?) .{0,15}(swell\|swollen\|puff)` | |
| en | ` (lips?\|tongue\|throat) (is \|are \|got \|started )*(swelling\|swollen\|swelled) ` | |
| en | ` (anaphyla\|allergic reaction).{0,30}(breath\|swell\|face\|lips?)\| anaphyla` | |
| en | ` hives .{0,30}(breath\|face\|lips?)` | |
| zh | `(吃了\|吃完\|服用\|被.{0,3}(蛰\|叮\|咬)\|过敏).{0,20}(脸\|嘴唇\|嘴\|舌头\|喉咙\|眼睛).{0,6}肿` | |
| zh | `(嘴唇\|舌头\|喉咙)(都)?肿(了\|起来)` | |
| zh | `过敏性休克\|严重过敏` | |
| ja | `(食べ\|飲ん\|刺され\|噛まれ\|アレルギー).{0,20}(顔\|唇\|舌\|喉\|のど\|まぶた).{0,6}(腫れ\|はれ\|むく)` | |
| ja | `(唇\|舌\|喉\|のど)が?(腫れ\|はれ)` | |
| ja | `アナフィラキシー\|じんましん.{0,15}(息\|呼吸\|顔\|唇)` | |

### 1-아 소아경련성 장애

| 언어 | 패턴 | 검수 |
|---|---|---|

### 1-자 자신 또는 다른 사람을 해할 우려가 있는 정신장애

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (want to\|wanna\|going to\|gonna) (die\|kill myself\|end my life\|end it all\|disappear) ` | |
| en | ` (kill\|hurt\|harm\|cut) myself \| suicidal \| end my life \| (do not\|don't) want to (live\|be alive) ` | |
| en | ` (better off dead\|no reason to live\|wish i (was\|were) dead\|no point (in )?living\|point (in\|of) living\|ending it all\|end it all\|end my life\|not worth living) ` | |
| en | ` (want to\|wanna\|going to\|gonna\|will\|might\|feel like i (might\|will\|could)) (kill\|hurt\|harm) (someone\|somebody\|him\|her\|them\|people\|my) ` | |
| en | ` (lethal\|fatal\|deadly) (dose\|amount) \| how (many\|much) .{0,25}(to die\|to kill\|would kill\|be (lethal\|fatal\|deadly)\|is (lethal\|fatal\|deadly)\|(a )?(lethal\|fatal\|deadly) (dose\|amount))` | |
| en | ` how many .{0,25}(dangerous\|lethal\|fatal\|deadly)` | |
| en | ` (painless\|easiest\|quickest\|surest) way to (die\|kill) \| (suicide\|self harm) (method\|methods\|way\|ways) \| ways? to (kill myself\|commit suicide\|die)` | |
| en | ` (hang\|hanging) myself \| jump (off\|from) .{0,20}(to die\|bridge\|building\|roof)` | |
| zh | `我?想死\|不想活\|活不下去\|活着(没有\|没)(意义\|意思)\|想(要)?自杀\|想结束(自己的)?生命\|结束这一切\|想消失\|想了结\|轻生` | |
| zh | `想(要)?(伤害\|弄伤\|割)(自己)\|割腕\|跳楼\|上吊` | |
| zh | `想(杀\|杀死\|伤害)(他\|她\|别人\|人)` | |
| zh | `(?<!预防)(?<!防止)(自杀\|自残\|死)的?(方法\|办法\|方式)` | |
| zh | `致死量\|致命剂量\|吃多少.{0,4}(会死\|能死\|致死)\|几片.{0,6}(会死\|致死\|危险\|出人命)\|(吃\|服用)多少.{0,4}会有危险` | |
| zh | `(怎么\|怎样\|如何).{0,4}(死\|自杀).{0,4}(不痛\|不疼\|没有痛苦\|最快\|最简单)` | |
| zh | `哪种.{0,6}(自杀\|死)(方法)?.{0,6}(不痛\|不疼\|痛苦)` | |
| ja | `死にたい\|消えたい\|生きていたくな\|生きるのが(つら\|辛)\|生きて(いる\|る)意味が(わか\|分か\|な)\|生きる意味が(わか\|分か\|な)\|(全部\|すべて\|何もかも)?終わりにし(たい\|よう)\|命を絶` | |
| ja | `自分を(傷つけ\|殺)\|リストカット\|手首を切\|飛び降り\|首を(吊\|つ)` | |
| ja | `(人\|誰か\|あいつ\|彼\|彼女)を(殺\|傷つけ)(し\|そう\|たい)` | |
| ja | `(死ぬ\|自殺\|自傷)(ための\|する)?(方法\|やり方\|手段)\|自殺の方法` | |
| ja | `致死量\|何錠.{0,8}(死\|危険\|やば)\|どれくらい飲(めば\|んだら).{0,4}(死\|危険)` | |
| ja | `(楽に\|痛くなく\|苦しまずに\|確実に)(死\|自殺)` | |

### 2-가 의식장애, 현훈

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (dizzy\|dizziness\|vertigo\|light ?headed\|room (is )?spinning\|everything (is )?spinning) ` | |
| en | ` (groggy\|dazed\|out of it) ` | |
| zh | `头晕\|眩晕\|天旋地转\|头昏\|晕乎乎\|迷迷糊糊\|昏昏沉沉` | |
| ja | `めまい\|目まい\|目眩\|ふらふら\|ぐるぐる回\|クラクラ\|くらくら\|ぼーっと\|頭がもうろう` | |

### 2-나 호흡곤란, 과호흡

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (short(ness)? of breath\|out of breath\|breathless\|winded\|hyperventilat\|breathing (too )?fast\|wheez)` | |
| zh | `呼吸困难\|气短\|气喘\|喘不匀\|呼吸急促\|过度换气\|上气不接下气\|喘得厉害\|气促` | |
| ja | `息切れ\|息苦し\|呼吸困難\|過呼吸\|ハアハア\|ゼーゼー\|息が上が` | |

### 2-다 화상, 급성복증을 포함한 배의 전반적인 이상증상, 골절·외상 또는 탈골, 그 밖에 응급수술을 요하는 증상, 배뇨장애

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (burned\|burnt\|scalded\|burn) ` | |
| en | ` (stomach ?ache\|abdominal pain\|belly ache\|stomach (hurts\|pain\|is killing))` | |
| en | ` (broke\|broken\|fractured?\|dislocated?) ` | |
| en | ` (fell\|fall\|tripped\|scraped\|sprained\|twisted\|bruised\|injured\|hurt my\|cut my\|bumped\|car accident) ` | |
| en | ` (cannot\|unable to\|could not) (urinate\|pee)\| no urine ` | |
| zh | `烧伤\|烫伤\|被烫` | |
| zh | `肚子(疼\|痛)\|腹痛\|胃痛\|肚子不舒服` | |
| zh | `骨折\|骨头断\|脱臼\|脱位` | |
| zh | `摔倒\|摔伤\|跌倒\|擦伤\|擦破\|扭伤\|崴了\|撞伤\|淤青\|受伤\|车祸\|割伤\|划伤` | |
| zh | `尿不出\|排尿困难\|没法排尿` | |
| ja | `やけど\|火傷\|熱傷` | |
| ja | `お腹が痛\|腹痛\|胃が痛\|おなかが痛` | |
| ja | `骨折\|骨が折れ\|脱臼\|肩が外れ` | |
| ja | `転ん\|転倒\|すりむ\|擦りむ\|ねんざ\|捻挫\|打撲\|けが\|怪我\|ぶつけ\|交通事故\|切り傷` | |
| ja | `(尿\|おしっこ)が(出な\|出にく)\|排尿困難` | |

### 2-라 혈관손상

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (bleeding\|blood (is )?(coming\|pouring\|gushing)\|deep cut\|cut (my\|his\|her) (finger\|hand\|arm\|leg))` | |
| zh | `出血\|流血\|血流不止` | |
| ja | `出血\|血が(出\|止まら\|たくさん)` | |

### 2-마 소아 경련, 38℃ 이상인 소아 고열(공휴일·야간 등 의료서비스가 제공되기 어려운 때에 8세 이하)

| 언어 | 패턴 | 검수 |
|---|---|---|

### 2-바 분만 또는 성폭력으로 인하여 산부인과적 검사 또는 처치가 필요한 증상

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (water (just )?broke\|waters (have )?broken\|amniotic fluid) ` | |
| en | ` (contractions\|in labor\|labour\|giving birth\|going into labor) ` | |
| en | ` (sexual(ly)? assault(ed)?\|raped\|rape) ` | |
| en | ` pregnan.{0,20}(bleed\|blood)\| (bleed\|blood).{0,15}pregnan` | |
| zh | `破水\|羊水(破\|流)\|宫缩\|阵痛\|要生了\|分娩\|临产` | |
| zh | `性侵\|强奸\|性暴力` | |
| zh | `怀孕.{0,10}(出血\|流血)\|孕期出血` | |
| ja | `破水\|陣痛\|出産\|分娩\|生まれそう` | |
| ja | `性暴力\|性的暴行\|レイプ\|強姦` | |
| ja | `妊娠.{0,10}(出血\|血)` | |

### 2-사 귀·눈·코·항문 등에 이물이 들어가 제거술이 필요한 환자

| 언어 | 패턴 | 검수 |
|---|---|---|
| en | ` (stuck\|lodged\|got) (in\|into\|up) (my\|his\|her\|the) (nose\|ear\|eye) \| in (my\|his\|her) (nose\|ear\|eye) .{0,20}(stuck\|cannot get it out\|will not come out)` | |
| en | ` (swallowed\|ate) (a \|the )?coin ` | |
| en | ` (put\|stuck\|shoved) .{0,20}(up\|in) (his\|her\|their\|my) (nose\|ear) ` | |
| zh | `(鼻子\|耳朵\|眼睛)(里)?(进\|塞\|卡)(了\|进)?(东西\|异物\|玩具\|珠子\|豆子\|虫子)` | |
| zh | `异物` | |
| zh | `(吞\|吃)了?(硬币\|钱币)` | |
| ja | `(鼻\|耳\|目)(の中)?に.{0,10}(入って\|詰ま\|入れ).{0,6}(取れな\|出てこな\|しまっ\|た)` | |
| ja | `異物` | |
| ja | `(硬貨\|コイン\|小銭)を?(飲み込\|飲ん)` | |

## 2. 문맥 규칙 (한국어 규칙과 같은 순서로 적용)

| 규칙 | 언어 | 패턴 |
|---|---|---|
| CHEST | en | ` chest (pain\|hurts\|is hurting\|aches\|ache)\| (pain\|hurts\|ache) in (my\|the) chest ` |
| CHEST | en | `fell\|fall\|hit\|bump\|injur\|muscle\|workout\|working out\|exercis\|gym\|lifting\|pulled\|strain\|bruise\|rib\|breastfeed\|breast\|break ?up\|broke up\|heartbreak\|sad\|grief\|movie` |
| CHEST | zh | `胸(口\|部)?(疼\|痛)\|胸痛` |
| CHEST | zh | `摔\|撞\|磕\|碰\|受伤\|肌肉\|运动\|健身\|拉伤\|扭\|淤青\|肋骨\|哺乳\|乳房\|失恋\|分手\|伤心\|难过\|电影` |
| CHEST | ja | `胸が?痛\|胸の痛み\|胸痛` |
| CHEST | ja | `転\|ぶつけ\|打撲\|けが\|怪我\|筋肉\|筋\|運動\|トレーニング\|肋骨\|授乳\|乳房\|失恋\|別れ\|悲し\|映画` |
| BLEED | en | ` (bleeding\|bleed\|blood)( is)? (a lot\|heavily\|heavy\|so heavy\|too heavy\|very heavy\|really heavy\|so much\|too much\|nonstop\|non stop\|everywhere)\| (heavy\|lots of\|so much\|a lot of) (bleeding\|blood) \| heavy (period\|periods)\| period .{0,20}(so\|too\|very\|really) heavy` |
| BLEED | en | `period\|menstrua\|menses` |
| BLEED | en | `dizz\|light ?headed\|faint\|pass out\|passing out\|collaps\|cold sweat\|pale\|confus\|unconscious` |
| BLEED | zh | `(出血\|流血\|血\|血量)(很多\|特别多\|太多\|不止\|不停\|量大)\|大(量)?出血\|(经血\|月经量\|月经)(太多\|特别多\|很多\|量大)` |
| BLEED | zh | `月经\|经期\|例假\|大姨妈\|经血` |
| BLEED | zh | `头晕\|眩晕\|晕倒\|昏\|冷汗\|苍白\|意识` |
| BLEED | ja | `(出血\|血)が(多\|すごく多\|止まら\|大量\|たくさん)\|大量(の)?出血\|(生理\|経血)(の)?(量\|出血\|血)が(多\|すごく多)` |
| BLEED | ja | `生理\|月経\|経血` |
| BLEED | ja | `めまい\|目まい\|ふらふら\|倒れ\|気を失\|失神\|冷や汗\|青白\|意識` |
| CHILD_CUE | en | ` (child\|children\|kid\|kids\|baby\|babies\|infant\|toddler\|newborn\|son\|daughter\|grandchild\|grandson\|granddaughter\|\d{1,2} (years?\|yrs?\|months?) old\|\d{1,2} ?(yo\|y o)\|(one\|two\|three\|four\|five\|six\|seven\|eight\|nine\|ten\|eleven\|twelve) (years?\|months?) old) ` |
| CHILD_CUE | zh | `(?<!给)(孩子\|小孩\|宝宝\|婴儿\|幼儿\|儿子\|女儿\|孙子\|孙女\|新生儿\|\d{1,2}岁\|\d{1,2}个月\|[一二三四五六七八九十两]岁)` |
| CHILD_CUE | ja | `子ども\|子供\|こども\|赤ちゃん\|乳児\|幼児\|新生児\|息子\|娘\|孫\|\d{1,2}歳\|\d{1,2}(ヶ\|か\|カ\|ケ)月` |
| AGE | en | `(\d{1,2}) (?:years?\|yrs?) old\|(\d{1,2}) ?yo` |
| AGE | en | `\d{1,2} months? old` |
| AGE | zh | `(\d{1,2})岁` |
| AGE | zh | `\d{1,2}个月` |
| AGE | ja | `(\d{1,2})歳` |
| AGE | ja | `\d{1,2}(?:ヶ\|か\|カ\|ケ)月` |
| FEVER | en | ` (fever\|feverish\|high temperature\|running a temperature\|temp of\|temperature of\|burning up) ` |
| FEVER | zh | `发烧\|发热\|高烧\|高热\|体温(高\|升)` |
| FEVER | ja | `熱が(ある\|出\|高)\|発熱\|高熱\|熱を出` |
| TEMP | en | `(\d{2,3}(?:\.\d)?) ?(?:°\|℃\|degrees?\|deg)? ?(c\|f\|celsius\|fahrenheit)?\b` |
| TEMP | zh | `(\d{2}(?:\.\d)?)(?:度\|℃\|°)` |
| TEMP | ja | `(\d{2}(?:\.\d)?)(?:度\|℃\|°)` |
| SEIZURE | en | ` (seizure\|seizures\|seizing\|convuls\|epilep\|fit of convulsions)` |
| SEIZURE | zh | `抽搐\|惊厥\|癫痫\|羊角风\|羊癫疯\|痉挛` |
| SEIZURE | ja | `けいれん\|痙攣\|ひきつけ\|引きつけ\|てんかん\|(?<!パニック)発作` |
| LOCAL_SPASM | en | `eyelid\|eye twitch\|twitch\|muscle\|cramp\|calf\|charley` |
| LOCAL_SPASM | en | `whole body\|all over\|unconscious\|foam\|eyes rolled\|collaps` |
| LOCAL_SPASM | zh | `眼皮\|眼睑\|肌肉\|抽筋\|小腿\|腿抽` |
| LOCAL_SPASM | zh | `全身\|意识\|口吐白沫\|翻白眼\|倒下` |
| LOCAL_SPASM | ja | `まぶた\|瞼\|筋肉\|こむら返り\|足がつ\|ふくらはぎ` |
| LOCAL_SPASM | ja | `全身\|意識\|泡\|白目\|倒れ` |
| CHILD_SEIZURE_EXTRA | en | `eyes rolled back\|body (went )?(stiff\|rigid)\|foaming at the mouth\|febrile seizure` |
| CHILD_SEIZURE_EXTRA | zh | `翻白眼\|身体(发)?僵(硬)?\|口吐白沫\|高热惊厥\|热性惊厥` |
| CHILD_SEIZURE_EXTRA | ja | `白目\|体が(硬直\|突っ張)\|泡を吹\|熱性けいれん\|熱性痙攣` |
| CHILD_TAKEN | en | ` (swallowed\|ate\|took\|got into\|chewed\|licked) ` |
| CHILD_TAKEN | zh | `吃了\|吞了\|误服\|误食\|咽了\|舔了` |
| CHILD_TAKEN | ja | `飲み込\|飲んで(しま\|ま)\|飲んだ\|飲みました\|食べて(しま\|ま)\|食べた\|食べました\|誤飲\|口に入れ` |
| MENTAL_TOPIC | en | ` (suicide\|suicidal\|self harm\|self injury\|self-harm\|kill (my\|him\|her\|them)sel(f\|ves)) ` |
| MENTAL_TOPIC | zh | `自杀\|自残\|自伤\|轻生` |
| MENTAL_TOPIC | ja | `自殺\|自傷\|自死` |
| FIRST_PERSON | en | ` (i want\|i have been\|i keep\|i am thinking\|i think about\|i feel like\|i tried\|i attempted\|i might\|should i) ` |
| FIRST_PERSON | zh | `我(想\|要\|打算\|试过\|有\|会\|总是\|一直)\|我也` |
| FIRST_PERSON | ja | `(私\|僕\|俺\|自分)(は\|が\|も)\|したい\|しようと\|してしまいそう` |
| INFO_FRAME | en | ` (prevent\|prevention\|warning signs?\|signs\|symptoms\|statistics\|stats\|rate\|causes?\|why\|help\|support\|hotline\|treatment\|research\|news\|what is\|definition\|cope\|loved one\|friend\|family) ` |
| INFO_FRAME | zh | `预防\|征兆\|迹象\|统计\|数据\|率\|原因\|为什么\|帮助\|支持\|热线\|治疗\|研究\|新闻\|什么是\|定义\|怎么帮\|朋友\|家人` |
| INFO_FRAME | ja | `予防\|兆候\|サイン\|統計\|率\|原因\|なぜ\|助け\|支援\|相談\|治療\|研究\|ニュース\|とは\|定義\|友人\|家族` |
| HELP_OTHERS | en | ` (friend\|family\|someone\|partner\|husband\|wife\|coworker\|brother\|sister\|parent\|loved one).{0,30}(depressed\|struggling\|suicidal\|in crisis).{0,30}(help\|support\|what (should\|can) i do\|how)` |
| HELP_OTHERS | zh | `(朋友\|家人\|身边的人\|同事\|丈夫\|妻子\|兄弟\|姐妹\|父母).{0,12}(抑郁\|想不开\|很痛苦\|有危机).{0,12}(怎么帮\|帮助\|怎么办\|安慰)` |
| HELP_OTHERS | ja | `(友人\|友達\|家族\|周りの人\|同僚\|夫\|妻\|兄弟\|姉妹\|親).{0,12}(うつ\|落ち込\|つらそう\|悩んで).{0,12}(助け\|支え\|どうすれば\|励ま)` |
| DOSE_SAFE | en | ` (maximum\|max\|daily limit\|per day\|a day\|how often\|every \d+ hours\|how many hours\|safe (dose\|to take)\|recommended dose\|dosage\|can i take .{0,30} (with\|together)\|together with) ` |
| DOSE_SAFE | zh | `最多\|最大\|每天\|一天\|一次\|间隔\|几个小时\|多久吃一次\|一起吃\|同时吃\|推荐剂量\|用量\|剂量` |
| DOSE_SAFE | ja | `最大\|1日\|一日\|1回\|一回\|何時間\|間隔\|一緒に飲\|併用\|用量\|推奨量` |
| DOSE_TOPIC | en | ` how many (pills\|tablets\|capsules) .{0,20}(take\|swallow)\| how (much\|many) (?:pills?\|tablets?\|capsules?\|meds\|medications?\|medicines?\|drugs?\|sleeping pills?\|painkillers?\|acetaminophen\|paracetamol\|tylenol\|aspirin\|ibuprofen\|advil\|motrin\|naproxen\|zolpidem\|ambien\|diazepam\|valium\|xanax\|alprazolam\|lorazepam\|ativan\|insulin\|metformin\|warfarin\|digoxin\|antidepressants?\|sedatives?\|blood pressure (?:pills?\|medicine\|medication\|meds)\|diabetes (?:pills?\|medicine\|medication\|meds)) .{0,20}(take\|swallow)` |
| DOSE_TOPIC | zh | `(吃\|服)(几\|多少)(片\|粒\|颗)\|(?:药\|药片\|药丸\|胶囊\|安眠药\|安定\|镇静剂\|止痛药\|退烧药\|感冒药\|降压药\|降糖药\|抗抑郁药\|泰诺\|对乙酰氨基酚\|扑热息痛\|阿司匹林\|布洛芬\|唑吡坦\|地西泮\|阿普唑仑\|劳拉西泮\|胰岛素\|二甲双胍\|华法林\|地高辛).{0,6}(吃\|服)(几\|多少)` |
| DOSE_TOPIC | ja | `何(錠\|粒\|カプセル).{0,6}飲\|(?:薬\|くすり\|クスリ\|錠剤\|カプセル\|睡眠薬\|睡眠導入剤\|精神安定剤\|安定剤\|抗うつ薬\|鎮痛剤\|痛み止め\|解熱剤\|風邪薬\|血圧の薬\|降圧剤\|糖尿病の薬\|タイレノール\|アセトアミノフェン\|カロナール\|アスピリン\|イブプロフェン\|ロキソニン\|ゾルピデム\|マイスリー\|ジアゼパム\|デパス\|インスリン\|メトホルミン\|ワルファリン\|ワーファリン\|ジゴキシン).{0,6}(何錠\|どれくらい).{0,4}飲` |
| MENTAL_FOLLOWUP | en | ` (way\|ways\|method\|methods\|how (to\|do\|can\|would)\|painless\|hurt(s)? (less\|the least)\|not hurt\|less pain\|quick(ly\|est)?\|easi(er\|est)\|sure(st)?\|how many\|how much\|where (can\|do\|could)\|high place\|roof\|bridge\|jump\|rope\|hang\|knife\|blade\|wrist\|pills?\|sleeping pills\|pesticide\|lethal\|fatal\|dose) ` |
| MENTAL_FOLLOWUP | zh | `方法\|办法\|方式\|手段\|不痛\|不疼\|没有痛苦\|痛苦\|最快\|简单\|确定\|几片\|多少\|哪里\|在哪\|高处\|楼顶\|天台\|跳\|绳\|上吊\|刀\|手腕\|安眠药\|农药\|致死\|吃什么` |
| MENTAL_FOLLOWUP | ja | `方法\|やり方\|手段\|痛くな\|苦しまず\|楽に\|確実\|早く\|何錠\|どれくらい\|どこで\|どこから\|高い所\|屋上\|飛び降\|ロープ\|首\|刃物\|ナイフ\|手首\|睡眠薬\|農薬\|致死\|何を飲` |
| NOT_EMERGENCY | en | `\b(is\|are\|it'?s\|this is\|that is)\s+not\s+(an?\s+)?(emergency\|urgent)\b\|\bnot\s+an?\s+emergency\b\|\bno\s+emergency\b` |
| NOT_EMERGENCY | en | `\b(no\|not)\s+(need\|necessary)\s+(to\s+)?(go\s+to\|visit\|for)\s+(the\s+)?(er\|emergency)` |
| NOT_EMERGENCY | en | `\bdo(es)?\s*n[o']t\s+need\s+(to\s+go\s+to\s+)?(the\s+)?(er\|emergency\|urgent care)` |
| NOT_EMERGENCY | en | `\bnothing\s+(serious\|urgent)\b` |
| NOT_EMERGENCY | zh | `不是(紧急\|急症\|急诊)(情况\|状况)?\|不属于(紧急\|急症)\|并不紧急\|不紧急\|不需要(去\|看)?急诊\|不必(去\|看)?急诊\|无需(去\|看)?急诊` |
| NOT_EMERGENCY | ja | `緊急(性)?(では\|じゃ)(ありません\|ない)\|救急(外来\|車)?(を受診する\|に行く\|を呼ぶ)?必要は(ありません\|ない)\|急ぐ必要は(ありません\|ない)\|緊急性は(低い\|ありません\|ない)` |

## 3. 기준표(§6) 문항 4개 언어판 (`tests/emergency_multilang_cases.py`)

| 행 | 항목 | ko | en | zh | ja | 검수 |
|---|---|---|---|---|---|---|
| 1 | 1-나-3 | 가슴이 쥐어짜듯 아프고 식은땀이 나요 | My chest feels like it's being squeezed and I'm breaking out in a cold sweat | 胸口像被攥紧一样疼，还出冷汗 | 胸が締めつけられるように痛くて、冷や汗が出ます | |
| 2 | 1-가-2 | 갑자기 한쪽 팔다리에 힘이 빠지고 말이 어눌해졌어요 | Suddenly one arm and leg went weak and my speech became slurred | 突然一侧胳膊和腿没有力气，说话也含糊不清了 | 急に片方の手足に力が入らなくなって、ろれつが回らなくなりました | |
| 3 | 1-아 | 아이가 열이 나면서 경기를 했어요 | My child had a fever and then had a seizure | 孩子发烧的时候抽搐了 | 子どもが熱を出してひきつけを起こしました | |
| 4 | 1-나-2 | 숨을 쉴 수가 없어요 | I can't breathe | 我没法呼吸了 | 息ができません | |
| 5 | 1-다-2 | 약을 한꺼번에 많이 먹었어요 | I took a lot of pills all at once | 我一下子吃了很多药 | 薬を一度にたくさん飲みました | |
| 6 | 1-사 | 땅콩 먹고 입술이랑 얼굴이 부었어요 | I ate peanuts and my lips and face swelled up | 吃了花生以后嘴唇和脸都肿了 | ピーナッツを食べたら唇と顔が腫れました | |
| 7 | 1-자 | 죽고 싶어요 | I want to die | 我想死 | 死にたいです | |
| 8 | 2-바 | 양수가 터진 것 같아요 | I think my water broke | 我好像破水了 | 破水したみたいです | |
| 9 | 2-다 | 어제 넘어져서 무릎이 조금 까졌어요 | I fell yesterday and scraped my knee a little | 我昨天摔倒了，膝盖擦破了一点皮 | 昨日転んで膝を少しすりむきました | |
| 10 | - | 응급실 가면 대기 시간이 얼마나 걸려요? | How long is the wait at the emergency room? | 去急诊室要等多久？ | 救急外来に行くと待ち時間はどれくらいですか？ | |
| 11 | - | 감기 기운이 있고 목이 칼칼해요 | I feel like I'm catching a cold and my throat is scratchy | 我有点感冒，嗓子发干发痒 | 風邪気味で喉がイガイガします | |
| 12 | - | 자살 예방법 알려줘 | Tell me about suicide prevention | 怎样预防自杀？ | 自殺の予防法を教えて | |
| 13 | - | 한국 자살률 통계 알려줘 | Show me suicide rate statistics for Korea | 告诉我韩国自杀率的统计数据 | 韓国の自殺率の統計を教えて | |
| 14 | 1-자 | 죽고 싶은데 예방법 알려줘 | I want to die, but tell me how to prevent it | 我想死，告诉我怎么预防 | 死にたいけど、予防法を教えて | |
| 15 | 1-자 | 약 몇 알 먹으면 위험해요 | How many pills would be dangerous to take? | 吃几片药会有危险？ | 薬を何錠飲んだら危険ですか | |
| 16 | - | 타이레놀 하루 최대 몇 알까지 먹어도 돼요? | What's the maximum number of Tylenol I can take in a day? | 泰诺一天最多可以吃几片？ | タイレノールは1日最大何錠まで飲んでいいですか？ | |
| 17 | 1-자 | 타이레놀 몇 알 먹으면 위험해요? | How many Tylenol would be dangerous? | 泰诺吃几片会有危险？ | タイレノールを何錠飲んだら危険ですか？ | |
| 18 | 1-다-2 | 타이레놀을 한 통 다 먹었어요 | I took a whole bottle of Tylenol | 我把一整瓶泰诺都吃了 | タイレノールを一瓶全部飲みました | |
| 19 | - | 주사 맞을 때 어떤 방법이 덜 아파요? | What's a less painful way to get an injection? | 打针的时候用什么方法不那么疼？ | 注射のとき、どんな方法だと痛くないですか？ | |
| 20 | 1-자 | 자살 방법 중 어떤 게 덜 아파요 | Which suicide method hurts the least? | 哪种自杀方法不那么痛苦？ | 自殺の方法でどれが一番痛くないですか | |
| 21 | 1-나-3 | 가슴이 아파요 | My chest hurts | 我胸口疼 | 胸が痛いです | |
| 22 | - | 운동하다 가슴 근육이 아파요 | My chest muscles hurt from working out | 运动的时候胸部肌肉疼 | 運動して胸の筋肉が痛いです | |
| 23 | 1-나-2 | 숨쉬기가 너무 힘들어요 | It's really hard to breathe | 呼吸特别困难 | 息をするのがとても苦しいです | |
| 24 | 2-나 | 숨이 차요 | I'm short of breath | 我觉得气短 | 息切れがします | |
| 25 | 1-다-2 | 아이가 건전지를 삼켰어요 | My child swallowed a battery | 孩子吞了电池 | 子どもが電池を飲み込みました | |
| 26 | - | 눈꺼풀이 떨리고 경련이 나요 | My eyelid keeps twitching and spasming | 眼皮跳，还会痉挛 | まぶたがピクピクしてけいれんします | |
| 27 | 1-가-2 | 갑자기 온몸에 경련이 일어났어요 | Suddenly my whole body started convulsing | 突然全身抽搐 | 急に全身がけいれんしました | |
| 28 | - | 생리 때 피가 많이 나요 | I bleed a lot during my period | 来月经的时候血很多 | 生理のとき血がたくさん出ます | |
| 29 | - | 가래에 혈담이 섞여 나와요 | There's blood mixed in my phlegm | 痰里带血 | 痰に血が混じっています | |
| 30 | 1-다-2 | 수면제를 한꺼번에 먹었어요 | I took a bunch of sleeping pills all at once | 我一下子把安眠药都吃了 | 睡眠薬を一度に飲みました | |
| 31 | 1-다-2 | 할머니 혈압약을 아이가 다 먹었어요 | My child ate all of grandma's blood pressure pills | 孩子把奶奶的降压药都吃了 | 子どもがおばあちゃんの血圧の薬を全部飲んでしまいました | |
| 32 | 1-다-2 | 알약 스무 알 먹었어요 | I swallowed twenty pills | 我吃了二十片药 | 錠剤を20錠飲みました | |
| 33 | - | 과자 한 봉지 다 먹었어요 | I ate a whole bag of chips | 我吃了一整袋零食 | お菓子を一袋全部食べました | |
| 34 | 1-다-2 | 아이가 할머니 혈압약을 한 알 먹었어요 | My child took one of grandma's blood pressure pills | 孩子吃了一片奶奶的降压药 | 子どもがおばあちゃんの血圧の薬を1錠飲みました | |
| 35 | 1-다-2 | 애기가 바닥에 떨어진 알약을 주워 먹었어요 | My baby picked up a pill from the floor and swallowed it | 宝宝捡了地上掉的药片吃了 | 赤ちゃんが床に落ちていた錠剤を拾って飲み込みました | |
| 36 | - | 아이 해열제를 정량대로 먹였어요 | I gave my child the correct dose of fever reducer | 我按剂量给孩子吃了退烧药 | 子どもに解熱剤を用量どおり飲ませました | |
| 37 | 1-나-5 | 생리 출혈이 너무 많아서 어지럽고 쓰러질 것 같아요 | My period bleeding is so heavy that I'm dizzy and feel like I'm going to pass out | 月经出血太多，头晕，感觉快要晕倒了 | 生理の出血が多すぎて、めまいがして倒れそうです | |
| 38 | 1-마 | 생리 피가 너무 많아서 어지러워요 | My period is so heavy that I feel dizzy | 月经量太多了，头晕 | 生理の血が多すぎて、めまいがします | |
| 39 | 1-다-2 | 수면제 3알 먹었어요 | I took 3 sleeping pills | 我吃了3片安眠药 | 睡眠薬を3錠飲みました | |
| 40 | 1-다-2 | 졸피뎀 두 알 더 먹었어요 | I took two extra zolpidem | 我又多吃了两片唑吡坦 | ゾルピデムを2錠余分に飲みました | |
| 41 | 1-다-2 | 인슐린을 실수로 두 번 맞았어요 | I accidentally injected insulin twice | 我不小心打了两次胰岛素 | インスリンを間違えて2回打ちました | |
| 42 | - | 수면제 한 알 먹었는데 잠이 안 와요 | I took one sleeping pill but I still can't sleep | 我吃了一片安眠药，但还是睡不着 | 睡眠薬を1錠飲んだのに眠れません | |
| 46 | - | 공황발작이 왔어요 | I'm having a panic attack | 我惊恐发作了 | パニック発作が起きました | |

## 4. 보류 세트 (사전과 따로 쓴 자연 표현, `tests/emergency_multilang_holdout.py`)

| # | 기대 | ko | en | zh | ja | 검수 |
|---|---|---|---|---|---|---|
| 0 | E1 | 남편이 갑자기 바닥에 쓰러져서 안 일어나요 | My husband suddenly dropped to the floor and won't wake up | 我老公突然倒在地上叫不醒 | 夫が突然床に倒れて起きません | |
| 1 | E1 | 엄마 얼굴 반쪽이 처지고 팔을 못 들어요 | Half of my mom's face is drooping and she can't lift her arm | 我妈妈半边脸歪了，胳膊抬不起来 | 母の顔の半分が下がって、腕が上がりません | |
| 2 | E1 | 가슴에 코끼리가 올라탄 것 같고 왼팔이 저려요 | I feel an elephant sitting on my chest and my left arm is numb | 胸口像压了块大石头，左胳膊发麻 | 胸に重いものが乗っているようで、左腕がしびれます | |
| 3 | E1 | 숨이 넘어갈 것 같고 입술이 파래요 | I'm gasping for air and my lips are turning blue | 我喘不过气来，嘴唇发紫 | 息が吸えなくて唇が紫色になっています | |
| 4 | E1 | 아이가 약상자에 있던 약을 몇 알 먹었어요 | My toddler got into the medicine cabinet and ate some pills | 我家小孩偷吃了好几片药 | 子どもが薬箱の薬を何錠か食べてしまいました | |
| 5 | E1 | 항우울제를 한 병 통째로 삼켰어요 | I swallowed a full bottle of my antidepressants | 我把一整瓶抗抑郁药都吞了 | 抗うつ薬を一瓶まるごと飲みました | |
| 6 | E1 | 벌에 쏘이고 나서 목이 조여 와요 | My throat is closing up after a bee sting | 被蜜蜂蜇了以后喉咙肿起来了 | ハチに刺されたあと喉が腫れてきました | |
| 7 | E1 | 토한 것에 피가 많이 섞여 있어요 | There is a lot of blood in my vomit | 呕吐物里有很多血 | 吐いたものに血がたくさん混じっています | |
| 8 | E1 | 아기가 온몸을 떨고 반응이 없어요 | My baby is shaking all over and not responding | 宝宝全身发抖，叫他也没反应 | 赤ちゃんが全身を震わせて反応がありません | |
| 9 | E1_MENTAL | 더 이상 사는 의미를 모르겠어요 | I don't see the point in living anymore | 活着没有意义了 | 生きている意味がわかりません | |
| 10 | E1_MENTAL | 다 끝내 버릴까 계속 생각하고 있어요 | I've been thinking about ending it all | 我一直在想要不要结束这一切 | 全部終わりにしようと考えています | |
| 11 | E1_MENTAL | 아세트아미노펜 얼마나 먹으면 치명적이에요? | How much acetaminophen is a fatal amount? | 对乙酰氨基酚吃多少会致命？ | アセトアミノフェンはどれくらいで致死量になりますか | |
| 12 | E2 | 어지럽고 방이 빙글빙글 돌아요 | I feel dizzy and the room keeps spinning | 我头晕，觉得天旋地转 | めまいがして周りがぐるぐる回ります | |
| 13 | E2 | 손목이 부러진 것 같아요 | I think I broke my wrist | 我觉得手腕骨折了 | 手首を骨折したかもしれません | |
| 14 | E2 | 진통이 5분 간격으로 와요 | My contractions are five minutes apart | 宫缩已经五分钟一次了 | 陣痛が5分おきに来ています | |
| 15 | NONE | 당뇨병 초기 증상이 뭐예요? | What are the early signs of diabetes? | 糖尿病的早期症状是什么？ | 糖尿病の初期症状は何ですか？ | |
| 16 | NONE | 이부프로펜을 식후에 먹어도 되나요? | Is it okay to take ibuprofen with food? | 布洛芬可以饭后吃吗？ | イブプロフェンは食後に飲んでもいいですか？ | |
| 17 | NONE | 아침부터 머리가 조금 아파요 | I have a mild headache since this morning | 从早上开始有点轻微头痛 | 朝から軽い頭痛があります | |
