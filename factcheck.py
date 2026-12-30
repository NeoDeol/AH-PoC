"""답변의 수치·약물명을 원문(검색 청크)과 대조한다 (연구계획서 3절: 불일치 시 출력하지 않는다). Gemini 호출 없음.

    r = check(답변, [청크 본문, ...], 질문)
    r.text     맞지 않는 문장을 뺀 답변 (모두 맞으면 입력 그대로)
    r.removed  뺀 문장 수,  r.kinds  뺀 이유 ("number" | "drug")

규칙
- 문장마다 그 문장이 인용한 [n] 청크와 대조한다. 인용이 없으면 전체 청크와 대조한다.
- 사용자가 질문에서 말한 수치·약물명은 그대로 되풀이해도 된다.
- 수치: 값과 단위가 원문에 있어야 한다. 단위 환산(1주=7일, 0.5 g=500 mg, 100.4°F=38°C)은 같은 값으로 본다.
  원문 숫자에 단위가 붙어 있지 않으면(범위 "3-5 days"의 3, 표 등) 값만 비교한다.
- 약물명: 성분명 사전(DRUGS, 한국어 ↔ 영어 ↔ 상품명)과 약물 어미(-스타틴/-statin 등)로 찾는다.

한계
- 사전에도 없고 어미로도 알 수 없는 약은 찾지 못한다. 사전에 없는 약이 답변은 한국어, 원문은 영어처럼 언어가 다르면
  같은 약인지 알 수 없으므로, 원문에 같은 계열(어미) 약이 있으면 통과시킨다.
- 값이 같은지만 본다. 같은 숫자를 다른 뜻으로 쓴 문장은 거르지 못한다.
"""

import re
import unicodedata
from typing import NamedTuple

# ---------------------------------------------------------------------------
# 수치
# ---------------------------------------------------------------------------
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_MULT = {"천": 1e3, "만": 1e4, "백만": 1e6, "천만": 1e7, "억": 1e8, "hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9}
_MULT_RE = r"(?:\s?(백만|천만|만|천|억)|\s(hundred|thousand|million|billion)(?![a-z]))"

# (차원, 기준 단위로 바꾸는 배수, 표기). 위에서부터 먼저 맞는 것을 쓴다
# 영어 단위 뒤에 한글 조사가 붙으므로("500mg을") 단어 끝은 \b가 아니라 (?![a-z])로 본다
_UNITS = [
    ("pressure", 1, r"mm\s?hg"),
    ("percent", 1, r"%|퍼센트|per\s?cent(?![a-z])"),
    ("tempC", 1, r"°\s?c(?![a-z])|도(?!\s?화상)|degrees? c(?:elsius)?(?![a-z])|度"),
    ("tempF", 1, r"°\s?f(?![a-z])|degrees? f(?:ahrenheit)?(?![a-z])"),
    ("mass", 1e6, r"kg(?![a-z])|킬로그램|公斤"),
    ("mass", 1e-3, r"mcg(?![a-z])|[μu]g(?![a-z])|마이크로그램|微克"),
    ("mass", 1e-6, r"ng(?![a-z])"),
    ("mass", 1, r"mg(?![a-z])|밀리그램|毫克"),
    ("mass", 1e3, r"g(?![a-z])|그램|grams?(?![a-z])|克"),
    ("volume", 1, r"ml(?![a-z])|cc(?![a-z])|밀리리터|毫升"),
    ("volume", 100, r"dl(?![a-z])"),
    ("volume", 1e3, r"l(?![a-z])|리터|lit(?:er|re)s?(?![a-z])|升"),
    ("length", 1, r"mm(?![a-z])|밀리미터|毫米"),
    ("length", 10, r"cm(?![a-z])|센티미터|厘米"),
    ("time", 1 / 3600, r"초|sec(?:ond)?s?(?![a-z])|秒"),
    ("time", 1 / 60, r"분(?!의)|min(?:ute)?s?(?![a-z])|分钟|分(?!の)"),
    ("time", 1, r"시간|h(?:ou)?rs?(?![a-z])|h(?![a-z])|小时|時間"),
    ("time", 730, r"개월|달|months?(?![a-z])|个月|か月|ヶ月|カ月"),
    ("time", 168, r"주(?!사)|weeks?(?![a-z])|wks?(?![a-z])|周|週"),
    ("time", 8760, r"년|세|살|y(?:ea)?rs?(?![a-z])|年|岁|歳"),
    ("time", 24, r"일(?!반)|days?(?![a-z])|天|日"),
]
_UNIT_RE = [(dim, f, re.compile(r"[\s\-]{0,2}(?:" + p + ")")) for dim, f, p in _UNITS]
_ENUM = re.compile(r"\s?(?:가지|종류|种|種|つ)")  # "다음 3가지": 답변이 스스로 센 개수
_PHONE = re.compile(r"(?<!\d)\d{2,4}-\d{3,4}(?:-\d{4})?(?!\d)")
_HOTLINES = {109, 119, 129, 1330, 1339, 1388, 1393}  # 응급·상담 번호 (단위 없이 쓰였을 때만)

_CITE = re.compile(r"\[[\d,\s]+\]")
_WORDS = {
    "two": 2, "twice": 2, "second": 2, "double": 2, "three": 3, "third": 3, "four": 4, "fourth": 4, "five": 5, "fifth": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "half": 50,
    "ii": 2, "iii": 3, "iv": 4,
    "이틀": 2, "사흘": 3, "나흘": 4, "열흘": 10, "보름": 15, "절반": 50,
}
_WORD_RE = re.compile(r"(?<![a-z])(?:" + "|".join(k for k in _WORDS if k.isascii()) + r")(?![a-z])|(?:" + "|".join(k for k in _WORDS if not k.isascii()) + ")")
_KO_COUNT = {"두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10}
_KO_COUNT_RE = re.compile(r"(?<![가-힣])(" + "|".join(_KO_COUNT) + r")\s?(?:번|명|개|차례|달|주|살|시간|알|잔|배|곳|정|회|군데)")

# 숫자 없이 쓴 기간 1: "a day", "하루" → 24시간, "일주일" → 7일 (값은 시간 단위)
_ONE = {"hour": 1, "day": 24, "week": 168, "month": 730, "year": 8760, "하루": 24, "일주일": 168, "한 달": 730, "한달": 730}
_ONE_RE = re.compile(r"(?<![a-z])(?:an?|one)\s(hour|day|week|month|year)(?![a-z])|(하루|일주일|한 ?달)")


class _Num(NamedTuple):
    value: float
    dim: str = ""      # "" = 단위를 모름
    factor: float = 1


def _norm(text):
    return unicodedata.normalize("NFKC", text or "").replace("µ", "μ").lower()


def _numbers(norm, claim):
    """정규화한 글의 숫자 목록. claim=True(답변)면 약어 속 숫자(HbA1c, B12, COVID-19)·전화번호·스스로 센 개수를 뺀다."""
    norm = _CITE.sub(" ", norm)
    if claim:
        norm = _PHONE.sub(" ", norm)
        norm = re.sub(r"(?m)^\s*\d+[.)]\s", " ", norm)  # 목록 번호
    out = []
    pos = 0
    for m in re.finditer(_NUM, norm):
        if m.start() < pos:
            continue
        if claim and re.search(r"[a-z]-?$", norm[: m.start()]):
            continue
        value, end = float(m.group().replace(",", "")), m.end()
        if claim and re.match(r"[a-z]*\d", norm[end:]):  # 1c2 같은 코드
            continue
        mult = re.match(_MULT_RE, norm[end:])
        if mult:
            value *= _MULT[mult.group(1) or mult.group(2)]
            end += mult.end()
            more = re.match(r"\s?(\d+)\s?천", norm[end:]) if mult.group(1) == "만" else None  # "1만 2천"
            if more:
                value += int(more.group(1)) * 1e3
                end += more.end()
        pos = end
        rest = norm[end: end + 20]
        if claim and _ENUM.match(rest):
            continue
        dim, factor = next(((d, f) for d, f, p in _UNIT_RE if p.match(rest)), ("", 1))
        if claim and not dim and value in _HOTLINES:
            continue
        # "1일", "1회"의 1은 원문에 "daily", "a day"처럼 숫자 없이 쓰이는 일이 많아 용량·비율일 때만 본다
        if claim and value == 1 and dim not in ("mass", "volume", "percent"):
            continue
        out.append(_Num(value, dim, factor))
    if not claim:
        out += [_Num(_WORDS[m.group()]) for m in _WORD_RE.finditer(norm)]
        out += [_Num(1, "time", _ONE[m.group(1) or m.group(2)]) for m in _ONE_RE.finditer(norm)]
        out += [_Num(_KO_COUNT[m.group(1)]) for m in _KO_COUNT_RE.finditer(norm)]
    return out


def _same_number(a, b):
    """a: 답변의 숫자, b: 원문의 숫자"""
    if not a.dim or not b.dim:
        return a.value == b.value
    if {a.dim, b.dim} == {"tempC", "tempF"}:
        c, f = (a.value, b.value) if a.dim == "tempC" else (b.value, a.value)
        return abs((f - 32) * 5 / 9 - c) < 0.06
    if a.dim != b.dim:
        return False
    if a.factor == b.factor:
        return a.value == b.value
    x, y = a.value * a.factor, b.value * b.factor
    return abs(x - y) <= 0.005 * max(x, y)


# ---------------------------------------------------------------------------
# 약물명
# ---------------------------------------------------------------------------
# 한 줄 = 한 성분 (한국어, 영어, 다른 표기·상품명)
DRUGS = [line.split(",") for line in """
아세트아미노펜,acetaminophen,paracetamol,파라세타몰,타이레놀,tylenol
아스피린,aspirin,아세틸살리실산,acetylsalicylic acid
이부프로펜,ibuprofen,부루펜,advil
덱시부프로펜,dexibuprofen
나프록센,naproxen
디클로페낙,diclofenac
케토롤락,ketorolac
인도메타신,indomethacin,indometacin
멜록시캄,meloxicam
세레콕시브,쎄레콕시브,celecoxib
모르핀,몰핀,morphine
펜타닐,fentanyl
옥시코돈,oxycodone
코데인,codeine
트라마돌,tramadol
날록손,naloxone
가바펜틴,gabapentin
프레가발린,pregabalin
메트포르민,메트폴민,metformin
인슐린,insulin
글리메피리드,글리메피라이드,glimepiride
글리클라지드,글리클라자이드,gliclazide
글리벤클라미드,glibenclamide,glyburide
글리피지드,glipizide
피오글리타존,pioglitazone
아카보스,acarbose
시타글립틴,sitagliptin
리나글립틴,linagliptin
빌다글립틴,vildagliptin
다파글리플로진,dapagliflozin
엠파글리플로진,empagliflozin
카나글리플로진,canagliflozin
리라글루타이드,리라글루티드,liraglutide
세마글루타이드,세마글루티드,semaglutide
둘라글루타이드,둘라글루티드,dulaglutide
암로디핀,amlodipine
니페디핀,nifedipine
딜티아젬,diltiazem
베라파밀,verapamil
에날라프릴,enalapril
캅토프릴,captopril
라미프릴,ramipril
리시노프릴,lisinopril
페린도프릴,perindopril
로사르탄,로자탄,losartan
발사르탄,valsartan
칸데사르탄,candesartan
이르베사르탄,irbesartan
텔미사르탄,telmisartan
올메사르탄,olmesartan
사쿠비트릴,sacubitril
프로프라놀롤,propranolol
아테놀롤,atenolol
메토프롤롤,metoprolol
비소프롤롤,bisoprolol
카르베딜롤,carvedilol
라베탈롤,labetalol
푸로세미드,furosemide
토르세미드,토라세미드,torsemide,torasemide
스피로노락톤,spironolactone
히드로클로로티아지드,하이드로클로로티아지드,hydrochlorothiazide
니트로글리세린,nitroglycerin,glyceryl trinitrate
디곡신,digoxin
아미오다론,amiodarone
아토르바스타틴,atorvastatin
로수바스타틴,rosuvastatin
심바스타틴,simvastatin
프라바스타틴,pravastatin
에제티미브,ezetimibe
페노피브레이트,fenofibrate
와파린,warfarin
헤파린,heparin
에녹사파린,enoxaparin
리바록사반,rivaroxaban
아픽사반,apixaban
다비가트란,dabigatran
에독사반,edoxaban
클로피도그렐,clopidogrel
티카그렐러,티카그렐로,ticagrelor
프라수그렐,prasugrel
오메프라졸,omeprazole
에스오메프라졸,esomeprazole
란소프라졸,lansoprazole
판토프라졸,pantoprazole
라베프라졸,rabeprazole
파모티딘,famotidine
라니티딘,ranitidine
시메티딘,cimetidine
수크랄페이트,sucralfate
메토클로프라미드,metoclopramide
돔페리돈,domperidone
온단세트론,ondansetron
로페라미드,로페라마이드,loperamide
메살라민,메살라진,mesalamine,mesalazine
락툴로오스,락툴로스,lactulose
아목시실린,amoxicillin,amoxycillin
암피실린,ampicillin
페니실린,penicillin
클라불란산,clavulanic acid,clavulanate
세팔렉신,cephalexin,cefalexin
세프트리악손,ceftriaxone
세포탁심,cefotaxime
세파졸린,cefazolin
메로페넴,meropenem
이미페넴,imipenem
아지트로마이신,azithromycin
클래리트로마이신,클라리트로마이신,clarithromycin
에리트로마이신,erythromycin
독시사이클린,독시싸이클린,doxycycline
테트라사이클린,tetracycline
시프로플록사신,ciprofloxacin
레보플록사신,levofloxacin
목시플록사신,moxifloxacin
반코마이신,vancomycin
겐타마이신,젠타마이신,gentamicin
클린다마이신,clindamycin
메트로니다졸,metronidazole
트리메토프림,trimethoprim
설파메톡사졸,sulfamethoxazole
니트로푸란토인,nitrofurantoin
이소니아지드,아이소니아지드,isoniazid
리팜핀,리팜피신,rifampin,rifampicin
피라진아미드,pyrazinamide
에탐부톨,ethambutol
플루코나졸,fluconazole
이트라코나졸,itraconazole
케토코나졸,ketoconazole
테르비나핀,terbinafine
아시클로버,아시클로비르,acyclovir,aciclovir
발라시클로버,발라시클로비르,valacyclovir,valaciclovir
팜시클로버,팜시클로비르,famciclovir
오셀타미비르,oseltamivir,타미플루,tamiflu
자나미비르,zanamivir
렘데시비르,remdesivir
엔테카비르,entecavir
테노포비르,tenofovir
이버멕틴,ivermectin
알벤다졸,albendazole
프레드니솔론,prednisolone
프레드니손,prednisone
메틸프레드니솔론,methylprednisolone
덱사메타손,dexamethasone
하이드로코르티손,히드로코르티손,hydrocortisone
부데소니드,부데소나이드,budesonide
플루티카손,fluticasone
살부타몰,salbutamol,알부테롤,albuterol
살메테롤,salmeterol
포르모테롤,formoterol
티오트로퓸,티오트로피움,tiotropium
이프라트로퓸,이프라트로피움,ipratropium
몬테루카스트,montelukast
테오필린,theophylline
에피네프린,epinephrine,adrenaline,아드레날린
노르에피네프린,norepinephrine,noradrenaline,노르아드레날린
세티리진,cetirizine
레보세티리진,levocetirizine
로라타딘,loratadine
펙소페나딘,fexofenadine
디펜히드라민,diphenhydramine
클로르페니라민,chlorpheniramine,chlorphenamine
슈도에페드린,pseudoephedrine
에페드린,ephedrine
덱스트로메토르판,dextromethorphan
아세틸시스테인,acetylcysteine
플루옥세틴,fluoxetine
설트랄린,sertraline
파록세틴,paroxetine
에스시탈로프람,escitalopram
시탈로프람,citalopram
벤라팍신,venlafaxine
둘록세틴,duloxetine
부프로피온,bupropion
미르타자핀,mirtazapine
아미트리프틸린,amitriptyline
디아제팜,diazepam
로라제팜,lorazepam
알프라졸람,alprazolam
클로나제팜,clonazepam
미다졸람,midazolam
졸피뎀,zolpidem
멜라토닌,melatonin
할로페리돌,haloperidol
리스페리돈,risperidone
올란자핀,olanzapine
쿠에티아핀,quetiapine
아리피프라졸,aripiprazole
클로자핀,clozapine
탄산리튬,lithium
발프로산,발프로에이트,valproic acid,valproate
카르바마제핀,carbamazepine
페니토인,phenytoin
레비티라세탐,levetiracetam
라모트리진,lamotrigine
토피라메이트,topiramate
페노바르비탈,phenobarbital
레보도파,levodopa
도네페질,donepezil
메만틴,memantine
수마트립탄,sumatriptan
알로푸리놀,allopurinol
페북소스타트,febuxostat
콜히친,colchicine
메토트렉세이트,methotrexate
하이드록시클로로퀸,히드록시클로로퀸,hydroxychloroquine
클로로퀸,chloroquine
설파살라진,sulfasalazine
아자티오프린,azathioprine
사이클로스포린,시클로스포린,cyclosporine,ciclosporin
타크로리무스,tacrolimus
피메크로리무스,pimecrolimus
시클로포스파미드,사이클로포스파미드,cyclophosphamide
리툭시맙,rituximab
인플릭시맙,infliximab
아달리무맙,adalimumab
두필루맙,dupilumab
데노수맙,denosumab
트라스투주맙,trastuzumab
이마티닙,imatinib
타목시펜,tamoxifen
시스플라틴,cisplatin
알렌드로네이트,알렌드론산,alendronate,alendronic acid
리세드로네이트,리세드론산,risedronate
졸레드로네이트,졸레드론산,zoledronic acid,zoledronate
랄록시펜,raloxifene
테리파라타이드,teriparatide
레보티록신,levothyroxine,신지로이드,synthroid
메티마졸,methimazole
프로필티오우라실,propylthiouracil
탐스로신,탐술로신,tamsulosin
피나스테리드,finasteride
두타스테리드,dutasteride
실데나필,sildenafil,비아그라,viagra
타다라필,tadalafil
미녹시딜,minoxidil
이소트레티노인,isotretinoin
트레티노인,tretinoin
옥시토신,oxytocin
미소프로스톨,misoprostol
트라넥삼산,tranexamic acid
도부타민,dobutamine
아트로핀,atropine
리도카인,lidocaine
케타민,ketamine
프로포폴,propofol
""".strip().splitlines()]

_ALIAS = {_norm(a): names[0] for names in DRUGS for a in names}
# 긴 이름 먼저: "메틸프레드니솔론" 안의 "프레드니솔론"을 따로 세지 않는다. 영어는 단어 중간에서 시작하지 않는다
_DRUG_RE = re.compile("|".join(
    (r"(?<![a-z])" if a.isascii() else "") + re.escape(a) for a in sorted(_ALIAS, key=len, reverse=True)))

# 약물 어미: (한국어, 영어). 사전에 없는 약을 찾는다
_SUFFIXES = [
    ("스타틴", "statin"), ("사르탄", "sartan"), ("프릴", "pril"), ("프라졸", "prazole"), ("코나졸", "conazole"),
    ("마이신", "m[yi]cin"), ("실린", "cillin"), ("사이클린", "cycline"), ("플록사신", "floxacin"),
    ("글립틴", "gliptin"), ("글리플로진", "gliflozin"), ("글루타이드", "glutide"), ("시클로[버비]르?", "c[iy]clovir"),
    ("[가-힣]비르", "vir"), ("[주시무수루]맙", "mab"), ("티닙", "tinib"), ("졸람", "zolam"), ("제팜", "zepam"),
    ("세트론", "setron"), ("트립탄", "triptan"),
]
_SUFFIX_RE = [(re.compile(rf"[가-힣]{{2,}}?(?:{ko})"), re.compile(rf"(?<![a-z])[a-z]{{3,}}{en}(?![a-z])")) for ko, en in _SUFFIXES]


def _drugs(norm):
    """→ (사전에 있는 성분 집합, 어미로 찾은 이름 {이름: 계열 번호})"""
    known = {_ALIAS[m.group()] for m in _DRUG_RE.finditer(norm)}
    rest = _DRUG_RE.sub(" ", norm)
    other = {m.group(): i for i, pair in enumerate(_SUFFIX_RE) for p in pair for m in p.finditer(rest)}
    return known, other


def _drugs_ok(claim, source):
    known, other = _drugs(claim)
    if not known and not other:
        return True
    src_known, src_other = _drugs(source)
    if not known <= src_known:
        return False
    for name, group in other.items():
        if name in source:
            continue
        # 언어가 달라 이름을 비교할 수 없는 경우: 같은 계열의 (사전에 없는) 약이 원문에 있으면 통과
        if not any(g == group and s.isascii() != name.isascii() for s, g in src_other.items()):
            return False
    return True


# ---------------------------------------------------------------------------
# 문장 단위 대조
# ---------------------------------------------------------------------------
_CITES = r"(?:\s*\[[\d,\s]+\])*"
# 문장 끝: 마침표류 + 뒤따르는 인용 번호. 중국어·일본어 마침표(。！？)는 뒤에 공백이 없어도 끝으로 본다
_SENTENCE = re.compile(rf".+?(?:[.!?]+[\"'”’)*]*{_CITES}(?=\s|$)|[。！？]+[」』”*]*{_CITES}|$)")
_LEAD = re.compile(r"^\s*(?:[-*+•]\s+|\d+[.)]\s+|#+\s+|>\s*)?")  # 목록·제목 표시


class Result(NamedTuple):
    text: str
    removed: int
    kinds: tuple


def _problem(sentence, sources, question):
    """문장의 문제 종류 ("number" | "drug") 또는 None"""
    cited = {int(x) for g in _CITE.findall(sentence) for x in re.findall(r"\d+", g)}
    picked = [sources[n - 1] for n in sorted(cited) if 1 <= n <= len(sources)] or sources
    claim, source = _norm(_CITE.sub(" ", sentence)), "\n".join([*picked, question])
    nums = _numbers(claim, True)
    if nums:
        src_nums = _numbers(source, False)
        if not all(any(_same_number(a, b) for b in src_nums) for a in nums):
            return "number"
    return None if _drugs_ok(claim, source) else "drug"


def check(answer, sources, question=""):
    """sources: 답변에 준 청크 본문 목록 (번호 [1]부터 순서대로)"""
    # 줄 끝에서 하이픈으로 끊긴 영어 단어를 잇는다 ("met-\\nformin")
    src = [re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", _norm(s)) for s in sources]
    q = _norm(question)
    lines, kinds, removed = [], [], 0
    for line in answer.split("\n"):
        lead = _LEAD.match(line).group()
        kept, dropped = [], 0
        for m in _SENTENCE.finditer(line[len(lead):]):
            kind = _problem(m.group(), src, q)
            if kind:
                dropped += 1
                kinds.append(kind)
            else:
                kept.append(m.group())
        if not dropped:
            lines.append(line)
            continue
        removed += dropped
        body = "".join(kept).strip()
        if body:
            lines.append(lead + body)
    if not removed:
        return Result(answer, 0, ())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return Result(text, removed, tuple(sorted(set(kinds))))
