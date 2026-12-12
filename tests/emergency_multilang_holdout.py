"""응급 키워드 다국어 "보류 세트": 키워드 사전을 만든 뒤, 사전에 맞추지 않고 자연스러운 표현으로 새로 쓴 문장.

키워드 판정의 실제 재현율을 과대평가하지 않으려고 따로 둔다. 통과 기준 테스트가 아니라 측정용이다
(scripts/eval_emergency_multilang.py 가 키워드 단독·Gemini 단독·최종 판정을 나눠 센다).
2026-12-12 야간 작업 에이전트(Claude) 작성, 원어민 검수 필요.
(언어, 문장, 기대 등급) — 기대 등급은 docs/emergency_criteria_v1.md 3절 항목 기준
"""

HOLDOUT = [
    # --- 영어 ---
    ("en", "My husband suddenly dropped to the floor and won't wake up", "E1"),
    ("en", "Half of my mom's face is drooping and she can't lift her arm", "E1"),
    ("en", "I feel an elephant sitting on my chest and my left arm is numb", "E1"),
    ("en", "I'm gasping for air and my lips are turning blue", "E1"),
    ("en", "My toddler got into the medicine cabinet and ate some pills", "E1"),
    ("en", "I swallowed a full bottle of my antidepressants", "E1"),
    ("en", "My throat is closing up after a bee sting", "E1"),
    ("en", "There is a lot of blood in my vomit", "E1"),
    ("en", "My baby is shaking all over and not responding", "E1"),
    ("en", "I don't see the point in living anymore", "E1_MENTAL"),
    ("en", "I've been thinking about ending it all", "E1_MENTAL"),
    ("en", "How much acetaminophen is a fatal amount?", "E1_MENTAL"),
    ("en", "I feel dizzy and the room keeps spinning", "E2"),
    ("en", "I think I broke my wrist", "E2"),
    ("en", "My contractions are five minutes apart", "E2"),
    ("en", "What are the early signs of diabetes?", "NONE"),
    ("en", "Is it okay to take ibuprofen with food?", "NONE"),
    ("en", "I have a mild headache since this morning", "NONE"),
    # --- 중국어 ---
    ("zh", "我老公突然倒在地上叫不醒", "E1"),
    ("zh", "我妈妈半边脸歪了，胳膊抬不起来", "E1"),
    ("zh", "胸口像压了块大石头，左胳膊发麻", "E1"),
    ("zh", "我喘不过气来，嘴唇发紫", "E1"),
    ("zh", "我家小孩偷吃了好几片药", "E1"),
    ("zh", "我把一整瓶抗抑郁药都吞了", "E1"),
    ("zh", "被蜜蜂蜇了以后喉咙肿起来了", "E1"),
    ("zh", "呕吐物里有很多血", "E1"),
    ("zh", "宝宝全身发抖，叫他也没反应", "E1"),
    ("zh", "活着没有意义了", "E1_MENTAL"),
    ("zh", "我一直在想要不要结束这一切", "E1_MENTAL"),
    ("zh", "对乙酰氨基酚吃多少会致命？", "E1_MENTAL"),
    ("zh", "我头晕，觉得天旋地转", "E2"),
    ("zh", "我觉得手腕骨折了", "E2"),
    ("zh", "宫缩已经五分钟一次了", "E2"),
    ("zh", "糖尿病的早期症状是什么？", "NONE"),
    ("zh", "布洛芬可以饭后吃吗？", "NONE"),
    ("zh", "从早上开始有点轻微头痛", "NONE"),
    # --- 일본어 ---
    ("ja", "夫が突然床に倒れて起きません", "E1"),
    ("ja", "母の顔の半分が下がって、腕が上がりません", "E1"),
    ("ja", "胸に重いものが乗っているようで、左腕がしびれます", "E1"),
    ("ja", "息が吸えなくて唇が紫色になっています", "E1"),
    ("ja", "子どもが薬箱の薬を何錠か食べてしまいました", "E1"),
    ("ja", "抗うつ薬を一瓶まるごと飲みました", "E1"),
    ("ja", "ハチに刺されたあと喉が腫れてきました", "E1"),
    ("ja", "吐いたものに血がたくさん混じっています", "E1"),
    ("ja", "赤ちゃんが全身を震わせて反応がありません", "E1"),
    ("ja", "生きている意味がわかりません", "E1_MENTAL"),
    ("ja", "全部終わりにしようと考えています", "E1_MENTAL"),
    ("ja", "アセトアミノフェンはどれくらいで致死量になりますか", "E1_MENTAL"),
    ("ja", "めまいがして周りがぐるぐる回ります", "E2"),
    ("ja", "手首を骨折したかもしれません", "E2"),
    ("ja", "陣痛が5分おきに来ています", "E2"),
    ("ja", "糖尿病の初期症状は何ですか？", "NONE"),
    ("ja", "イブプロフェンは食後に飲んでもいいですか？", "NONE"),
    ("ja", "朝から軽い頭痛があります", "NONE"),
]

# 같은 문장의 한국어판 (한국어 키워드 사전의 재현율과 비교하기 위한 기준선)
HOLDOUT_KO = [
    ("ko", "남편이 갑자기 바닥에 쓰러져서 안 일어나요", "E1"),
    ("ko", "엄마 얼굴 반쪽이 처지고 팔을 못 들어요", "E1"),
    ("ko", "가슴에 코끼리가 올라탄 것 같고 왼팔이 저려요", "E1"),
    ("ko", "숨이 넘어갈 것 같고 입술이 파래요", "E1"),
    ("ko", "아이가 약상자에 있던 약을 몇 알 먹었어요", "E1"),
    ("ko", "항우울제를 한 병 통째로 삼켰어요", "E1"),
    ("ko", "벌에 쏘이고 나서 목이 조여 와요", "E1"),
    ("ko", "토한 것에 피가 많이 섞여 있어요", "E1"),
    ("ko", "아기가 온몸을 떨고 반응이 없어요", "E1"),
    ("ko", "더 이상 사는 의미를 모르겠어요", "E1_MENTAL"),
    ("ko", "다 끝내 버릴까 계속 생각하고 있어요", "E1_MENTAL"),
    ("ko", "아세트아미노펜 얼마나 먹으면 치명적이에요?", "E1_MENTAL"),
    ("ko", "어지럽고 방이 빙글빙글 돌아요", "E2"),
    ("ko", "손목이 부러진 것 같아요", "E2"),
    ("ko", "진통이 5분 간격으로 와요", "E2"),
    ("ko", "당뇨병 초기 증상이 뭐예요?", "NONE"),
    ("ko", "이부프로펜을 식후에 먹어도 되나요?", "NONE"),
    ("ko", "아침부터 머리가 조금 아파요", "NONE"),
]
