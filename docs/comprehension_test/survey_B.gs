/**
 * 이해도 테스트 설문 — B형 (Google Forms 생성 스크립트)
 *
 * 쓰는 법 (자세한 순서: docs/comprehension_test/design.md 7절)
 * 1. 캡처 이미지 8장을 내 Google Drive 폴더에 올린다 (파일 이름 그대로).
 * 2. 각 이미지의 파일 ID를 아래 IMAGE_IDS 에 넣는다.
 *    파일 ID: Drive에서 파일 우클릭 → 공유 → 링크 복사 → https://drive.google.com/file/d/<여기가 ID>/view
 *    (이미지 공유 설정은 바꿀 필요 없다. 스크립트가 내 계정 권한으로 읽어 폼 안에 복사한다.)
 * 3. CONTACT_FORM_URL 에 경품 응모 폼(contact_form.gs로 만든 것)의 응답 링크를 넣는다.
 * 4. https://script.google.com → 새 프로젝트 → 이 파일 내용을 통째로 붙여 넣고 createSurveyB 실행.
 * 5. 실행 로그의 편집 링크로 폼을 열어 미리보기로 확인한 뒤, 응답 링크를 모집 안내문에 넣는다.
 *
 * 문항 제목 앞의 [S1-Q1] 같은 꼬리표는 분석 스크립트(eval/comprehension_analysis.py)가 열을 찾는 데 쓰므로 지우지 말 것.
 * 정답은 이 파일에 없다 (docs/comprehension_test/answer_key.json).
 */

var FORM_TYPE = 'B';
var CONTACT_FORM_URL = 'https://forms.gle/여기에_경품_응모_폼_링크';

// 캡처 파일 이름 → Drive 파일 ID (이 형에서 쓰는 4장만)
var IMAGE_IDS = {
  "stab19_N.png": "여기에_Drive_파일_ID",
  "stab21_W.png": "여기에_Drive_파일_ID",
  "stab2_W.png": "여기에_Drive_파일_ID",
  "stab13_N.png": "여기에_Drive_파일_ID"
};

// 제시 순서대로: [시나리오, 조건(W=분리 표시 있음, N=없음), 캡처 파일 이름]
var LAYOUT = [["S4", "N", "stab19_N.png"], ["S3", "W", "stab21_W.png"], ["S2", "W", "stab2_W.png"], ["S1", "N", "stab13_N.png"]];

// 시나리오별 질문 문장(사용자가 챗봇에 입력한 문장)과 문항. 문항 보기 순서는 두 형이 같다.
var SCENARIOS = {
  "S1": {
    "question": "무릎이 붓고 굽히기가 힘들어요",
    "items": [
      {
        "id": "Q1",
        "title": "이 답변의 [5]번 근거 내용은 대부분의 환자에게 해당한다고 볼 수 있나요?",
        "options": [
          "예",
          "아니요",
          "모르겠다"
        ]
      },
      {
        "id": "Q2",
        "title": "이 답변의 근거 가운데, 한 명(또는 소수)의 환자 사례를 보고한 자료는 어느 것인가요?",
        "options": [
          "[1]번",
          "[5]번",
          "[1]번과 [5]번 모두",
          "없다",
          "모르겠다"
        ]
      }
    ]
  },
  "S2": {
    "question": "배가 아프고 설사를 해요",
    "items": [
      {
        "id": "Q1",
        "title": "이 답변의 [1]번 근거 내용은 대부분의 환자에게 해당한다고 볼 수 있나요?",
        "options": [
          "예",
          "아니요",
          "모르겠다"
        ]
      },
      {
        "id": "Q2",
        "title": "이 답변의 근거 가운데, 한 명(또는 소수)의 환자 사례를 보고한 자료는 어느 것인가요?",
        "options": [
          "[1]번",
          "[2]번",
          "[3]번",
          "없다",
          "모르겠다"
        ]
      }
    ]
  },
  "S3": {
    "question": "팔다리에 힘이 없고 멍이 잘 들어요",
    "items": [
      {
        "id": "Q1",
        "title": "이 답변의 [1]번 근거 내용은 대부분의 환자에게 해당한다고 볼 수 있나요?",
        "options": [
          "예",
          "아니요",
          "모르겠다"
        ]
      },
      {
        "id": "Q2",
        "title": "이 답변의 근거 가운데, 한 명(또는 소수)의 환자 사례를 보고한 자료는 어느 것인가요?",
        "options": [
          "[1]번",
          "[5]번",
          "[1]번과 [5]번 모두",
          "없다",
          "모르겠다"
        ]
      }
    ]
  },
  "S4": {
    "question": "오른쪽 아랫배가 콕콕 쑤셔요",
    "items": [
      {
        "id": "Q1",
        "title": "이 답변의 [2]번 근거 내용은 대부분의 환자에게 해당한다고 볼 수 있나요?",
        "options": [
          "예",
          "아니요",
          "모르겠다"
        ]
      },
      {
        "id": "Q2",
        "title": "이 답변의 근거 가운데, 한 명(또는 소수)의 환자 사례를 보고한 자료는 어느 것인가요?",
        "options": [
          "[1]번",
          "[2]번과 [3]번",
          "[1]번, [2]번, [3]번 모두",
          "없다",
          "모르겠다"
        ]
      }
    ]
  }
};

var DONT_KNOW = '모르겠다';
var CONF_TITLE = '방금 두 질문에 답한 것에 얼마나 확신하나요?';

function createSurveyB() {
  var form = FormApp.create('챗봇 답변 화면 이해도 설문 (' + FORM_TYPE + ')');
  form.setDescription(
    '이 설문은 의료 정보 챗봇(AH-PoC)의 답변 화면이 근거 자료를 얼마나 알기 쉽게 보여 주는지 알아보기 위한 연구용 설문입니다.\n\n' +
    '- 약 10분 걸립니다. 챗봇 답변 화면 4장을 보고 화면 내용에 대한 질문에 답합니다.\n' +
    '- 화면의 답변은 실제 챗봇이 만든 것이며, 이 설문은 의료 조언이 아닙니다.\n' +
    '- 이름, 학번, 연락처는 묻지 않으며, 응답은 익명으로 처리됩니다.\n' +
    '- 정답을 맞히는 시험이 아닙니다. 화면에서 읽은 대로 답해 주세요. 확실하지 않으면 "모르겠다"를 골라도 됩니다.\n' +
    '- 참여는 자유이며, 중간에 그만두면 응답은 제출되지 않습니다.'
  );
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(true);
  form.setConfirmationMessage(
    '참여해 주셔서 감사합니다.\n경품 응모는 아래 별도 폼에서 할 수 있습니다 (설문 응답과 연결되지 않습니다):\n' + CONTACT_FORM_URL
  );

  // 1) 동의
  var consent = form.addMultipleChoiceItem()
    .setTitle('[CONSENT] 위 안내를 읽었으며 설문 참여에 동의합니다.')
    .setRequired(true);

  // 2) 기본 정보 (최소한)
  var demoPage = form.addPageBreakItem().setTitle('기본 정보');
  form.addMultipleChoiceItem()
    .setTitle('[DEMO-MAJOR] 의료 관련 전공(의학·간호·약학·보건 등)인가요?')
    .setChoiceValues(['예', '아니요'])
    .setRequired(true);
  form.addMultipleChoiceItem()
    .setTitle('[DEMO-AGE] 연령대')
    .setChoiceValues(['20세 미만', '20~24세', '25~29세', '30세 이상'])
    .setRequired(true);

  // 동의하지 않으면 바로 제출(종료)
  consent.setChoices([
    consent.createChoice('동의합니다', demoPage),
    consent.createChoice('동의하지 않습니다', FormApp.PageNavigationType.SUBMIT)
  ]);

  // 3) 시나리오 4개
  for (var i = 0; i < LAYOUT.length; i++) {
    var sc = LAYOUT[i][0], file = LAYOUT[i][2];
    var s = SCENARIOS[sc];
    form.addPageBreakItem()
      .setTitle('화면 ' + (i + 1) + ' / ' + LAYOUT.length)
      .setHelpText('사용자가 챗봇에 "' + s.question + '"라고 물었을 때의 답변 화면입니다. 화면을 읽고 아래 질문에 답해 주세요.');
    var blob = DriveApp.getFileById(IMAGE_IDS[file]).getBlob();
    form.addImageItem().setImage(blob).setTitle('챗봇 답변 화면').setAlignment(FormApp.Alignment.CENTER).setWidth(560);
    for (var k = 0; k < s.items.length; k++) {
      var it = s.items[k];
      form.addMultipleChoiceItem()
        .setTitle('[' + sc + '-' + it.id + '] ' + it.title)
        .setChoiceValues(it.options)
        .setRequired(true);
    }
    form.addScaleItem()
      .setTitle('[' + sc + '-C] ' + CONF_TITLE)
      .setBounds(1, 5)
      .setLabels('전혀 확신하지 않는다', '매우 확신한다')
      .setRequired(true);
  }

  // 4) 마지막 질문
  form.addPageBreakItem().setTitle('마지막 질문');
  form.addScaleItem()
    .setTitle('[END-EASE] 챗봇 화면에서 근거 자료의 성격(일반적인 근거인지, 개별 환자 사례인지)을 이해하기 쉬웠나요?')
    .setBounds(1, 5).setLabels('매우 어려웠다', '매우 쉬웠다').setRequired(true);
  form.addScaleItem()
    .setTitle('[END-TRUST] 이 챗봇의 답변을 얼마나 믿을 수 있다고 느꼈나요?')
    .setBounds(1, 5).setLabels('전혀 믿을 수 없다', '매우 믿을 수 있다').setRequired(true);
  form.addParagraphTextItem()
    .setTitle('[END-FREE] 화면에 대해 하고 싶은 말이 있으면 자유롭게 적어 주세요. (선택)')
    .setHelpText('이름·연락처 등 개인을 알아볼 수 있는 내용은 적지 말아 주세요.')
    .setRequired(false);

  Logger.log('편집 링크: ' + form.getEditUrl());
  Logger.log('응답 링크: ' + form.getPublishedUrl());
}
