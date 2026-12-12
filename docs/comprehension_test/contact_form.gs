/**
 * 이해도 테스트 — 경품 응모용 연락처 폼 (설문과 분리)
 *
 * 쓰는 법
 * 1. https://script.google.com → 새 프로젝트 → 이 파일 내용을 통째로 붙여 넣는다.
 * 2. 함수 목록에서 createContactForm 을 고르고 [실행] (처음 한 번 권한 허용).
 * 3. 실행 로그에 나온 "응답 링크"를 설문 A·B 스크립트의 CONTACT_FORM_URL 에 넣는다.
 *
 * - 설문 응답과 연결되는 정보(설문 형, 응답 시각, 응답 내용)는 받지 않는다. 그래서 연락처로 설문 응답을 찾을 수 없다.
 * - 이메일 자동 수집과 로그인 요구는 켜지 않는다.
 */
function createContactForm() {
  var form = FormApp.create('[AH-PoC 이해도 설문] 경품 응모 (설문 응답과 분리)');
  form.setDescription(
    '설문에 참여해 주셔서 감사합니다.\n' +
    '이 폼은 경품 발송만을 위한 것이며, 설문 응답과 연결되지 않습니다 (설문 응답은 익명으로 처리됩니다).\n\n' +
    '[개인정보 수집·이용 안내]\n' +
    '- 목적: 설문 참여 경품 발송\n' +
    '- 항목: 연락처(휴대전화 번호 또는 이메일 중 하나)\n' +
    '- 보유·이용 기간: 경품 발송 완료 후 즉시 파기\n' +
    '- 동의를 거부할 수 있으며, 거부하면 경품을 받을 수 없습니다. 설문 참여에는 영향이 없습니다.'
  );
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(false);

  form.addMultipleChoiceItem()
    .setTitle('개인정보 수집·이용에 동의하십니까?')
    .setChoiceValues(['동의합니다'])
    .setRequired(true);

  form.addTextItem()
    .setTitle('연락처 (휴대전화 번호 또는 이메일)')
    .setHelpText('경품 발송에만 쓰고, 발송 후 즉시 파기합니다.')
    .setRequired(true);

  form.setConfirmationMessage('응모가 접수되었습니다. 감사합니다.');
  Logger.log('편집 링크: ' + form.getEditUrl());
  Logger.log('응답 링크: ' + form.getPublishedUrl());
}
