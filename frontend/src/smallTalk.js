// 인사·잡담 필터
// 메시지 전체가 인사/감사/작별/맞장구/도움말 표현으로만 이루어져 있을 때만 잡담으로 본다.
// "안녕하세요 머리가 아파요"처럼 증상이 섞이면 잡담이 아니므로 그대로 백엔드로 보낸다.

const KINDS = {
  thanks: [
    /^(고마워요|고마워|고맙습니다|고맙다|감사해요|감사합니다|감사드립니다|감사|땡큐|thankyou|thanks|thank|thx|ㄳ|ㄱㅅ)/,
  ],
  bye: [
    /^(잘가요|잘가|잘있어요|잘있어|안녕히계세요|안녕히가세요|다음에봐요|다음에봐|수고하세요|수고했어요|수고했어|수고|바이바이|바이|byebye|bye|ㅂㅂ|ㅂㅇ)/,
  ],
  help: [
    /^(너는누구야|넌누구야|너누구야|누구야|누구세요|뭐할수있어|무엇을할수있나요|뭘할수있어|어떻게써|사용법|도움말|help)/,
  ],
  greeting: [
    /^(안녕하세요|안녕하십니까|안녕|반갑습니다|반가워요|반가워|처음뵙겠습니다|좋은아침|하이|ㅎㅇ|hello|hi|hey)/,
  ],
  ack: [
    /^(알겠습니다|알겠어요|알겠어|알았어요|알았어|그렇구나|그렇군요|오케이|okay|ok|ㅇㅋ|좋아요|좋아|아하|그래요|그래|넵|넹|네|예|응|ㅇㅇ)/,
    /^[ㅋㅎㅠㅜ]+/,
  ],
};

// 여러 표현이 섞였을 때 어떤 답을 줄지 우선순위
const PRIORITY = ['thanks', 'bye', 'help', 'greeting', 'ack'];

const REPLIES = {
  greeting:
    '안녕하세요! 어디가 불편하신가요? 증상이나 궁금한 질환을 말씀해 주시면 의학 자료를 찾아 설명해 드릴게요.',
  thanks: '도움이 되었다니 다행이에요. 더 궁금한 증상이 있으면 언제든 물어봐 주세요.',
  bye: '건강하세요! 증상이 심해지면 꼭 병원 진료를 받아 보세요.',
  ack: '더 궁금한 점이 있으면 편하게 물어봐 주세요.',
  help:
    '저는 AH-PoC 의료 정보 챗봇이에요. 증상이나 질환을 말씀해 주시면\n\n' +
    '1. 의학 자료를 근거로 설명하고\n' +
    '2. 알맞은 진료과를 추천하고\n' +
    '3. 원하시면 근처 병원도 찾아 드려요.\n\n' +
    '예: "당뇨병 초기 증상은?", "머리가 아프고 열이 나요"',
};

// 잡담이면 답변 문구를, 아니면 null을 돌려준다
export function smallTalkReply(message) {
  // 공백·문장부호·이모지를 지우고 소문자로 ("안녕하세요~!!" → "안녕하세요")
  let rest = (message || '').toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
  if (!rest) return null;

  const found = new Set();
  while (rest) {
    let matched = false;
    for (const kind of PRIORITY) {
      for (const re of KINDS[kind]) {
        const m = rest.match(re);
        if (m) {
          found.add(kind);
          rest = rest.slice(m[0].length);
          matched = true;
          break;
        }
      }
      if (matched) break;
    }
    if (!matched) return null; // 인사·잡담이 아닌 내용이 남아 있음 → 백엔드로
  }

  const kind = PRIORITY.find((k) => found.has(k));
  return REPLIES[kind];
}
