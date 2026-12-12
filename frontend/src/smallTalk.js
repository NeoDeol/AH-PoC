// 인사·잡담 필터
// 메시지 전체가 인사/감사/작별/맞장구/도움말 표현으로만 이루어져 있을 때만 잡담으로 본다.
// "안녕하세요 머리가 아파요"처럼 증상이 섞이면 잡담이 아니므로 그대로 백엔드로 보낸다.
// 다국어(2026-12-12): 중국어·일본어 인사 표현을 더하고, 답 문구는 i18n 리소스(smalltalk.*)에서 고른다.
import { t, normalizeLang } from './i18n/index.js';

const KINDS = {
  thanks: [
    /^(고마워요|고마워|고맙습니다|고맙다|감사해요|감사합니다|감사드립니다|감사|땡큐|thankyou|thanks|thank|thx|ㄳ|ㄱㅅ)/,
    /^(非常感谢|谢谢你|谢谢您|谢谢|多谢|感谢)/,
    /^(ありがとうございました|ありがとうございます|ありがとう|どうもありがとう|サンキュー)/,
  ],
  bye: [
    /^(잘가요|잘가|잘있어요|잘있어|안녕히계세요|안녕히가세요|다음에봐요|다음에봐|수고하세요|수고했어요|수고했어|수고|바이바이|바이|byebye|bye|ㅂㅂ|ㅂㅇ)/,
    /^(再见|拜拜|回头见)/,
    /^(さようなら|さよなら|またね|バイバイ|失礼します)/,
  ],
  help: [
    /^(너는누구야|넌누구야|너누구야|누구야|누구세요|뭐할수있어|무엇을할수있나요|뭘할수있어|어떻게써|사용법|도움말|help)/,
    /^(你是谁|你能做什么|怎么用|使用方法|帮助)/,
    /^(あなたは誰ですか|あなたは誰|何ができますか|何ができる|使い方|ヘルプ)/,
  ],
  greeting: [
    /^(안녕하세요|안녕하십니까|안녕|반갑습니다|반가워요|반가워|처음뵙겠습니다|좋은아침|하이|ㅎㅇ|hello|hi|hey)/,
    /^(你好|您好|早上好|晚上好|嗨|哈喽)/,
    /^(こんにちは|こんばんは|おはようございます|おはよう|はじめまして|やあ)/,
  ],
  ack: [
    /^(알겠습니다|알겠어요|알겠어|알았어요|알았어|그렇구나|그렇군요|오케이|okay|ok|ㅇㅋ|좋아요|좋아|아하|그래요|그래|넵|넹|네|예|응|ㅇㅇ)/,
    /^[ㅋㅎㅠㅜ]+/,
    /^(好的|知道了|明白了|明白|好吧|嗯)/,
    /^(わかりました|分かりました|了解です|了解|なるほど|はい|うん)/,
  ],
};

// 여러 표현이 섞였을 때 어떤 답을 줄지 우선순위
const PRIORITY = ['thanks', 'bye', 'help', 'greeting', 'ack'];

// 답 문구는 i18n 리소스의 smalltalk.<kind> (한국어 문구는 다국어 작업 전과 같다)

// 답할 언어: 메시지 글자로 정한다 (백엔드 multilang.detect와 같은 원칙: 메시지 언어 > 화면 언어).
// 한글 → ko, 가나 → ja, 한자만 → 화면 언어가 zh/ja면 그것, 아니면 zh. 라틴·기타 → 화면 언어 ("hi"는 화면 언어로 답한다)
export function replyLang(message, uiLang) {
  const ui = normalizeLang(uiLang) || 'ko';
  const m = message || '';
  if (/[\uac00-\ud7a3\u3131-\u318e]/.test(m)) return 'ko';
  if (/[\u3040-\u30ff]/.test(m)) return 'ja';
  if (/[\u4e00-\u9fff]/.test(m)) return ui === 'ja' || ui === 'zh' ? ui : 'zh';
  return ui;
}

// 잡담이면 답변 문구를, 아니면 null을 돌려준다. uiLang: 화면 언어 (생략하면 한국어)
export function smallTalkReply(message, uiLang) {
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
  return t(`smalltalk.${kind}`, replyLang(message, uiLang));
}
