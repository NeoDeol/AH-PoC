// 프론트 다국어 테스트 (Node 내장 테스트 러너, 추가 설치 없음):  cd frontend && node --test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import { t, LANGUAGES, DEFAULT_LANG, normalizeLang, initialLang, deptName, evidenceLabel, _resources } from '../src/i18n/index.js';
import { citedSourceList, formatDeptRecommendation, formatHospitals, hospitalOptions } from '../src/chatHelper.js';
import { smallTalkReply, replyLang } from '../src/smallTalk.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..', '..');
const languageConfig = JSON.parse(readFileSync(path.join(repo, 'multilang', 'languages.json'), 'utf8'));
const deptCodes = [...readFileSync(path.join(repo, 'backend', 'dept_codes.py'), 'utf8').matchAll(/"([가-힣]+)":\s*"D\d+"/g)].map((m) => m[1]);

const keysOf = (res) => Object.keys(res).filter((k) => !k.startsWith('_') && k !== 'departments').sort();
const placeholders = (s) => [...String(s).matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();

test('지원 언어 목록 = multilang/languages.json, 모든 언어에 리소스 파일', () => {
  assert.equal(DEFAULT_LANG, languageConfig.default);
  assert.deepEqual(LANGUAGES.map((l) => l.code), languageConfig.languages.map((l) => l.code));
  for (const l of languageConfig.languages) assert.ok(_resources[l.code], `리소스 없음: ${l.code}`);
});

test('모든 언어의 키·자리표시자·119가 한국어와 같다', () => {
  const ko = _resources.ko;
  for (const [lang, res] of Object.entries(_resources)) {
    assert.deepEqual(keysOf(res), keysOf(ko), `${lang} 키 불일치`);
    for (const k of keysOf(ko)) {
      assert.ok(String(res[k]).trim(), `${lang}.${k} 비어 있음`);
      assert.deepEqual(placeholders(res[k]), placeholders(ko[k]), `${lang}.${k} 자리표시자`);
      assert.equal(String(res[k]).includes('119'), String(ko[k]).includes('119'), `${lang}.${k} 119`);
      assert.ok(!String(res[k]).includes('1339'), `${lang}.${k} 1339`);
    }
  }
});

test('진료과 번역: 백엔드 진료과 목록 + 판단 보류 전부', () => {
  assert.ok(deptCodes.length >= 20, '진료과 목록을 읽지 못함');
  for (const lang of ['en', 'zh', 'ja']) {
    const d = _resources[lang].departments;
    assert.deepEqual(Object.keys(d).sort(), [...deptCodes, '판단 보류'].sort(), `${lang} 진료과`);
  }
});

test('normalizeLang / initialLang', () => {
  assert.equal(normalizeLang('zh-TW'), 'zh');
  assert.equal(normalizeLang('en-US'), 'en');
  assert.equal(normalizeLang('ja_JP'), 'ja');
  assert.equal(normalizeLang('fr'), null);
  const store = (v) => ({ getItem: () => v });
  assert.equal(initialLang({ languages: ['fr-FR', 'ja-JP'], language: 'fr' }, store(null)), 'ja');
  assert.equal(initialLang({ languages: ['fr-FR'], language: 'fr' }, store(null)), 'ko'); // 지원하지 않으면 한국어
  assert.equal(initialLang({ languages: ['en-US'] }, store('zh')), 'zh'); // 저장한 선택 우선
  assert.equal(initialLang(null, null), 'ko');
});

test('t(): 자리표시자, 없는 키·언어는 한국어', () => {
  assert.equal(t('dept.ask', 'en', { dept: 'X' }), 'Would you like recommendations for nearby X hospitals?');
  assert.equal(t('app.send', 'fr'), '전송');
  assert.equal(t('no.such.key', 'en'), 'no.such.key');
});

test('진료과 표시는 번역 + 한국어 원문, 한국어 화면은 그대로', () => {
  assert.equal(deptName('신경과', 'en'), 'Neurology (신경과)');
  assert.equal(deptName('신경과', 'ko'), '신경과');
  assert.equal(deptName('없는과', 'zh'), '없는과');
  assert.equal(evidenceLabel('T4', '가이드라인', 'ja'), 'ガイドライン');
  assert.equal(evidenceLabel('T4', '가이드라인', 'ko'), '가이드라인');
});

// ---- 한국어 출력은 다국어 작업 전과 글자 하나까지 같다 ----
const DEPT = { department: '신경과', dept_code: 'D003', reason: '두통 증상입니다.', needs_emergency: false };

test('한국어: 진료과 추천 문구 불변', () => {
  assert.equal(
    formatDeptRecommendation(DEPT),
    '\n\n---\n\n**추천 진료과: 신경과**\n\n두통 증상입니다.\n\n근처 신경과 병원을 추천받으시겠어요?'
  );
  assert.equal(
    formatDeptRecommendation({ needs_emergency: true, department: '응급의학과' }),
    '\n\n---\n\n🚨 **응급 상황이 의심됩니다. 즉시 119에 연락하세요.**\n\n가까운 응급실을 찾아드릴까요?'
  );
});

test('복수 진료과: 이유와 함께 순서대로, 병원 검색 항목은 진료과마다 하나', () => {
  const ent = { department: '이비인후과', dept_code: 'D013', reason: '귀 문제일 수 있습니다.' };
  const neuro = { department: '신경과', dept_code: 'D003', reason: '뇌 문제일 수 있습니다.' };
  const multi = { ...ent, needs_emergency: false, departments: [ent, neuro] };
  assert.equal(
    formatDeptRecommendation(multi),
    '\n\n---\n\n**추천 진료과** (관련성이 높은 순)\n\n1. **이비인후과** — 귀 문제일 수 있습니다.\n2. **신경과** — 뇌 문제일 수 있습니다.\n\n병원을 찾을 진료과를 골라 주세요.'
  );
  assert.deepEqual(hospitalOptions(multi), [{ ...ent, needs_emergency: false }, { ...neuro, needs_emergency: false }]);
  // 1개면 예전 문구 그대로, 예전 응답 모양(departments 없음)도 동작
  assert.equal(formatDeptRecommendation({ ...DEPT, departments: [DEPT] }), formatDeptRecommendation(DEPT));
  assert.deepEqual(hospitalOptions(DEPT), [DEPT]);
  // 응급이면 하나, 판단 보류면 없음
  assert.equal(hospitalOptions({ ...multi, needs_emergency: true }).length, 1);
  assert.deepEqual(hospitalOptions({ department: '판단 보류', dept_code: null, reason: '', needs_emergency: false }), []);
});

test('한국어: 병원 목록 문구 불변, 다른 언어는 병원 이름·주소 그대로', () => {
  const res = { department: '신경과', hospitals: [{ name: '가나병원', addr: '서울 종로구', tel: '02-1', distance_km: 1.2, lat: 37.5, lon: 127 }] };
  const ko = formatHospitals(res);
  assert.ok(ko.startsWith('**근처 신경과 병원**\n\n1. **가나병원** · 1.2km\n   서울 종로구 · ☎ 02-1 · [지도]('));
  assert.ok(ko.endsWith('\n\n진료 시간과 진료 가능 여부는 방문 전 전화로 확인하세요.'));
  const en = formatHospitals(res, 'en');
  assert.ok(en.startsWith('**Nearby Neurology (신경과) hospitals**'));
  assert.ok(en.includes('**가나병원**') && en.includes('서울 종로구') && en.includes('[Map]('));
  assert.equal(formatHospitals({ hospitals: [] }), '근처에서 병원을 찾지 못했습니다.');
  assert.equal(formatHospitals({ hospitals: [], message: '서버 문구' }, 'ja'), '서버 문구');
});

test('근거 라벨: 한국어는 서버 라벨, 다른 언어는 T1~T7 번역', () => {
  const src = [{ num: 1, cited: true, evidence_type: 'T4', evidence_label: '가이드라인', src: 'who', text: 'x' }];
  assert.equal(citedSourceList(false, src)[0].label, 'T4 · 가이드라인');
  assert.equal(citedSourceList(false, src, 'zh')[0].label, 'T4 · 指南');
  assert.equal(citedSourceList(false, [{ num: 2, cited: true }])[0].src, '출처 미상');
});

test('인사·잡담: 한국어 답 불변, 중국어·일본어 인사', () => {
  assert.equal(
    smallTalkReply('안녕하세요~!!'),
    '안녕하세요! 어디가 불편하신가요? 증상이나 궁금한 질환을 말씀해 주시면 의학 자료를 찾아 설명해 드릴게요.'
  );
  assert.equal(smallTalkReply('hi'), _resources.ko['smalltalk.greeting']); // 화면 언어(기본 한국어)
  assert.equal(smallTalkReply('hi', 'en'), _resources.en['smalltalk.greeting']);
  assert.equal(smallTalkReply('你好'), _resources.zh['smalltalk.greeting']);
  assert.equal(smallTalkReply('谢谢！'), _resources.zh['smalltalk.thanks']);
  assert.equal(smallTalkReply('こんにちは'), _resources.ja['smalltalk.greeting']);
  assert.equal(smallTalkReply('ありがとうございます'), _resources.ja['smalltalk.thanks']);
  // 증상이 섞이면 잡담이 아니다 → 백엔드로
  assert.equal(smallTalkReply('안녕하세요 머리가 아파요'), null);
  assert.equal(smallTalkReply('你好，我头疼'), null);
  assert.equal(smallTalkReply('こんにちは、頭が痛いです'), null);
  assert.equal(replyLang('了解', 'ja'), 'ja');
  assert.equal(replyLang('了解', 'en'), 'zh');
});

test('위기 이후 고정 안내: 켜는 조건과 말풍선 중복 제거', async () => {
  const { startsMentalSupport, withoutPinned } = await import('../src/chatHelper.js');
  assert.equal(startsMentalSupport(null), false);
  assert.equal(startsMentalSupport({ flags: ['E1'] }), false);
  assert.equal(startsMentalSupport({ flags: ['E1_MENTAL'] }), true);
  assert.equal(startsMentalSupport({ flags: [], mental_session: true }), true);
  assert.equal(startsMentalSupport({ flags: [], notices: [{ type: 'MENTAL_INFO' }] }), false); // 정보 질문만은 고정 안 함
  const n = [{ type: 'E2', text: 'a' }, { type: 'MENTAL_INFO', text: 'b' }];
  assert.deepEqual(withoutPinned(n, true), [{ type: 'E2', text: 'a' }]);
  assert.deepEqual(withoutPinned(n, false), n);
  for (const lang of ['ko', 'en', 'zh', 'ja']) {
    const s = t('mental.pinned', lang);
    for (const num of ['109', '1588-9191', '1388', '1577-0199']) assert.ok(s.includes(num), `${lang} ${num}`);
    assert.ok(!s.includes('1339'));
  }
});

// ── 기능 마무리 (2026-12-12): 증례 분리 표시와 고지 ──
test('근거 두 영역: 증례 포함 / 증례만 / 증례 없음, 번호는 본문 인용 번호 그대로', async () => {
  const { splitSourceGroups } = await import('../src/chatHelper.js');
  const S = (num, type, extra = {}) => ({ num, cited: true, evidence_type: type, evidence_label: 'x', src: 's', text: 't', ...extra });
  // 증례 포함 (서버가 evidence_group을 준 경우)
  const mixed = citedSourceList(false, [
    S(1, 'T4', { evidence_group: 'confirmed' }),
    S(2, 'T3', { evidence_group: 'case' }),
    S(3, 'T2', { evidence_group: 'confirmed' }),
    { ...S(4, 'T3', { evidence_group: 'case' }), cited: false }, // 인용되지 않은 근거는 어느 영역에도 없다
  ]);
  let g = splitSourceGroups(mixed);
  assert.deepEqual(g.confirmed.map((s) => s.num), [1, 3]);
  assert.deepEqual(g.cases.map((s) => s.num), [2]);
  // 증례만 (evidence_group이 없는 예전 응답 → 유형 T3으로 판정)
  g = splitSourceGroups(citedSourceList(false, [S(2, 'T3'), S(5, 'T3')]));
  assert.deepEqual(g.confirmed, []);
  assert.deepEqual(g.cases.map((s) => s.num), [2, 5]);
  // 증례 없음 → 증례 영역 없음
  g = splitSourceGroups(citedSourceList(false, [S(1, 'T1'), S(2, 'T5'), S(3, 'T6'), S(4, 'T7')]));
  assert.deepEqual(g.cases, []);
  assert.deepEqual(g.confirmed.map((s) => s.num), [1, 2, 3, 4]);
  // 고지 문구 4개 언어
  assert.equal(t('sources.caseNotice', 'ko'), '한 명(또는 소수)의 사례이며, 모든 환자에게 일반화할 수 없습니다.');
  for (const lang of ['en', 'zh', 'ja']) assert.notEqual(t('sources.caseNotice', lang), t('sources.caseNotice', 'ko'));
});

// ── 기능 마무리 (2026-12-12): 지역 직접 선택 ──
test('지역 목록: 한국어 표기 유지, 다른 언어는 영어 표기 병기, 선택 완료 조건', async () => {
  const { REGION_LIST, regionName, sigunguList, regionReady, regionDisplay } = await import('../src/chatHelper.js');
  assert.equal(REGION_LIST.length, 16);
  const seoul = REGION_LIST.find((r) => r.ko === '서울특별시');
  assert.equal(seoul.sigungu.length, 25);
  for (const r of REGION_LIST) {
    assert.ok(r.en, r.ko);
    for (const g of r.sigungu) assert.ok(g.ko && g.en, `${r.ko} ${g.ko}`);
  }
  assert.equal(regionName(seoul, 'ko'), '서울특별시');
  assert.equal(regionName(seoul, 'en'), '서울특별시 (Seoul)');
  assert.equal(regionReady('', ''), false);
  assert.equal(regionReady('서울특별시', ''), false);
  assert.equal(regionReady('서울특별시', '강남구'), true);
  assert.equal(regionReady('서울특별시', '수원시'), false);
  assert.equal(regionReady('세종특별자치시', ''), true); // 시·군·구가 없는 시·도
  assert.deepEqual(sigunguList('세종특별자치시'), []);
  assert.equal(regionDisplay({ sido: '서울특별시', sigungu: '강남구' }, 'ko'), '서울특별시 강남구');
  assert.equal(regionDisplay({ sido: '서울특별시', sigungu: '강남구' }, 'zh'), '서울특별시 강남구 (Gangnam-gu, Seoul)');
});

test('지역 검색 결과: 정렬 기준 표시, 거리 없음, 0건 안내 (병원 이름·주소는 번역하지 않음)', () => {
  const region = { sido: '서울특별시', sigungu: '강남구' };
  const res = { type: 'general', department: '신경과', region, sort: 'name',
    hospitals: [{ name: '가나신경과의원', addr: '서울특별시 강남구 1', tel: '02-1', distance_km: null, lat: 37.5, lon: 127 }] };
  const ko = formatHospitals(res);
  assert.ok(ko.startsWith('**서울특별시 강남구 신경과 병원**\n\n_정렬: 위치 정보가 없어 거리순이 아닙니다'), ko);
  assert.ok(ko.includes('1. **가나신경과의원**\n'), '거리(km)를 표시하지 않음');
  assert.ok(!ko.includes('km'));
  const en = formatHospitals(res, 'en');
  assert.ok(en.includes('in 서울특별시 강남구 (Gangnam-gu, Seoul)') && en.includes('**가나신경과의원**') && en.includes('서울특별시 강남구 1'));
  assert.ok(en.includes('not by distance'));
  // 거리순 결과는 정렬 기준을 "가까운 순"으로 표시
  const near = formatHospitals({ ...res, sort: 'distance', region: { sido: '서울특별시', sigungu: '강남구' },
    hospitals: [{ ...res.hospitals[0], distance_km: 0.4 }] });
  assert.ok(near.startsWith('**근처 신경과 병원**\n\n_정렬: 현재 위치에서 가까운 순_'));
  // 0건: 일반은 서버 안내, 응급은 지역 안내 + 서버 안내(119)
  assert.equal(formatHospitals({ ...res, hospitals: [], message: '선택한 지역에서 해당 진료과 병원을 찾지 못했습니다.' }),
    '선택한 지역에서 해당 진료과 병원을 찾지 못했습니다.');
  const em = formatHospitals({ type: 'emergency', region: { sido: '세종특별자치시', sigungu: '' }, sort: 'name', hospitals: [],
    message: '응급 상황이 의심됩니다. 즉시 119에 연락하거나 가까운 응급실을 방문하세요.' });
  assert.ok(em.startsWith('세종특별자치시에서 응급의료기관을 찾지 못했습니다.') && em.includes('119'));
  const emList = formatHospitals({ type: 'emergency', region, sort: 'name', hospitals: res.hospitals }, 'ja');
  assert.ok(emList.startsWith('**서울특별시 강남구 (Gangnam-gu, Seoul)の救急医療機関**'));
});

// ── 답변 뒤 기능 (2026-12-31): 질문 제안·평가·진료 준비 카드 ──
test('답변 뒤 기능을 붙이는 조건: 응급·위기·잡담·보류', async () => {
  const { afterAnswer } = await import('../src/chatHelper.js');
  const on = (data, show = true) => Object.entries(afterAnswer({ answer: '답', intent: 'medical', emergency: null, ...data }, show))
    .filter(([, v]) => v).map(([k]) => k).join();
  assert.equal(on({}), 'followups,feedback,card,cardSource');
  assert.equal(on({ intent: undefined }), 'followups,feedback,card,cardSource');
  assert.equal(on({ insufficient: true }), 'feedback,card,cardSource');
  assert.equal(on({ emergency: { flags: ['E2'] } }), 'feedback,card,cardSource');
  assert.equal(on({ emergency: { flags: ['E1'] } }), 'feedback,cardSource');
  assert.equal(on({ emergency: { flags: ['E1'] }, answer: '' }, false), 'cardSource');
  assert.equal(on({ intent: 'emergency', emergency: { flags: ['E1_MENTAL'] }, answer: '' }, false), '');
  for (const intent of ['smalltalk', 'off_topic', 'translate']) assert.equal(on({ intent }), '');
});

test('진료 준비 카드: 직접 쓴 말만 최근 10개, 복사 문구는 두 언어', async () => {
  const { cardMessages, cardIsEmpty, cardToText } = await import('../src/chatHelper.js');
  const user = (text, cardSource) => ({ sender: 'user', text, cardSource });
  assert.deepEqual(cardMessages([user('머리가 아파요', true), user('제안 질문', false), user('안녕'), { sender: 'bot', text: '답', cardSource: true }]), ['머리가 아파요']);
  assert.equal(cardMessages(Array.from({ length: 12 }, (_, i) => user(String(i), true)))[0], '2');
  assert.ok(cardIsEmpty({ items: [], questions: [] }));
  const row = { text: 'I have a headache.', ko: '머리가 아픕니다.' };
  const card = { lang: 'en', items: [{ key: 'main', ...row }], questions: [row] };
  const en = cardToText(card);
  assert.ok(en.includes('- Main symptom / 주요 증상: I have a headache.\n  머리가 아픕니다.'), en);
  assert.ok(en.includes(t('card.note', 'en')) && en.includes(t('card.note', 'ko')));
  const ko = cardToText({ ...card, lang: 'ko' });
  assert.ok(ko.includes('- 주요 증상: 머리가 아픕니다.') && !ko.includes('headache'));
});
