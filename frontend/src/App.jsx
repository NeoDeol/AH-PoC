import React, { useState, useRef, useEffect } from 'react';
import { marked } from 'marked';
import ahPocLogo from './Ah_poc_logo.png';
import settingsLogo from './setting_logo.png';
import botProfile from './botprofile.png';
import './App.css';
import './darkmode.css';
import {
  citedSourceList,
  formatDeptRecommendation,
  formatHospitals,
  hospitalOptions,
  splitNotices,
  shouldShowAnswer,
  startsMentalSupport,
  withoutPinned,
  splitSourceGroups,
  REGION_LIST,
  regionName,
  sigunguList,
  regionReady,
  regionDisplay,
  afterAnswer,
  cardMessages,
  cardIsEmpty,
  cardLabel,
  cardToText,
} from './chatHelper';
import { smallTalkReply } from './smallTalk';
import { t, LANGUAGES, deptName, initialLang, saveLang, normalizeLang } from './i18n/index.js';

const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

// 목업 모드: 답변·근거·진료과만 Vite 개발 서버의 Gemini 목업 엔드포인트(mockGemini.js)로 만든다.
// 병원 검색은 목업 모드에서도 실제 백엔드(/api/hospitals)를 쓴다.
const CHAT_URL = USE_MOCK ? '/mock-api/chat' : `${API_BASE_URL}/api/chat`;
const HOSPITALS_URL = `${API_BASE_URL}/api/hospitals`;
// 답변 뒤 기능(질문 제안·카드·평가)도 실제 백엔드를 쓴다. 제안은 실패하면 버튼이 안 나올 뿐이다.
const FOLLOWUPS_URL = `${API_BASE_URL}/api/followups`;
const VISIT_CARD_URL = `${API_BASE_URL}/api/visit-card`;
const FEEDBACK_URL = `${API_BASE_URL}/api/feedback`;

const postJson = async (url, body) => {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
};
// 목업 안내 문구는 i18n 리소스 app.mockNotice

// 대화 구분용 ID. 보내지 않으면 서버가 IP로 사용자를 구분해서
// 같은 와이파이 사용자끼리 대화 기록·위기 판정(E1-정신 30분 표시)이 섞인다.
// sessionStorage에 두어 같은 탭에서는 새로고침해도 유지되고, 새 탭을 열면 새 세션이 된다.
const SESSION_KEY = 'ahpoc_session_id';

const newSessionId = () => {
  // randomUUID는 localhost·HTTPS에서만 있으므로 없으면 직접 만든다
  if (window.crypto?.randomUUID) return window.crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
};

const getSessionId = () => {
  try {
    let id = window.sessionStorage.getItem(SESSION_KEY);
    if (!id) {
      id = newSessionId();
      window.sessionStorage.setItem(SESSION_KEY, id);
    }
    return id;
  } catch {
    // 저장소를 못 쓰는 환경(사생활 보호 모드 등)에서는 페이지를 연 동안만 유지한다
    if (!getSessionId.fallback) getSessionId.fallback = newSessionId();
    return getSessionId.fallback;
  }
};

// 위치를 못 받은 이유별 안내 문구: i18n 리소스 location.insecure / unsupported / 1 / 2 / 3
const LOCATION_ERROR_KEYS = new Set(['insecure', 'unsupported', '1', '2', '3']);
const locationError = (reason, lang, fallback) =>
  LOCATION_ERROR_KEYS.has(String(reason)) ? t(`location.${reason}`, lang) : fallback;

// 브라우저에서 현재 위치를 받아온다.
// 성공: { lat, lon } / 실패: { error: 안내 문구 }
// (localhost 또는 HTTPS 환경에서만 동작)
const getUserLocation = (lang) =>
  new Promise((resolve) => {
    if (!window.isSecureContext) return resolve({ error: locationError('insecure', lang) });
    if (!navigator.geolocation) return resolve({ error: locationError('unsupported', lang) });

    navigator.geolocation.getCurrentPosition(
      (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude }),
      (err) => {
        console.warn('위치 정보 오류:', err.code, err.message);
        resolve({ error: locationError(err.code, lang, err.message) });
      },
      { timeout: 10000, maximumAge: 5 * 60 * 1000 } // 5분 이내 위치는 재사용
    );
  });

function App() {
  // 화면 언어: 저장해 둔 선택 → 브라우저 언어 → 한국어
  const [lang, setLang] = useState(() => initialLang());
  // 페이지를 열 때마다(새로고침 포함) 언어 선택 화면부터 보여 준다. 고른 뒤에는 설정에서 바꾼다
  const [langChosen, setLangChosen] = useState(false);

  // 상태 관리 (첫 인사는 언어를 바꾸면 따라 바뀌도록 문구 키로 둔다)
  const [messages, setMessages] = useState([
    {
      id: 1,
      sender: 'bot',
      textKey: 'app.greeting',
    },
  ]);
  const [inputText, setInputText] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  // 위기(E1_MENTAL) 판정 이후 이 화면을 연 동안 상담 번호를 작은 고정 안내로 남긴다 (메모리에만)
  const [mentalPinned, setMentalPinned] = useState(false);

  // 말풍선 id → 이어서 물어볼 질문 목록 / 평가 { value: 'up'|'down'|'none', status: 'saved'|'failed' } / 카드 복사 결과.
  // messages에 넣으면 바뀔 때마다 맨 아래로 스크롤되므로 따로 둔다
  const [followups, setFollowups] = useState({});
  const [ratings, setRatings] = useState({});
  const [copyState, setCopyState] = useState({});

  // 설정 패널 상태
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [isDarkMode, setIsDarkMode] = useState(false);
  const [fontSize, setFontSize] = useState(16);

  // 스크롤 자동 이동을 위한 Ref
  const chatRef = useRef(null);
  const nearBottomRef = useRef(true);
  const messagesEndRef = useRef(null);

  // 사용자 위치 (첫 질문 때 한 번 받아서 재사용)
  const locationRef = useRef(null);
  const fillPercent = ((fontSize - 12) / (24 - 12)) * 100;

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping]);

  // 질문 제안은 답변보다 늦게 온다. 위로 올려 읽고 있으면 화면을 움직이지 않는다
  useEffect(() => {
    if (nearBottomRef.current) scrollToBottom();
  }, [followups]);

  // 화면 언어: <html lang> (CJK 글꼴 선택·스크린리더 발음) + 저장
  useEffect(() => {
    document.documentElement.lang = lang;
    saveLang(lang);
  }, [lang]);

  // 다크모드 적용 (body 클래스 제어)
  useEffect(() => {
    if (isDarkMode) {
      document.body.classList.add('dark-mode');
    } else {
      document.body.classList.remove('dark-mode');
    }
  }, [isDarkMode]);

  const chooseLang = (code) => {
    setLang(code);
    setLangChosen(true);
  };

  // 메시지 전송 핸들러
  const handleSendMessage = (e) => {
    e?.preventDefault();
    if (!inputText.trim() || isTyping) return;
    setInputText('');
    sendMessage(inputText);
  };

  // suggested: "이어서 물어볼 질문" 버튼으로 보낸 질문 (사용자가 직접 한 말이 아니므로 진료 준비 카드에 쓰지 않는다)
  const sendMessage = async (text, suggested = false) => {
    const trimmed = text.trim();
    if (!trimmed || isTyping) return;

    // 1. 사용자 메시지 추가
    const userMsg = {
      id: Date.now(),
      sender: 'user',
      text: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);

    // 인사·잡담이면 백엔드(검색·진료과 추천)를 거치지 않고 바로 답한다
    const smallTalk = smallTalkReply(trimmed, lang);
    if (smallTalk) {
      addBotMessage(smallTalk);
      return;
    }

    setIsTyping(true);

    // 2. 백엔드(RAG API) 연동 또는 목업 응답
    try {
      // 이 단계에서는 위치를 보내지 않는다 (진료과 추천만)
      const response = await fetch(CHAT_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        // lang: 화면 언어. 답변 언어는 서버가 메시지에서 감지하고, 애매할 때(한자만 있는 짧은 질문 등) 이 값을 쓴다
        body: JSON.stringify({ message: trimmed, session_id: getSessionId(), lang }),
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();

      const insufficient = Boolean(data.insufficient);
      // 말풍선 안의 근거·진료과·병원 안내 문구는 화면 언어가 아니라 답변 언어로 보여 준다
      // (서버가 한국어일 때는 lang을 보내지 않는다)
      const bubbleLang = normalizeLang(data.lang) || 'ko';
      // 목업 모드: 답변·근거·진료과 모두 Gemini가 만든 예시라는 안내를 붙인다
      const deptText =
        formatDeptRecommendation(data.hospital, bubbleLang) + (USE_MOCK ? t('app.mockNotice', bubbleLang) : '');
      // 응급 안내는 본문과 따로 그린다 (E1·E1_MENTAL·E2는 앞, MENTAL_INFO는 뒤)
      const { before: noticesBefore, after: noticesAfterAll } = splitNotices(data.emergency);
      // 위기 판정 이후에는 상담 번호를 입력창 위 고정 안내로 보여 주고, 말풍선의 같은 안내는 뺀다.
      // 큰 안내(E1·E2·E1_MENTAL)는 그 턴의 말풍선에만 나오고 다음 턴에는 서버가 다시 보내지 않으면 나오지 않는다.
      const pinned = mentalPinned || startsMentalSupport(data.emergency);
      if (pinned && !mentalPinned) setMentalPinned(true);
      const noticesAfter = withoutPinned(noticesAfterAll, pinned);
      // 응급 턴에서 answer가 비었거나 insufficient이면 본문을 숨긴다
      const showAnswer = shouldShowAnswer(data.answer, insufficient, data.emergency);
      // 말풍선 순서: 답변 → 참고 근거(번호 버튼) → 진료과 안내
      // 본문이 없으면 진료과 안내 앞의 구분선은 떼어낸다
      const botText = showAnswer ? data.answer || '' : '';
      const tailText = showAnswer ? deptText : deptText.replace(/^\s*---\s*/, '');

      const extras = afterAnswer(data, showAnswer);
      const botId = Date.now() + 1;

      setMessages((prev) => [
        ...prev.map((m) => (m.id === userMsg.id ? { ...m, cardSource: extras.cardSource && !suggested } : m)),
        {
          id: botId,
          extras,
          feedback: { id: newSessionId(), intent: data.intent || null, insufficient }, // 평가용 임의 ID (세션 ID와 무관)
          sender: 'bot',
          text: botText,
          tailText,
          uiLang: bubbleLang, // 답변·안내 문구의 언어. 이어지는 병원 검색 안내도 이 언어를 쓴다
          noticesBefore,
          noticesAfter,
          sources: showAnswer ? citedSourceList(insufficient, data.sources, bubbleLang) : [],
          openSource: null, // 펼친 근거 번호 (없으면 null)
          // 원문과 맞지 않는 수치·약물명이 있어 서버가 뺀 문장 수
          omitted: showAnswer ? data.omitted || 0 : 0,
          // 진료과가 정해졌거나 응급이면 병원 검색 버튼을 붙인다 (진료과마다 하나, 누른 버튼은 목록에서 뺀다)
          hospitalOffers: hospitalOptions(data.hospital),
          multiDept: hospitalOptions(data.hospital).length > 1,
        },
      ]);
      if (extras.followups) loadFollowups(botId, trimmed, data.answer, normalizeLang(data.lang) || 'ko');
    } catch (error) {
      console.error('Error:', error);
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          sender: 'bot',
          text: t('app.errorChat', lang, { error: error.message }),
        },
      ]);
    } finally {
      setIsTyping(false);
    }
  };

  // uiLang: 문구의 언어 (생략하면 화면 언어)
  const addBotMessage = (text, uiLang) => {
    setMessages((prev) => [
      ...prev,
      { id: Date.now() + Math.random(), sender: 'bot', text, uiLang },
    ]);
  };

  // 이어서 물어볼 질문: 답변을 보여 준 뒤 따로 받아 온다 (기다리지 않는다)
  const loadFollowups = async (msgId, question, answer, answerLang) => {
    try {
      const { questions } = await postJson(FOLLOWUPS_URL, { question, answer, lang: answerLang });
      if (!questions?.length) return;
      const el = chatRef.current;
      nearBottomRef.current = !el || el.scrollHeight - el.scrollTop - el.clientHeight < 120;
      setFollowups((prev) => ({ ...prev, [msgId]: questions }));
    } catch (error) {
      console.warn('이어서 물어볼 질문 오류:', error.message);
    }
  };

  // 도움됨/아쉬움: 질문·답변 내용은 보내지 않는다. 같은 버튼을 다시 누르면 취소
  const rate = async (msg, value) => {
    const before = ratings[msg.id];
    if (before?.status === 'saving') return;
    const next = before?.value === value ? 'none' : value;
    setRatings((prev) => ({ ...prev, [msg.id]: { value: next, status: 'saving' } }));
    try {
      await postJson(FEEDBACK_URL, { ...msg.feedback, rating: next, lang: msg.uiLang });
      setRatings((prev) => ({ ...prev, [msg.id]: { value: next, status: 'saved' } }));
    } catch (error) {
      console.warn('평가 저장 오류:', error.message);
      setRatings((prev) => ({ ...prev, [msg.id]: { value: before?.value || 'none', status: 'failed' } }));
    }
  };

  // 진료 준비 카드: 이 화면에서 사용자가 직접 쓴 증상·질문만 보낸다
  const makeCard = async (cardLang) => {
    if (isTyping) return;
    setIsTyping(true);
    try {
      const card = await postJson(VISIT_CARD_URL, { messages: cardMessages(messages), lang: cardLang });
      if (cardIsEmpty(card)) addBotMessage(t('card.empty', cardLang));
      else setMessages((prev) => [...prev, { id: Date.now() + Math.random(), sender: 'bot', text: '', card }]);
    } catch (error) {
      console.error('Error:', error);
      addBotMessage(t('card.failed', cardLang));
    } finally {
      setIsTyping(false);
    }
  };

  const copyCard = async (msg) => {
    let result = 'card.copied';
    try {
      await navigator.clipboard.writeText(cardToText(msg.card));
    } catch {
      result = 'card.copyFailed'; // 권한이 없거나 HTTPS·localhost가 아닐 때
    }
    setCopyState((prev) => ({ ...prev, [msg.id]: result }));
  };

  // 참고 근거 번호 버튼: 누르면 그 근거 전문을 펼치고, 같은 번호를 다시 누르면 접는다
  const toggleSource = (msgId, num) => {
    setMessages((prev) =>
      prev.map((m) =>
        m.id === msgId ? { ...m, openSource: m.openSource === num ? null : num } : m
      )
    );
  };

  // 병원 검색 버튼 목록 바꾸기 (offers: 남길 진료과 목록)
  const setHospitalOffers = (msgId, offers) => {
    setMessages((prev) => prev.map((m) => (m.id === msgId ? { ...m, hospitalOffers: offers } : m)));
  };

  // "근처 병원 추천받기" 버튼 응답 처리. offers: 누르기 전의 버튼 목록, dept: 누른 진료과 (거절이면 null)
  // msgLang: 버튼이 달린 말풍선의 언어
  const handleHospitalOffer = async (msgId, offers, dept, multi, msgLang) => {
    if (isTyping) return;

    // 누른 버튼은 숨긴다. 복수 진료과면 다른 진료과 버튼은 남기고, 거절하면 모두 숨긴다
    setHospitalOffers(msgId, dept ? offers.filter((d) => d !== dept) : []);

    let answerText = t('user.decline', msgLang);
    if (dept?.needs_emergency) answerText = t('user.findEmergency', msgLang);
    else if (dept && multi) answerText = t('offer.dept', msgLang, { dept: deptName(dept.department, msgLang) });
    else if (dept) answerText = t('user.findHospital', msgLang);

    setMessages((prev) => [
      ...prev,
      { id: Date.now(), sender: 'user', text: answerText },
    ]);

    if (!dept) {
      addBotMessage(t('bot.declined', msgLang), msgLang);
      return;
    }

    setIsTyping(true);

    try {
      // 이 시점에 처음으로 위치 허용 팝업이 뜬다
      if (!locationRef.current) {
        const location = await getUserLocation(msgLang);

        if (location.error) {
          // 오류 안내 대신 지역 선택(시·도 → 시·군·구)을 보여 준다. 고른 지역은 이 화면 상태에만 두고 저장하지 않는다.
          // 위치 권한을 바꾼 뒤 다시 시도할 수 있도록 원래 버튼도 다시 보여 준다.
          setHospitalOffers(msgId, offers);
          setMessages((prev) => [
            ...prev,
            {
              id: Date.now() + Math.random(),
              sender: 'bot',
              text: t('region.prompt', msgLang) + (dept.needs_emergency ? t('hospital.call119', msgLang) : ''),
              uiLang: msgLang,
              regionPick: { dept, sido: '', sigungu: '', done: false },
            },
          ]);
          return;
        }

        // 성공한 위치만 저장해서 다음 검색에 재사용
        locationRef.current = location;
      }

      await fetchHospitals(dept, { lat: locationRef.current.lat, lon: locationRef.current.lon }, msgLang);
    } catch (error) {
      console.error('Error:', error);
      addBotMessage(
        (error.userMessage || t('hospital.errorLoad', msgLang, { error: error.message })) +
          (dept.needs_emergency ? t('hospital.call119', msgLang) : ''),
        msgLang
      );
    } finally {
      setIsTyping(false);
    }
  };

  // 병원 검색 API 호출 → 결과 말풍선. where: { lat, lon } 또는 { region: { sido, sigungu } }
  const fetchHospitals = async (dept, where, msgLang) => {
    const response = await fetch(HOSPITALS_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...dept,
        ...where,
        lang: msgLang, // 안내 문구(message) 언어. 진료과(department)는 한국어 코드값 그대로 보낸다
      }),
    });
    if (!response.ok) {
      // 백엔드가 보낸 안내 문구(detail)가 있으면 그것을 보여준다 (422는 detail이 배열이라 제외)
      let detail = null;
      try {
        const body = await response.json();
        if (typeof body?.detail === 'string') detail = body.detail;
      } catch {
        // JSON이 아닌 응답이면 기본 문구 사용
      }
      const err = new Error(`HTTP ${response.status}`);
      err.userMessage = detail;
      throw err;
    }
    const result = await response.json();

    addBotMessage(formatHospitals(result, msgLang), msgLang);
  };

  // 지역 선택 상자 값 변경 (시·도를 바꾸면 시·군·구는 비운다)
  const updateRegionPick = (msgId, patch) => {
    setMessages((prev) =>
      prev.map((m) => (m.id === msgId && m.regionPick ? { ...m, regionPick: { ...m.regionPick, ...patch } } : m))
    );
  };

  // "이 지역에서 찾기": 좌표 없이 지역으로 검색한다
  const handleRegionSearch = async (msgId) => {
    if (isTyping) return;
    const msg = messages.find((m) => m.id === msgId);
    const pick = msg?.regionPick;
    if (!pick || !regionReady(pick.sido, pick.sigungu)) return;
    const msgLang = msg.uiLang || lang;
    const region = { sido: pick.sido, sigungu: sigunguList(pick.sido).length ? pick.sigungu : '' };

    updateRegionPick(msgId, { done: true });
    setMessages((prev) => [
      ...prev,
      { id: Date.now(), sender: 'user', text: t('region.userPicked', msgLang, { region: regionDisplay(region, msgLang) }) },
    ]);
    setIsTyping(true);
    try {
      await fetchHospitals(pick.dept, { region }, msgLang);
    } catch (error) {
      console.error('Error:', error);
      addBotMessage(
        (error.userMessage || t('hospital.errorLoad', msgLang, { error: error.message })) +
          (pick.dept.needs_emergency ? t('hospital.call119', msgLang) : ''),
        msgLang
      );
      updateRegionPick(msgId, { done: false }); // 다시 시도할 수 있게
    } finally {
      setIsTyping(false);
    }
  };

  // Enter 키 입력 처리
  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
      handleSendMessage(e);
    }
  };

  // 마크다운 HTML 변환
  const renderMarkdown = (text) => {
    // 링크는 새 탭으로 열어서 채팅 화면이 사라지지 않게 한다
    const html = marked
      .parse(text || '')
      .replace(/<a href=/g, '<a target="_blank" rel="noopener noreferrer" href=');
    return { __html: html };
  };

  // 참고 근거: 번호 버튼만 보여주고, 누른 번호의 제목·출처·전문을 아래에 펼친다.
  // 전문은 마크다운이 아닌 일반 텍스트로 그린다 (원문 줄바꿈 유지).
  // 확인된 근거(T1·T2·T4~T7)와 개별 증례(T3)를 두 영역으로 나눠 보여 준다. 번호는 답변 본문의 [n] 그대로.
  // 증례가 없으면 증례 영역을 그리지 않는다 (확인된 근거만 있으면 예전 모양 그대로 제목 아래 버튼만).
  const renderSourceButtons = (msg, items) => (
    <div className="source-buttons">
      {items.map((s) => (
        <button
          key={s.num}
          type="button"
          className={`source-btn ${s.group === 'case' ? 'source-btn-case' : ''} ${msg.openSource === s.num ? 'active' : ''}`}
          onClick={() => toggleSource(msg.id, s.num)}
          aria-expanded={msg.openSource === s.num}
          title={`${s.label} (${s.src})`}
        >
          [{s.num}]
        </button>
      ))}
    </div>
  );

  const renderSources = (msg) => {
    const list = msg.sources || [];
    if (list.length === 0) return null;
    const open = list.find((s) => s.num === msg.openSource);
    const { confirmed, cases } = splitSourceGroups(list);
    return (
      <div className="sources">
        <div className="sources-title">{t('sources.title', msg.uiLang || lang)}</div>
        {cases.length === 0 ? (
          renderSourceButtons(msg, confirmed)
        ) : (
          <>
            {confirmed.length > 0 && (
              <div className="source-group source-group-confirmed">
                <div className="source-group-title">{t('sources.confirmedTitle', msg.uiLang || lang)}</div>
                {renderSourceButtons(msg, confirmed)}
              </div>
            )}
            <div className="source-group source-group-case">
              <div className="source-group-title">{t('sources.caseTitle', msg.uiLang || lang)}</div>
              {renderSourceButtons(msg, cases)}
              <p className="source-case-notice" role="note">{t('sources.caseNotice', msg.uiLang || lang)}</p>
            </div>
          </>
        )}
        {open && (
          <div className="source-detail">
            <div className="source-head">
              <strong>
                [{open.num}] {open.label}
              </strong>{' '}
              <span className="source-src">({open.src})</span>
            </div>
            <div className="source-text">{open.text || t('sources.noText', msg.uiLang || lang)}</div>
          </div>
        )}
      </div>
    );
  };

  // 말풍선 본문: 문구 키(textKey)로 둔 메시지(첫 인사)는 현재 화면 언어로 그린다
  const msgText = (msg) => (msg.textKey ? t(msg.textKey, lang) : msg.text);

  // 응급 안내 말풍선들. 문구는 서버의 text를 그대로 marked로 그린다.
  // 등급별 색은 notice-E1 / notice-E1_MENTAL / notice-E2 / notice-MENTAL_INFO 클래스로 구분한다.
  const renderNotices = (notices) =>
    (notices || []).map((n, i) => (
      <div
        key={`${n.type}-${i}`}
        className={`message bot-message markdown notice notice-${n.type}`}
        role={n.type === 'MENTAL_INFO' ? 'note' : 'alert'}
        dangerouslySetInnerHTML={renderMarkdown(n.text)}
      />
    ));

  // 진료 준비 카드. 한국어가 아니면 사용자 언어 아래에 한국어를 함께 적어 병원에서 그대로 보여 줄 수 있게 한다
  const renderCard = (msg) => {
    const { card } = msg;
    const both = (r) => (
      <>
        {card.lang !== 'ko' && <span lang={card.lang}>{r.text}</span>}
        <span lang="ko" className="card-ko">{r.ko}</span>
      </>
    );
    return (
      <section className="message bot-message visit-card" aria-label={t('card.title', card.lang)}>
        <h2>{cardLabel('card.title', card.lang)}</h2>
        {card.items.length > 0 && (
          <>
            <h3>{cardLabel('card.symptoms', card.lang)}</h3>
            <dl>
              {card.items.map((item, i) => (
                <div key={i}>
                  <dt>{cardLabel(`card.${item.key}`, card.lang)}</dt>
                  <dd>{both(item)}</dd>
                </div>
              ))}
            </dl>
          </>
        )}
        {card.questions.length > 0 && (
          <>
            <h3>{cardLabel('card.questions', card.lang)}</h3>
            <ol>
              {card.questions.map((q, i) => (
                <li key={i}>{both(q)}</li>
              ))}
            </ol>
          </>
        )}
        <p className="card-note" role="note">
          {t('card.note', card.lang)}
          {card.lang !== 'ko' && <span lang="ko">{t('card.note', 'ko')}</span>}
        </p>
        <button type="button" className="offer-btn" onClick={() => copyCard(msg)}>{t('card.copy', card.lang)}</button>
        <span className="card-copy-state" role="status">{copyState[msg.id] ? t(copyState[msg.id], card.lang) : ''}</span>
      </section>
    );
  };

  // 답변 평가 버튼 (답변마다)
  const renderFeedback = (msg) => {
    const l = msg.uiLang;
    const rating = ratings[msg.id];
    const note = rating?.status === 'failed' ? 'feedback.failed'
      : rating?.status === 'saved' && rating.value !== 'none' ? 'feedback.thanks' : null;
    return (
      <div className="feedback" role="group" aria-label={t('feedback.label', l)}>
        {[['up', '👍'], ['down', '👎']].map(([value, icon]) => (
          <button
            key={value}
            type="button"
            className={`feedback-btn ${rating?.value === value ? 'active' : ''}`}
            aria-pressed={rating?.value === value}
            onClick={() => rate(msg, value)}
          >
            <span aria-hidden="true">{icon}</span> {t(`feedback.${value}`, l)}
          </button>
        ))}
        <span className="feedback-note" role="status">{note ? t(note, l) : ''}</span>
      </div>
    );
  };

  // 질문 제안과 카드 버튼은 가장 최근 의학 답변에만 보여 준다
  const lastAnswerId = messages.findLast((m) => m.extras?.cardSource || m.extras?.feedback)?.id;
  const hasCardSource = cardMessages(messages).length > 0;
  const renderNextSteps = (msg) => {
    if (msg.id !== lastAnswerId) return null;
    const l = msg.uiLang;
    return (
      <>
        {msg.extras.card && hasCardSource && (
          <div className="offer-buttons">
            <button type="button" className="offer-btn" onClick={() => makeCard(l)} disabled={isTyping}>
              📋 {t('card.make', l)}
            </button>
          </div>
        )}
        {followups[msg.id] && (
          <div className="followups" role="group" aria-label={t('followups.title', l)}>
            <div className="followups-title">{t('followups.title', l)}</div>
            {followups[msg.id].map((q) => (
              <button key={q} type="button" lang={l} className="followup-btn" onClick={() => sendMessage(q, true)} disabled={isTyping}>
                {q}
              </button>
            ))}
          </div>
        )}
      </>
    );
  };

  if (!langChosen) {
    return (
      <div className="chat-container">
        <div className="chat-header">
          <img src={ahPocLogo} alt={t('app.logoAlt', lang)} className="ahpoc_logo" />
          <h1>AH-PoChat</h1>
        </div>
        <main className="lang-picker">
          {/* 아직 어떤 언어를 읽는지 모르므로 안내를 모든 언어로 보여 준다 */}
          <h2 id="lang-picker-title" className="lang-picker-title">
            {LANGUAGES.map((l) => (
              <span key={l.code} lang={l.code}>
                {t('langPicker.title', l.code)}
              </span>
            ))}
          </h2>
          <div className="lang-picker-buttons" role="group" aria-labelledby="lang-picker-title">
            {LANGUAGES.map((l) => (
              <button key={l.code} type="button" lang={l.code} onClick={() => chooseLang(l.code)}>
                {l.native}
              </button>
            ))}
          </div>
        </main>
        <p className="medical-disclaimer">{t('app.disclaimer', lang)}</p>
      </div>
    );
  }

  return (
    <div className={`chat-container ${isDarkMode ? 'dark' : ''}`}>
      {/* 헤더 영역 */}
      <div className="chat-header">
        <img
          src={ahPocLogo}
          alt={t('app.logoAlt', lang)}
          className="ahpoc_logo"
        />

        <h1>AH-PoChat</h1>

        {/* 설정 버튼 및 패널 */}
        <div className="settings-wrapper">
          <button
            className="settings-btn"
            onClick={() => setIsSettingsOpen((prev) => !prev)}
            aria-label={t('settings.open', lang)}
          >
            <img
              src={settingsLogo}
              alt={t('settings.alt', lang)}
              className="settings-logo"
            />
          </button>

          {isSettingsOpen && (
            <div className="settings-panel">
              <button
                className="close-btn"
                onClick={() => setIsSettingsOpen(false)}
                aria-label={t('settings.close', lang)}
              >
                ✖
              </button>

              <div className="darkmode-setting">
                <span>{t('settings.darkMode', lang)}</span>
                <label className="switch">
                  <input
                    type="checkbox"
                    checked={isDarkMode}
                    onChange={(e) => setIsDarkMode(e.target.checked)}
                  />
                  <span className="slider"></span>
                </label>
              </div>

              <div className="font-size-setting">
                <label htmlFor="font-size-slider">
                  {t('settings.fontSize', lang, { size: fontSize })}
                </label>
                <input
                  type="range"
                  id="font-size-slider"
                  min="12"
                  max="24"
                  value={fontSize}
                  onChange={(e) => setFontSize(Number(e.target.value))}
                  style={{ '--fill': `${fillPercent}%` }}
                />
              </div>

              <div className="language-setting">
                <label htmlFor="language-select">{t('settings.language', lang)}</label>
                <select
                  id="language-select"
                  value={lang}
                  onChange={(e) => setLang(normalizeLang(e.target.value) || 'ko')}
                >
                  {LANGUAGES.map((l) => (
                    <option key={l.code} value={l.code} lang={l.code}>
                      {l.native}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 메시지 출력 영역 */}
      <div
        className="chat-messages"
        ref={chatRef}
        style={{ fontSize: `${fontSize}px` }}
      >
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`message-wrapper ${msg.sender}`}
          >
            {msg.sender === 'user' ? (
              <div className="message user-message">{msg.text}</div>
            ) : (
              <>
                <img
                  src={botProfile}
                  alt={t('app.botAlt', lang)}
                  className="bot-profile"
                />
                <div className="bot-content">
                  {renderNotices(msg.noticesBefore)}
                  {((msgText(msg) || '').trim() || (msg.tailText || '').trim()) && (
                    <div className="message bot-message">
                      {(msgText(msg) || '').trim() && (
                        <div
                          className="markdown"
                          lang={msg.uiLang}
                          dangerouslySetInnerHTML={renderMarkdown(msgText(msg))}
                        />
                      )}
                      {msg.omitted > 0 && (
                        <p className="omitted-note" role="note">{t('app.omitted', msg.uiLang || lang, { count: msg.omitted })}</p>
                      )}
                      {renderSources(msg)}
                      {(msg.tailText || '').trim() && (
                        <div
                          className="markdown"
                          lang={msg.uiLang}
                          dangerouslySetInnerHTML={renderMarkdown(msg.tailText)}
                        />
                      )}
                    </div>
                  )}
                  {renderNotices(msg.noticesAfter)}
                  {msg.card && renderCard(msg)}
                  {msg.extras?.feedback && renderFeedback(msg)}
                  {msg.hospitalOffers?.length > 0 && (
                    <div className="offer-buttons">
                      {msg.hospitalOffers.map((dept) => (
                        <button
                          key={dept.department}
                          className="offer-btn primary"
                          onClick={() => handleHospitalOffer(msg.id, msg.hospitalOffers, dept, msg.multiDept, msg.uiLang || lang)}
                          disabled={isTyping}
                        >
                          {dept.needs_emergency
                            ? t('offer.emergency', msg.uiLang || lang)
                            : msg.multiDept
                              ? t('offer.dept', msg.uiLang || lang, { dept: deptName(dept.department, msg.uiLang || lang) })
                              : t('offer.yes', msg.uiLang || lang)}
                        </button>
                      ))}
                      <button
                        className="offer-btn"
                        onClick={() => handleHospitalOffer(msg.id, msg.hospitalOffers, null, false, msg.uiLang || lang)}
                        disabled={isTyping}
                      >
                        {t('offer.no', msg.uiLang || lang)}
                      </button>
                    </div>
                  )}
                  {msg.regionPick && !msg.regionPick.done && (
                    <div className="region-picker" role="group" aria-label={t('region.prompt', msg.uiLang || lang)}>
                      <label>
                        <span>{t('region.sido', msg.uiLang || lang)}</span>
                        <select
                          value={msg.regionPick.sido}
                          onChange={(e) => updateRegionPick(msg.id, { sido: e.target.value, sigungu: '' })}
                        >
                          <option value="">{t('region.choose', msg.uiLang || lang)}</option>
                          {REGION_LIST.map((r) => (
                            <option key={r.ko} value={r.ko}>
                              {regionName(r, msg.uiLang || lang)}
                            </option>
                          ))}
                        </select>
                      </label>
                      {sigunguList(msg.regionPick.sido).length > 0 && (
                        <label>
                          <span>{t('region.sigungu', msg.uiLang || lang)}</span>
                          <select
                            value={msg.regionPick.sigungu}
                            onChange={(e) => updateRegionPick(msg.id, { sigungu: e.target.value })}
                          >
                            <option value="">{t('region.choose', msg.uiLang || lang)}</option>
                            {sigunguList(msg.regionPick.sido).map((g) => (
                              <option key={g.ko} value={g.ko}>
                                {regionName(g, msg.uiLang || lang)}
                              </option>
                            ))}
                          </select>
                        </label>
                      )}
                      <button
                        className="offer-btn primary"
                        onClick={() => handleRegionSearch(msg.id)}
                        disabled={isTyping || !regionReady(msg.regionPick.sido, msg.regionPick.sigungu)}
                      >
                        {t('region.search', msg.uiLang || lang)}
                      </button>
                      <p className="region-hint">{t('region.hint', msg.uiLang || lang)}</p>
                    </div>
                  )}
                  {msg.extras && renderNextSteps(msg)}
                </div>
              </>
            )}
          </div>
        ))}

        {isTyping && (
          <div className="message-wrapper bot">
            <img
              src={botProfile}
              alt={t('app.botAlt', lang)}
              className="bot-profile"
            />
            <div className="typing-indicator" style={{ display: 'block' }}>
              {t('app.typing', lang)}
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* 상담 번호 고정 안내 (위기 판정 이후 이 화면 동안) */}
      {mentalPinned && (
        <div className="mental-pinned markdown" role="note" aria-label={t('mental.pinnedLabel', lang)}
          dangerouslySetInnerHTML={renderMarkdown(t('mental.pinned', lang))}
        />
      )}

      {/* 입력창 영역 */}
      <div className="chat-input">
        <input
          type="text"
          id="message-input"
          placeholder={t('app.placeholder', lang)}
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button id="send-button" onClick={handleSendMessage}>
          {t('app.send', lang)}
        </button>
      </div>
      {/* 주의 문구: 의료 자문 없이 만든 응급 판정 기준이므로 항상 표시한다 */}
      <p className="medical-disclaimer">{t('app.disclaimer', lang)}</p>
    </div>
  );
}

export default App;