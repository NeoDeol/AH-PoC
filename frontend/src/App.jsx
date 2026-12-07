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
  canOfferHospitals,
  splitNotices,
  shouldShowAnswer,
} from './chatHelper';
import { smallTalkReply } from './smallTalk';

const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

// 목업 모드: 답변·근거·진료과만 Vite 개발 서버의 Gemini 목업 엔드포인트(mockGemini.js)로 만든다.
// 병원 검색은 목업 모드에서도 실제 백엔드(/api/hospitals)를 쓴다.
const CHAT_URL = USE_MOCK ? '/mock-api/chat' : `${API_BASE_URL}/api/chat`;
const HOSPITALS_URL = `${API_BASE_URL}/api/hospitals`;
const MOCK_NOTICE =
  '\n\n_(답변·참고 근거·추천 진료과는 Gemini가 생성한 예시 데이터이며 실제 검색 결과가 아닙니다.)_';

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

// 위치를 못 받은 이유별 안내 문구
const LOCATION_ERRORS = {
  insecure: '위치 정보는 localhost 또는 HTTPS 주소에서만 사용할 수 있습니다.',
  unsupported: '이 브라우저는 위치 정보를 지원하지 않습니다.',
  1: '위치 권한이 차단되어 있습니다. 주소창 왼쪽 아이콘(사이트 설정)에서 위치 권한을 "허용"으로 바꾼 뒤 다시 시도해 주세요.',
  2: '현재 위치를 확인할 수 없습니다. 컴퓨터의 위치 서비스가 꺼져 있다면 켜 주세요. (macOS: 시스템 설정 → 개인정보 보호 및 보안 → 위치 서비스 → 브라우저 허용)',
  3: '위치 확인 시간이 초과되었습니다. 다시 시도해 주세요.',
};

// 브라우저에서 현재 위치를 받아온다.
// 성공: { lat, lon } / 실패: { error: 안내 문구 }
// (localhost 또는 HTTPS 환경에서만 동작)
const getUserLocation = () =>
  new Promise((resolve) => {
    if (!window.isSecureContext) return resolve({ error: LOCATION_ERRORS.insecure });
    if (!navigator.geolocation) return resolve({ error: LOCATION_ERRORS.unsupported });

    navigator.geolocation.getCurrentPosition(
      (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude }),
      (err) => {
        console.warn('위치 정보 오류:', err.code, err.message);
        resolve({ error: LOCATION_ERRORS[err.code] || err.message });
      },
      { timeout: 10000, maximumAge: 5 * 60 * 1000 } // 5분 이내 위치는 재사용
    );
  });

function App() {
  // 상태 관리
  const [messages, setMessages] = useState([
    {
      id: 1,
      sender: 'bot',
      text: '안녕하세요! AH-PoC입니다. 아프신 곳에 대해 물어봐 주세요 .',
    },
  ]);
  const [inputText, setInputText] = useState('');
  const [isTyping, setIsTyping] = useState(false);

  // 설정 패널 상태
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [isDarkMode, setIsDarkMode] = useState(false);
  const [fontSize, setFontSize] = useState(16);

  // 스크롤 자동 이동을 위한 Ref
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

  // 다크모드 적용 (body 클래스 제어)
  useEffect(() => {
    if (isDarkMode) {
      document.body.classList.add('dark-mode');
    } else {
      document.body.classList.remove('dark-mode');
    }
  }, [isDarkMode]);

  // 메시지 전송 핸들러
  const handleSendMessage = async (e) => {
    e?.preventDefault();
    const trimmed = inputText.trim();
    if (!trimmed || isTyping) return;

    // 1. 사용자 메시지 추가
    const userMsg = {
      id: Date.now(),
      sender: 'user',
      text: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInputText('');

    // 인사·잡담이면 백엔드(검색·진료과 추천)를 거치지 않고 바로 답한다
    const smallTalk = smallTalkReply(trimmed);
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
        body: JSON.stringify({ message: trimmed, session_id: getSessionId() }),
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();

      const insufficient = Boolean(data.insufficient);
      // 목업 모드: 답변·근거·진료과 모두 Gemini가 만든 예시라는 안내를 붙인다
      const deptText =
        formatDeptRecommendation(data.hospital) + (USE_MOCK ? MOCK_NOTICE : '');
      // 응급 안내는 본문과 따로 그린다 (E1·E1_MENTAL·E2는 앞, MENTAL_INFO는 뒤)
      const { before: noticesBefore, after: noticesAfter } = splitNotices(data.emergency);
      // 응급 턴에서 answer가 비었거나 insufficient이면 본문을 숨긴다
      const showAnswer = shouldShowAnswer(data.answer, insufficient, data.emergency);
      // 말풍선 순서: 답변 → 참고 근거(번호 버튼) → 진료과 안내
      // 본문이 없으면 진료과 안내 앞의 구분선은 떼어낸다
      const botText = showAnswer ? data.answer || '' : '';
      const tailText = showAnswer ? deptText : deptText.replace(/^\s*---\s*/, '');

      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          sender: 'bot',
          text: botText,
          tailText,
          noticesBefore,
          noticesAfter,
          sources: showAnswer ? citedSourceList(insufficient, data.sources) : [],
          openSource: null, // 펼친 근거 번호 (없으면 null)
          // 진료과가 정해졌거나 응급이면 병원 검색 버튼을 붙인다
          hospitalOffer: canOfferHospitals(data.hospital) ? data.hospital : null,
          offerAnswered: false,
        },
      ]);
    } catch (error) {
      console.error('Error:', error);
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          sender: 'bot',
          text: `응답을 불러오는 중 오류가 발생했습니다 (${error.message}).`,
        },
      ]);
    } finally {
      setIsTyping(false);
    }
  };

  const addBotMessage = (text) => {
    setMessages((prev) => [
      ...prev,
      { id: Date.now() + Math.random(), sender: 'bot', text },
    ]);
  };

  // 참고 근거 번호 버튼: 누르면 그 근거 전문을 펼치고, 같은 번호를 다시 누르면 접는다
  const toggleSource = (msgId, num) => {
    setMessages((prev) =>
      prev.map((m) =>
        m.id === msgId ? { ...m, openSource: m.openSource === num ? null : num } : m
      )
    );
  };

  // "근처 병원 추천받기" 버튼 응답 처리
  const handleHospitalOffer = async (msgId, dept, accepted) => {
    if (isTyping) return;

    // 버튼은 한 번만 누를 수 있게 숨긴다
    setMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, offerAnswered: true } : m))
    );

    const answerText = accepted
      ? dept.needs_emergency
        ? '가까운 응급실 찾아줘'
        : '근처 병원 찾아줘'
      : '괜찮아요';

    setMessages((prev) => [
      ...prev,
      { id: Date.now(), sender: 'user', text: answerText },
    ]);

    if (!accepted) {
      addBotMessage('알겠습니다. 증상이 심해지면 언제든 다시 물어봐 주세요.');
      return;
    }

    setIsTyping(true);

    try {
      // 이 시점에 처음으로 위치 허용 팝업이 뜬다
      if (!locationRef.current) {
        const location = await getUserLocation();

        if (location.error) {
          addBotMessage(
            `근처 병원을 찾지 못했습니다. ${location.error}` +
              (dept.needs_emergency ? '\n\n위급하면 **119**에 연락하세요.' : '')
          );
          // 실패한 경우 버튼을 다시 보여줘서 설정 변경 후 재시도할 수 있게 한다
          setMessages((prev) =>
            prev.map((m) => (m.id === msgId ? { ...m, offerAnswered: false } : m))
          );
          return;
        }

        // 성공한 위치만 저장해서 다음 검색에 재사용
        locationRef.current = location;
      }

      const response = await fetch(HOSPITALS_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...dept,
          lat: locationRef.current.lat,
          lon: locationRef.current.lon,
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

      addBotMessage(formatHospitals(result));
    } catch (error) {
      console.error('Error:', error);
      addBotMessage(
        (error.userMessage ||
          `병원 정보를 불러오는 중 오류가 발생했습니다 (${error.message}).`) +
          (dept.needs_emergency ? '\n\n위급하면 **119**에 연락하세요.' : '')
      );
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
  const renderSources = (msg) => {
    const list = msg.sources || [];
    if (list.length === 0) return null;
    const open = list.find((s) => s.num === msg.openSource);
    return (
      <div className="sources">
        <div className="sources-title">참고 근거</div>
        <div className="source-buttons">
          {list.map((s) => (
            <button
              key={s.num}
              type="button"
              className={`source-btn ${msg.openSource === s.num ? 'active' : ''}`}
              onClick={() => toggleSource(msg.id, s.num)}
              aria-expanded={msg.openSource === s.num}
              title={`${s.label} (${s.src})`}
            >
              [{s.num}]
            </button>
          ))}
        </div>
        {open && (
          <div className="source-detail">
            <div className="source-head">
              <strong>
                [{open.num}] {open.label}
              </strong>{' '}
              <span className="source-src">({open.src})</span>
            </div>
            <div className="source-text">{open.text || '본문이 없습니다.'}</div>
          </div>
        )}
      </div>
    );
  };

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

  return (
    <div className={`chat-container ${isDarkMode ? 'dark' : ''}`}>
      {/* 헤더 영역 */}
      <div className="chat-header">
        <img
          src={ahPocLogo}
          alt="Ahpoc_logo"
          className="ahpoc_logo"
        />

        <h1>AH-PoChat</h1>

        {/* 설정 버튼 및 패널 */}
        <div className="settings-wrapper">
          <button
            className="settings-btn"
            onClick={() => setIsSettingsOpen((prev) => !prev)}
            aria-label="설정 열기"
          >
            <img
              src={settingsLogo}
              alt="설정"
              className="settings-logo"
            />
          </button>

          {isSettingsOpen && (
            <div className="settings-panel">
              <button
                className="close-btn"
                onClick={() => setIsSettingsOpen(false)}
                aria-label="설정 닫기"
              >
                ✖
              </button>

              <div className="darkmode-setting">
                <span>다크모드</span>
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
                  글자 크기 ({fontSize}px)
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
            </div>
          )}
        </div>
      </div>

      {/* 메시지 출력 영역 */}
      <div
        className="chat-messages"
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
                  alt="챗봇 프로필"
                  className="bot-profile"
                />
                <div className="bot-content">
                  {renderNotices(msg.noticesBefore)}
                  {((msg.text || '').trim() || (msg.tailText || '').trim()) && (
                    <div className="message bot-message">
                      {(msg.text || '').trim() && (
                        <div
                          className="markdown"
                          dangerouslySetInnerHTML={renderMarkdown(msg.text)}
                        />
                      )}
                      {renderSources(msg)}
                      {(msg.tailText || '').trim() && (
                        <div
                          className="markdown"
                          dangerouslySetInnerHTML={renderMarkdown(msg.tailText)}
                        />
                      )}
                    </div>
                  )}
                  {renderNotices(msg.noticesAfter)}
                  {msg.hospitalOffer && !msg.offerAnswered && (
                    <div className="offer-buttons">
                      <button
                        className="offer-btn primary"
                        onClick={() => handleHospitalOffer(msg.id, msg.hospitalOffer, true)}
                        disabled={isTyping}
                      >
                        {msg.hospitalOffer.needs_emergency
                          ? '가까운 응급실 찾기'
                          : '네, 근처 병원 찾기'}
                      </button>
                      <button
                        className="offer-btn"
                        onClick={() => handleHospitalOffer(msg.id, msg.hospitalOffer, false)}
                        disabled={isTyping}
                      >
                        괜찮아요
                      </button>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        ))}

        {isTyping && (
          <div className="message-wrapper bot">
            <img
              src={botProfile}
              alt="챗봇 프로필"
              className="bot-profile"
            />
            <div className="typing-indicator" style={{ display: 'block' }}>
              입력 중
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* 입력창 영역 */}
      <div className="chat-input">
        <input
          type="text"
          id="message-input"
          placeholder="질문을 입력하세요..."
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button id="send-button" onClick={handleSendMessage}>
          전송
        </button>
      </div>
      {/* 주의 문구: 의료 자문 없이 만든 응급 판정 기준이므로 항상 표시한다 */}
      <p className="medical-disclaimer">
        이 서비스는 의료 진단을 대신하지 않으며, 응급 여부 안내는 참고용입니다. 증상이 걱정되면 의료진과
        상담하고, 위급하면 119에 연락하세요.
      </p>
    </div>
  );
}

export default App;