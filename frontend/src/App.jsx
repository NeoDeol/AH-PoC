import React, { useState, useRef, useEffect } from 'react';
import { marked } from 'marked';
import ahPocLogo from './Ah_poc_logo.png';
import settingsLogo from './setting_logo.png';
import botProfile from './botprofile.png';
import './App.css';
import './darkmode.css';
import {
  MOCK_SOURCES,
  MOCK_DEPT,
  MOCK_HOSPITALS,
  formatAnswerWithSources,
  hasMoreSourceDetail,
  formatDeptRecommendation,
  formatHospitals,
  canOfferHospitals,
} from './chatHelper';

const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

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
    setIsTyping(true);

    // 2. 백엔드(RAG API) 연동 또는 목업 응답
    try {
      let data;

      if (USE_MOCK) {
        const isInsufficient = trimmed.includes('보류') || trimmed.includes('근거없음');
        data = {
          answer: isInsufficient
            ? '제공된 근거 자료만으로는 질문에 대해 충분히 검증된 답변을 내리기 어렵습니다. 의료진 상담이나 병원 진료를 권장합니다.'
            : `**"${trimmed}"**에 대한 답변입니다 [1][2].\n\n- AH-PoChat 목업 응답입니다.`,
          insufficient: isInsufficient,
          sources: isInsufficient ? [] : MOCK_SOURCES,
          hospital: { ...MOCK_DEPT, needs_emergency: trimmed.includes('응급') },
        };
      } else {
        // 이 단계에서는 위치를 보내지 않는다 (진료과 추천만)
        const response = await fetch(`${API_BASE_URL}/api/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: trimmed }),
        });
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        data = await response.json();
      }

      const insufficient = Boolean(data.insufficient);
      const deptText = formatDeptRecommendation(data.hospital);
      const botText =
        formatAnswerWithSources(data.answer, insufficient, data.sources) + deptText;

      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          sender: 'bot',
          text: botText,
          // "자세한 근거 보기"를 누르면 본문 전체로 다시 그린다
          detail: hasMoreSourceDetail(insufficient, data.sources)
            ? {
                fullText:
                  formatAnswerWithSources(data.answer, insufficient, data.sources, true) +
                  deptText,
              }
            : null,
          showDetail: false,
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

  // "자세한 근거 보기 / 근거 접기" 버튼
  const toggleSourceDetail = (msgId) => {
    setMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, showDetail: !m.showDetail } : m))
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

      let result;

      if (USE_MOCK) {
        result = {
          ...dept,
          type: dept.needs_emergency ? 'emergency' : 'general',
          hospitals: MOCK_HOSPITALS,
        };
      } else {
        const response = await fetch(`${API_BASE_URL}/api/hospitals`, {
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
        result = await response.json();
      }

      let text = formatHospitals(result);

      // 목업 모드: 병원은 고정 데이터이므로, 위치를 제대로 받았는지만 확인할 수 있게 좌표를 표시
      if (USE_MOCK) {
        const { lat, lon } = locationRef.current;
        text +=
          `\n\n_(목업 데이터입니다. 받은 위치: ${lat.toFixed(5)}, ${lon.toFixed(5)} — ` +
          `[지도에서 보기](https://map.kakao.com/link/map/내 위치,${lat},${lon}))_`;
      }

      addBotMessage(text);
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
                  <div
                    className="message bot-message markdown"
                    dangerouslySetInnerHTML={renderMarkdown(
                      msg.detail && msg.showDetail ? msg.detail.fullText : msg.text
                    )}
                  />
                  {msg.detail && (
                    <div className="offer-buttons">
                      <button
                        className="offer-btn"
                        onClick={() => toggleSourceDetail(msg.id)}
                      >
                        {msg.showDetail ? '근거 접기' : '자세한 근거 보기'}
                      </button>
                    </div>
                  )}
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
    </div>
  );
}

export default App;