import React, { useState, useRef, useEffect } from 'react';
import { marked } from 'marked';
import ahPocLogo from './Ah_poc_logo.png';
import settingsLogo from './setting_logo.png';
import botProfile from './botprofile.png';
import './App.css';
import './darkmode.css';
import { MOCK_SOURCES, formatAnswerWithSources } from './chatHelper';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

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

      if (import.meta.env.VITE_USE_MOCK === 'true') {
        const isInsufficient = trimmed.includes('보류') || trimmed.includes('근거없음');
        data = {
          answer: isInsufficient
            ? '제공된 근거 자료만으로는 질문에 대해 충분히 검증된 답변을 내리기 어렵습니다. 의료진 상담이나 병원 진료를 권장합니다.'
            : `**"${trimmed}"**에 대한 답변입니다 [1][2].\n\n- AH-PoChat 목업 응답입니다.`,
          insufficient: isInsufficient,
          sources: isInsufficient ? [] : MOCK_SOURCES,
        };
      } else {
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

      const botText = formatAnswerWithSources(
        data.answer,
        Boolean(data.insufficient),
        data.sources
      );

      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          sender: 'bot',
          text: botText,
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

  // Enter 키 입력 처리
  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
      handleSendMessage(e);
    }
  };

  // 마크다운 HTML 변환
  const renderMarkdown = (text) => {
    return { __html: marked.parse(text || '') };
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
                <div
                  className="message bot-message markdown"
                  dangerouslySetInnerHTML={renderMarkdown(msg.text)}
                />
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