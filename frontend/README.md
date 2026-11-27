# AH-PoChat Frontend

AH-PoC(AI Healthcare Proof of Concept) 프로젝트의 환자 증상 안내 및 병원 추천 챗봇 웹 프론트엔드입니다.

## 🛠 기술 스택

- **Framework:** React (Vite)
- **Styling:** CSS (`App.css`, `darkmode.css`, `index.css`)
- **Markdown Rendering:** `marked`

## 📋 사전 요구 사항

- **Node.js:** v20 이상 권장 (개발 환경: Node.js `v24.11.1`)
- **npm:** Node.js 설치 시 기본 포함

## ⚙️ 환경 설정 및 실행 방법

1. **프론트엔드 디렉토리로 이동**
   ```bash
   cd frontend
   ```

2. **패키지 설치**
   ```bash
   npm install
   ```
   *(필요 시 마크다운 파싱 라이브러리 개별 설치: `npm install marked`)*

3. **개발 서버 실행**
   ```bash
   npm run dev
   ```
   실행 후 브라우저에서 `http://localhost:5173`으로 접속합니다.

4. **프로덕션 빌드 (배포용 정적 파일 생성)**
   ```bash
   npm run build
   ```

## 📁 폴더 구조

```text
frontend/
├── index.html
├── package.json
├── vite.config.js
└── src/
    ├── main.jsx
    ├── App.jsx             # 메인 채팅 UI, 상태 관리(다크모드, 글자 크기, 메시지 전송)
    ├── App.css             # 기본 레이아웃 및 라이트 모드 스타일
    ├── darkmode.css        # 다크 모드 전용 스타일
    ├── index.css           # 전역 초기화 스타일
    ├── Ah_poc_logo.png     # 헤더 서비스 로고
    └── setting_logo.png    # 헤더 설정 아이콘
```

## 🔗 백엔드 API 연동 안내

현재 `src/App.jsx`의 `handleSendMessage` 함수에는 테스트용 임시 응답(`setTimeout`)이 연결되어 있습니다. RAG 백엔드 API 연동 시 해당 부분을 실제 엔드포인트(`fetch('/api/chat', ...)`) 호출 로직으로 교체해 사용합니다.