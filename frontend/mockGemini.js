// 목업 모드(VITE_USE_MOCK=true)용 Vite 개발 서버 미들웨어.
// RAG 백엔드 없이 Gemini만으로 /api/chat, /api/hospitals와 같은 모양의 응답을 만든다.
//
// - Gemini 키는 저장소 루트의 .env(GEMINI_API_KEY, GEMINI_MODEL)에서 "서버 쪽"에서만 읽는다.
//   VITE_ 변수로 두면 브라우저 번들에 키가 그대로 들어가므로 프론트에서 직접 호출하지 않는다.
// - `npm run dev`에서만 동작한다 (빌드 결과물에는 포함되지 않음).

const TYPE_LABEL = {
  T1: '체계적 문헌고찰',
  T2: '학술지 원저',
  T3: '증례 보고',
  T4: '가이드라인',
  T5: '교과서',
  T6: '일반 의료정보',
  T7: '위키',
};

// backend/dept_codes.py 와 동일
const DEPT_CODES = {
  내과: 'D001', 소아청소년과: 'D002', 신경과: 'D003', 정신건강의학과: 'D004',
  피부과: 'D005', 외과: 'D006', 흉부외과: 'D007', 정형외과: 'D008',
  신경외과: 'D009', 성형외과: 'D010', 산부인과: 'D011', 안과: 'D012',
  이비인후과: 'D013', 비뇨기과: 'D014', 재활의학과: 'D016', 마취통증의학과: 'D017',
  영상의학과: 'D018', 치료방사선과: 'D019', 임상병리과: 'D020', 해부병리과: 'D021',
  가정의학과: 'D022', 핵의학과: 'D023', 응급의학과: 'D024', 치과: 'D026',
  구강악안면외과: 'D034',
};
const DEPARTMENTS = [...Object.keys(DEPT_CODES), '판단 보류'];

const CHAT_SCHEMA = {
  type: 'OBJECT',
  properties: {
    answer: { type: 'STRING' },
    insufficient: { type: 'BOOLEAN' },
    sources: {
      type: 'ARRAY',
      items: {
        type: 'OBJECT',
        properties: {
          num: { type: 'INTEGER' },
          src: { type: 'STRING' },
          evidence_type: { type: 'STRING', enum: Object.keys(TYPE_LABEL) },
          text: { type: 'STRING' },
          cited: { type: 'BOOLEAN' },
        },
        required: ['num', 'src', 'evidence_type', 'text', 'cited'],
      },
    },
    department: { type: 'STRING', enum: DEPARTMENTS },
    reason: { type: 'STRING' },
    needs_emergency: { type: 'BOOLEAN' },
  },
  required: ['answer', 'insufficient', 'sources', 'department', 'reason', 'needs_emergency'],
};

const HOSPITAL_SCHEMA = {
  type: 'OBJECT',
  properties: {
    hospitals: {
      type: 'ARRAY',
      items: {
        type: 'OBJECT',
        properties: {
          name: { type: 'STRING' },
          addr: { type: 'STRING' },
          tel: { type: 'STRING' },
          lat: { type: 'NUMBER' },
          lon: { type: 'NUMBER' },
        },
        required: ['name', 'addr', 'tel', 'lat', 'lon'],
      },
    },
  },
  required: ['hospitals'],
};

const chatPrompt = (message) => `당신은 한국어 의료 상담 챗봇의 "목업 데이터 생성기"입니다.
아래 사용자 질문에 대해 실제 RAG 챗봇과 같은 형식의 응답 JSON을 만드세요.

규칙
- answer: 한국어 마크다운 답변 (3~6문장 또는 짧은 목록). 근거를 쓴 문장 끝에 [1], [2] 처럼 sources의 num을 인용합니다.
  진단을 확정하지 말고, 필요하면 진료를 권합니다.
- sources: 3~5개의 "예시" 근거 자료. num은 1부터. evidence_type은 T1~T7 중에서 다양하게 섞습니다
  (T1 체계적 문헌고찰, T2 학술지 원저, T3 증례 보고, T4 가이드라인, T5 교과서, T6 일반 의료정보, T7 위키).
  src는 그럴듯한 출처명(예: 대한응급의학회, Cochrane Library, KJM, 서울아산병원 질환백과, 위키백과).
  text는 근거 본문 1~3문장이며, 그중 최소 1개는 250자 이상으로 길게 씁니다.
  answer에서 실제로 인용한 자료만 cited=true, 인용하지 않은 자료는 cited=false (최소 1개는 false).
- 질문이 의료와 무관하거나 근거로 답하기 어려우면 insufficient=true, answer="제공된 자료에서 확인할 수 없습니다.", sources=[].
- department: 목록 중 가장 알맞은 진료과. 판단이 어려우면 "판단 보류".
- reason: 해당 진료과를 추천하는 이유 1~2문장.
- needs_emergency: 흉통, 호흡곤란, 의식 저하, 심한 출혈 등 응급이 의심되면 true.

사용자 질문: ${message}`;

const hospitalPrompt = ({ department, needs_emergency, lat, lon }) =>
  `UI 테스트용 "예시" 병원 목록 JSON을 만드세요.
- 기준 위치: 위도 ${lat}, 경도 ${lon} (이 근처의 실제 행정구역 이름을 주소에 사용)
- 종류: ${needs_emergency ? '응급의료기관(응급실이 있는 병원)' : `${department} 진료가 가능한 의원/병원`}
- 3~5곳. lat/lon은 기준 위치에서 0.2~3km 이내로 서로 다르게.
- tel은 지역번호 형식(예: 02-123-4567). 이름은 실제 병원처럼 보이되 지어낸 이름이어도 됩니다.`;

const RETRY_STATUS = new Set([429, 500, 503]); // 한도 초과 / 과부하는 잠시 뒤 재시도
const MAX_ATTEMPTS = 3;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function callGemini(env, prompt, schema) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await callGeminiOnce(env, prompt, schema);
    } catch (e) {
      if (attempt >= MAX_ATTEMPTS || !RETRY_STATUS.has(e.status)) throw e;
      const wait = 2000 * attempt;
      console.warn(`[mock-gemini] Gemini ${e.status}, ${wait / 1000}초 후 재시도 (${attempt}/${MAX_ATTEMPTS - 1})`);
      await sleep(wait);
    }
  }
}

async function callGeminiOnce(env, prompt, schema) {
  const key = env.GEMINI_API_KEY;
  if (!key) throw new Error('루트 .env에 GEMINI_API_KEY가 없습니다');
  const model = env.GEMINI_MODEL || 'gemini-3.5-flash-lite';

  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      body: JSON.stringify({
        contents: [{ role: 'user', parts: [{ text: prompt }] }],
        generationConfig: {
          responseMimeType: 'application/json',
          responseSchema: schema,
          temperature: 0.7,
        },
      }),
      signal: AbortSignal.timeout(30_000),
    }
  );
  if (!res.ok) {
    const err = new Error(`Gemini HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
    err.status = res.status;
    throw err;
  }
  const data = await res.json();
  const text = data?.candidates?.[0]?.content?.parts?.map((p) => p.text || '').join('');
  if (!text) throw new Error('Gemini 응답이 비어 있습니다');
  return JSON.parse(text);
}

// 두 좌표 사이 거리(km)
function distanceKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

// Gemini 결과를 백엔드 /api/chat 응답 모양으로 맞춘다
function toChatResponse(g) {
  const insufficient = Boolean(g.insufficient);
  const sources = insufficient
    ? []
    : (g.sources || []).map((s) => ({
        ...s,
        c_id: `mock_${s.num}`,
        ds: 'mock',
        evidence_label: TYPE_LABEL[s.evidence_type] || '',
        score: null,
        lang: 'ko',
      }));
  return {
    answer: g.answer,
    insufficient,
    sources,
    hospital: {
      department: g.department,
      dept_code: DEPT_CODES[g.department] || null,
      reason: g.reason,
      needs_emergency: Boolean(g.needs_emergency),
    },
  };
}

function readJson(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      try {
        resolve(body ? JSON.parse(body) : {});
      } catch (e) {
        reject(e);
      }
    });
    req.on('error', reject);
  });
}

function sendJson(res, status, obj) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(JSON.stringify(obj));
}

export default function mockGemini(env) {
  return {
    name: 'ah-poc-mock-gemini',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/mock-api/chat', async (req, res) => {
        if (req.method !== 'POST') return sendJson(res, 405, { detail: 'POST only' });
        try {
          const { message } = await readJson(req);
          if (!message?.trim()) return sendJson(res, 422, { detail: 'message가 비어 있습니다' });
          const g = await callGemini(env, chatPrompt(message.trim()), CHAT_SCHEMA);
          sendJson(res, 200, toChatResponse(g));
        } catch (e) {
          console.error('[mock-gemini] chat 실패:', e.message);
          sendJson(res, 502, { detail: `Gemini 목업 응답 생성 실패: ${e.message}` });
        }
      });

      server.middlewares.use('/mock-api/hospitals', async (req, res) => {
        if (req.method !== 'POST') return sendJson(res, 405, { detail: 'POST only' });
        try {
          const dept = await readJson(req);
          const g = await callGemini(env, hospitalPrompt(dept), HOSPITAL_SCHEMA);
          const hospitals = (g.hospitals || [])
            .map((h) => ({
              ...h,
              distance_km:
                dept.lat != null && dept.lon != null
                  ? Math.round(distanceKm(dept.lat, dept.lon, h.lat, h.lon) * 10) / 10
                  : null,
            }))
            .sort((a, b) => (a.distance_km ?? 0) - (b.distance_km ?? 0));
          sendJson(res, 200, {
            department: dept.department,
            dept_code: dept.dept_code,
            reason: dept.reason,
            needs_emergency: Boolean(dept.needs_emergency),
            type: dept.needs_emergency ? 'emergency' : 'general',
            hospitals,
          });
        } catch (e) {
          console.error('[mock-gemini] hospitals 실패:', e.message);
          sendJson(res, 502, { detail: `Gemini 목업 병원 생성 실패: ${e.message}` });
        }
      });
    },
  };
}
