const SNIPPET_CHARS = 200; // 참고 근거 본문 미리보기 글자 수

// 답변에 실제로 인용된 자료([1], [3] 등)만 고른다
function citedSources(insufficient, sources) {
  if (insufficient || !Array.isArray(sources)) return [];
  return sources.filter((s) => s.cited);
}

// 인용된 근거 중 본문이 잘린 것이 있으면 "자세히 보기" 버튼을 보여준다
export function hasMoreSourceDetail(insufficient, sources) {
  return citedSources(insufficient, sources).some(
    (s) => (s.text || '').replace(/\s+/g, ' ').trim().length > SNIPPET_CHARS
  );
}

// full=false: 본문 앞부분만 / full=true: 본문 전체
export function formatAnswerWithSources(answer, insufficient, sources, full = false) {
  const baseText = answer || '';
  const cited = citedSources(insufficient, sources);
  if (cited.length === 0) {
    return baseText;
  }

  const lines = cited.map((s) => {
    const label = s.evidence_label
      ? `${s.evidence_type ? `${s.evidence_type} · ` : ''}${s.evidence_label}`
      : s.evidence_type || '근거';
    const text = (s.text || '').replace(/\s+/g, ' ').trim();
    const shown =
      full || text.length <= SNIPPET_CHARS ? text : `${text.slice(0, SNIPPET_CHARS)}…`;
    const snippet = shown ? ` — ${shown}` : '';
    return `- **[${s.num}] ${label}** (${s.src || '출처 미상'})${snippet}`;
  });

  return `${baseText}\n\n---\n**참고 근거**\n${lines.join('\n')}`;
}
// 응급 안내(emergency.notices)를 본문 앞/뒤로 나눈다.
// - E1, E1_MENTAL, E2 → 본문 앞 (서버가 준 순서 그대로, E1이 먼저 온다)
// - MENTAL_INFO(상담 전화 안내) → 본문 뒤
// 문구는 서버의 text를 그대로 쓰고, 화면에서는 answer처럼 marked로 그린다.
// 모르는 type이 오더라도 안내를 놓치지 않도록 본문 앞에 둔다.
export function splitNotices(emergency) {
  const notices = Array.isArray(emergency?.notices) ? emergency.notices : [];
  const valid = notices.filter((n) => n && typeof n.text === 'string' && n.text.trim());
  return {
    before: valid.filter((n) => n.type !== 'MENTAL_INFO'),
    after: valid.filter((n) => n.type === 'MENTAL_INFO'),
  };
}

// 본문(answer)을 말풍선으로 그릴지 판단한다.
// 응급 안내가 있는 턴에서는 answer가 비었거나 insufficient이면 본문을 숨겨
// 빈 말풍선이나 "답변을 생성하지 못했습니다" 문구가 안내와 같이 나오지 않게 한다.
export function shouldShowAnswer(answer, insufficient, emergency) {
  if (!emergency) return true;
  if (insufficient) return false;
  return Boolean((answer || '').trim());
}

// 진료과 추천 결과를 병원 검색 제안이 가능한지 판단한다.
// 응급이거나 진료과가 정해졌을 때만 병원 검색 버튼을 보여준다.
export function canOfferHospitals(dept) {
  if (!dept) return false;
  if (dept.needs_emergency) return true;
  return Boolean(dept.dept_code) && dept.department !== '판단 보류';
}

// 진료과 추천 결과(recommend_dept)를 마크다운으로 변환한다.
// 응답에 hospital 필드가 없으면 빈 문자열을 반환해 기존 화면에 영향이 없다.
export function formatDeptRecommendation(dept) {
  if (!dept) return '';

  const parts = ['\n\n---'];

  if (dept.needs_emergency) {
    parts.push('🚨 **응급 상황이 의심됩니다. 즉시 119에 연락하세요.**');
    parts.push('가까운 응급실을 찾아드릴까요?');
  } else if (canOfferHospitals(dept)) {
    parts.push(`**추천 진료과: ${dept.department}**`);
    if (dept.reason) parts.push(dept.reason);
    parts.push(`근처 ${dept.department} 병원을 추천받으시겠어요?`);
  } else if (dept.reason) {
    parts.push(dept.reason);
  }

  return parts.join('\n\n');
}

// 병원 좌표로 카카오맵 지도·길찾기 링크를 만든다. 좌표가 없으면 빈 문자열.
// 카카오맵 링크 형식은 "이름,위도,경도"라서 이름의 쉼표를 공백으로 바꾼다.
function kakaoMapLinks(h) {
  if (h.lat == null || h.lon == null) return '';
  // 괄호는 마크다운 링크 문법을 깨뜨릴 수 있어 함께 인코딩한다
  const name = encodeURIComponent(String(h.name).replace(/,/g, ' '))
    .replace(/\(/g, '%28')
    .replace(/\)/g, '%29');
  const place = `${name},${h.lat},${h.lon}`;
  return (
    ` · [지도](https://map.kakao.com/link/map/${place})` +
    ` · [길찾기](https://map.kakao.com/link/to/${place})`
  );
}

// 근처 병원 검색 결과(find_nearby)를 마크다운으로 변환한다.
export function formatHospitals(result) {
  const isEmergency = result?.type === 'emergency';
  const list = Array.isArray(result?.hospitals) ? result.hospitals : [];

  if (list.length === 0) {
    return result?.message || '근처에서 병원을 찾지 못했습니다.';
  }

  const title = isEmergency
    ? '**가까운 응급의료기관**'
    : `**근처 ${result.department} 병원**`;

  const items = list
    .map((h, i) => {
      const dist = h.distance_km != null ? ` · ${h.distance_km}km` : '';
      return `${i + 1}. **${h.name}**${dist}\n   ${h.addr} · ☎ ${h.tel}${kakaoMapLinks(h)}`;
    })
    .join('\n');

  const notice = isEmergency
    ? '\n\n위급하면 병원을 찾기 전에 먼저 **119**에 연락하세요.'
    : '\n\n진료 시간과 진료 가능 여부는 방문 전 전화로 확인하세요.';

  return `${title}\n\n${items}${notice}`;
}
