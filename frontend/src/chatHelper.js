import { t, deptName, evidenceLabel, normalizeLang, DEFAULT_LANG } from './i18n/index.js';
import REGIONS from './regions.json' with { type: 'json' };

// lang: 화면 언어 (생략하면 한국어 — 다국어 작업 전과 같은 문구)

// 답변에 실제로 인용된 자료([1], [3] 등)만 골라 화면용으로 정리한다.
// 화면에서는 "참고 근거" 아래에 번호 버튼만 보여주고, 누른 번호의 전문을 펼친다.
// → [{ num, label, src, text, group }]
// group: 'case'(개별 증례, T3) | 'confirmed'(확인된 근거, T1·T2·T4~T7). 서버가 evidence_group을 주지 않으면 유형으로 정한다.
// num은 서버 번호 그대로 둔다 (답변 본문의 [n]과 같은 번호).
export function citedSourceList(insufficient, sources, lang) {
  if (insufficient || !Array.isArray(sources)) return [];
  return sources
    .filter((s) => s && s.cited)
    .map((s) => {
      // 근거 유형(T1~T7) 이름은 화면 언어로. 출처(src)·본문은 원문 그대로
      const label = evidenceLabel(s.evidence_type, s.evidence_label, lang);
      return {
        num: s.num,
        label: label
          ? `${s.evidence_type ? `${s.evidence_type} · ` : ''}${label}`
          : s.evidence_type || t('sources.defaultLabel', lang),
        src: s.src || t('sources.unknownSrc', lang),
        text: (s.text || '').trim(),
        group: sourceGroup(s),
      };
    });
}

export function sourceGroup(s) {
  if (s?.evidence_group === 'case' || s?.evidence_group === 'confirmed') return s.evidence_group;
  return s?.evidence_type === 'T3' ? 'case' : 'confirmed';
}

// 화면용 근거 목록을 두 영역으로 나눈다. 각 영역 안에서는 번호 순서를 그대로 둔다.
// 증례가 없으면 cases는 빈 배열 → 증례 영역을 그리지 않는다.
export function splitSourceGroups(list) {
  const items = Array.isArray(list) ? list : [];
  return {
    confirmed: items.filter((s) => s.group !== 'case'),
    cases: items.filter((s) => s.group === 'case'),
  };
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

// 이 응답 이후 세션 동안 상담 번호를 작은 고정 안내로 띄울지.
// E1_MENTAL(위기) 턴, 또는 서버가 "직전에 위기 판정이 있었던 세션"이라고 알려 준 턴(mental_session)부터 켠다.
// 상태는 화면 메모리(React state)에만 둔다 (입력 원문은 저장하지 않는다).
export function startsMentalSupport(emergency) {
  if (!emergency) return false;
  if (emergency.mental_session) return true;
  return Array.isArray(emergency.flags) && emergency.flags.includes('E1_MENTAL');
}

// 고정 안내가 떠 있으면 말풍선의 MENTAL_INFO(상담 번호) 안내는 빼서 같은 안내가 반복되지 않게 한다.
export function withoutPinned(notices, pinned) {
  return pinned ? (notices || []).filter((n) => n.type !== 'MENTAL_INFO') : notices || [];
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

// 병원을 찾을 수 있는 추천 진료과 목록 (관련성 순). 항목은 /api/hospitals에 그대로 보낼 수 있는 모양이다.
// 응급이면 응급의학과 하나. departments가 없는 응답(E1 고정 안내 등)은 대표 진료과 하나로 본다.
export function hospitalOptions(dept) {
  if (!canOfferHospitals(dept)) return [];
  const { departments, ...main } = dept;
  if (dept.needs_emergency || !Array.isArray(departments) || departments.length === 0) return [main];
  return departments.map((d) => ({ ...d, needs_emergency: false })).filter(canOfferHospitals);
}

// 진료과 추천 결과(recommend_dept)를 마크다운으로 변환한다.
// 응답에 hospital 필드가 없으면 빈 문자열을 반환해 기존 화면에 영향이 없다.
export function formatDeptRecommendation(dept, lang) {
  if (!dept) return '';

  const parts = ['\n\n---'];

  if (dept.needs_emergency) {
    parts.push(t('dept.emergencyHeadline', lang));
    parts.push(t('dept.emergencyAsk', lang));
  } else if (hospitalOptions(dept).length > 1) {
    // 복수 진료과: 관련성이 높은 순서로 이유와 함께
    parts.push(t('dept.recommendedMulti', lang));
    parts.push(
      hospitalOptions(dept)
        .map((d, i) => `${i + 1}. **${deptName(d.department, lang)}**${d.reason ? ` — ${d.reason.replace(/\s*\n\s*/g, ' ')}` : ''}`)
        .join('\n')
    );
    parts.push(t('dept.askMulti', lang));
  } else if (canOfferHospitals(dept)) {
    // 진료과 값(dept.department)은 한국어 코드값 그대로 두고 화면 표시만 번역한다
    const name = deptName(dept.department, lang);
    parts.push(t('dept.recommended', lang, { dept: name }));
    if (dept.reason) parts.push(dept.reason);
    parts.push(t('dept.ask', lang, { dept: name }));
  } else if (dept.reason) {
    parts.push(dept.reason);
  }

  // 보여 줄 내용이 없으면(판단 보류인데 이유도 없음) 구분선만 남기지 않는다
  return parts.length > 1 ? parts.join('\n\n') : '';
}

// 지역 직접 선택 (위치를 얻지 못했을 때). 목록: regions.json (병원 API 표기 기준).
// 지역명은 한국어 표기를 유지하고, 한국어가 아닌 화면에서는 영어 표기를 괄호로 함께 적는다.
export const REGION_LIST = REGIONS.regions;

export function regionName(item, lang) {
  if (!item) return '';
  const l = normalizeLang(lang) || DEFAULT_LANG;
  return l === DEFAULT_LANG || !item.en ? item.ko : `${item.ko} (${item.en})`;
}

export function sigunguList(sido) {
  return REGION_LIST.find((r) => r.ko === sido)?.sigungu || [];
}

// 선택이 끝났는지: 시·도를 골랐고, 시·군·구가 있는 시·도면 시·군·구도 골랐을 때
export function regionReady(sido, sigungu) {
  if (!sido || !REGION_LIST.some((r) => r.ko === sido)) return false;
  const list = sigunguList(sido);
  return list.length === 0 || list.some((g) => g.ko === sigungu);
}

// 화면 표시용 지역 이름 ("서울특별시 강남구" / "Seoul 서울특별시 …"가 아니라 한국어 표기 + 영어 괄호)
export function regionDisplay(region, lang) {
  if (!region?.sido) return '';
  const sido = REGION_LIST.find((r) => r.ko === region.sido) || { ko: region.sido };
  const gu = region.sigungu ? sido.sigungu?.find((g) => g.ko === region.sigungu) || { ko: region.sigungu } : null;
  const l = normalizeLang(lang) || DEFAULT_LANG;
  if (l === DEFAULT_LANG) return gu ? `${sido.ko} ${gu.ko}` : sido.ko;
  const ko = gu ? `${sido.ko} ${gu.ko}` : sido.ko;
  const en = gu ? (gu.en && sido.en ? `${gu.en}, ${sido.en}` : '') : sido.en || '';
  return en ? `${ko} (${en})` : ko;
}

// 병원 좌표로 카카오맵 지도·길찾기 링크를 만든다. 좌표가 없으면 빈 문자열.
// 카카오맵 링크 형식은 "이름,위도,경도"라서 이름의 쉼표를 공백으로 바꾼다.
function kakaoMapLinks(h, lang) {
  if (h.lat == null || h.lon == null) return '';
  // 괄호는 마크다운 링크 문법을 깨뜨릴 수 있어 함께 인코딩한다
  const name = encodeURIComponent(String(h.name).replace(/,/g, ' '))
    .replace(/\(/g, '%28')
    .replace(/\)/g, '%29');
  const place = `${name},${h.lat},${h.lon}`;
  return (
    ` · [${t('hospitals.map', lang)}](https://map.kakao.com/link/map/${place})` +
    ` · [${t('hospitals.route', lang)}](https://map.kakao.com/link/to/${place})`
  );
}

// 근처 병원 검색 결과(find_nearby)를 마크다운으로 변환한다.
// 병원 이름·주소·전화는 번역하지 않는다 (한국어 원문 그대로).
export function formatHospitals(result, lang) {
  const isEmergency = result?.type === 'emergency';
  const list = Array.isArray(result?.hospitals) ? result.hospitals : [];

  // 지역 직접 선택 결과 (sort === 'name'): 제목에 고른 지역을, 정렬 기준을 함께 적는다
  const byRegion = result?.sort === 'name' && result?.region?.sido;
  const region = byRegion ? regionDisplay(result.region, lang) : '';

  if (list.length === 0) {
    if (byRegion && isEmergency) {
      return `${t('hospitals.noneRegionEmergency', lang, { region })}${result?.message ? `\n\n${result.message}` : ''}`;
    }
    return result?.message || t('hospitals.none', lang);
  }

  const dept = deptName(result.department, lang);
  let title;
  if (byRegion) {
    title = isEmergency
      ? t('hospitals.titleRegionEmergency', lang, { region })
      : t('hospitals.titleRegion', lang, { region, dept });
  } else {
    title = isEmergency ? t('hospitals.titleEmergency', lang) : t('hospitals.title', lang, { dept });
  }
  // 정렬 기준 표시 (서버가 sort를 줄 때만. 예전 응답 모양이면 표시하지 않는다)
  let sortLine = '';
  if (result?.sort === 'distance') sortLine = t('hospitals.sortDistance', lang);
  else if (result?.sort === 'name') sortLine = t(isEmergency ? 'hospitals.sortNameEmergency' : 'hospitals.sortName', lang);
  if (sortLine) title = `${title}\n\n_${sortLine}_`;

  const items = list
    .map((h, i) => {
      const dist = h.distance_km != null ? ` · ${h.distance_km}km` : '';
      return `${i + 1}. **${h.name}**${dist}\n   ${h.addr} · ☎ ${h.tel}${kakaoMapLinks(h, lang)}`;
    })
    .join('\n');

  const notice = isEmergency ? t('hospitals.noticeEmergency', lang) : t('hospitals.notice', lang);

  return `${title}\n\n${items}${notice}`;
}

// ── 답변 뒤 기능: 이어서 물어볼 질문 · 도움됨/아쉬움 · 진료 준비 카드 ──
// 말풍선에 무엇을 붙일지 정한다. 의도(intent)가 없는 응답(목업)은 의학 답변으로 본다.
// - 응급(E1)이면 바로 119·응급실로 가야 하므로 질문 제안과 카드를 붙이지 않는다. 위기(E1_MENTAL) 턴에는 아무것도 붙이지 않는다.
// - 질문 제안은 응급·상담 안내가 하나도 없고 보류가 아닌 답변에만 붙인다.
export function afterAnswer(data, showAnswer) {
  const medical = !data?.intent || data.intent === 'medical' || data.intent === 'followup';
  const flags = data?.emergency?.flags || [];
  const crisis = flags.includes('E1_MENTAL');
  const hasText = Boolean(showAnswer && (data?.answer || '').trim());
  return {
    followups: medical && hasText && !data.insufficient && !data.emergency,
    feedback: medical && hasText && !crisis,
    card: medical && !crisis && !flags.includes('E1'),
    // 카드 재료로 쓸 말인지 (응급 턴의 증상은 다음 카드에 필요할 수 있어 남긴다. 위기 표현은 쓰지 않는다)
    cardSource: medical && !crisis,
  };
}

const CARD_MAX_MESSAGES = 10; // 서버 제한과 같다

// 카드 재료: 사용자가 직접 쓴 증상·질문만. 제안 버튼으로 보낸 질문은 환자가 한 말이 아니므로 뺀다.
export function cardMessages(messages) {
  return messages
    .filter((m) => m.sender === 'user' && m.cardSource)
    .slice(-CARD_MAX_MESSAGES)
    .map((m) => m.text);
}

export function cardIsEmpty(card) {
  return !card?.items?.length && !card?.questions?.length;
}

// 카드 문구: 한국어가 아니면 "사용자 언어 / 한국어"
export function cardLabel(key, lang) {
  const l = normalizeLang(lang) || DEFAULT_LANG;
  return l === DEFAULT_LANG ? t(key, l) : `${t(key, l)} / ${t(key, DEFAULT_LANG)}`;
}

// 복사용 일반 텍스트
export function cardToText(card) {
  const lang = normalizeLang(card.lang) || DEFAULT_LANG;
  const both = (r) => (lang === DEFAULT_LANG ? r.ko : `${r.text}\n  ${r.ko}`);
  const out = [`[${cardLabel('card.title', lang)}]`];
  if (card.items.length) {
    out.push('', cardLabel('card.symptoms', lang));
    card.items.forEach((i) => out.push(`- ${cardLabel(`card.${i.key}`, lang)}: ${both(i)}`));
  }
  if (card.questions.length) {
    out.push('', cardLabel('card.questions', lang));
    card.questions.forEach((q, n) => out.push(`${n + 1}. ${both(q)}`));
  }
  out.push('', t('card.note', lang));
  if (lang !== DEFAULT_LANG) out.push(t('card.note', DEFAULT_LANG));
  return out.join('\n');
}
