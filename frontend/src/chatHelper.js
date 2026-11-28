export const MOCK_SOURCES = [
  {
    num: 1,
    c_id: 'em_001_1',
    ds: 'essential_med',
    src: '대한응급의학회',
    evidence_type: 'T4',
    evidence_label: '가이드라인',
    text: '흉통 또는 호흡곤란 동반 시 응급 질환 가능성을 우선 평가하고 지체 없이 진료받도록 안내한다.',
    cited: true,
    score: 0.92,
    lang: 'ko',
  },
  {
    num: 2,
    c_id: 'kjm_014_1',
    ds: 'journal_kr',
    src: 'KJM',
    evidence_type: 'T2',
    evidence_label: '학술지 원저',
    text: '초기 감별 진단 후 증상이 지속되면 전문의 추적 관찰이 권고된다.',
    cited: true,
    score: 0.85,
    lang: 'ko',
  },
];

export function formatAnswerWithSources(answer, insufficient, sources) {
  const baseText = answer || '';
  if (insufficient || !Array.isArray(sources) || sources.length === 0) {
    return baseText;
  }

  const lines = sources.map((s) => {
    const label = s.evidence_label
      ? `${s.evidence_type ? `${s.evidence_type} · ` : ''}${s.evidence_label}`
      : s.evidence_type || '근거';
    const snippet = s.text ? ` — ${s.text}` : '';
    return `- **[${s.num}] ${label}** (${s.src || '출처 미상'})${snippet}`;
  });

  return `${baseText}\n\n---\n**참고 근거**\n${lines.join('\n')}`;
}