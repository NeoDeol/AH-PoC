// 화면 문구 다국어 (라이브러리 없이 JSON 리소스 + t()).
// 지원 언어 목록은 백엔드와 같은 multilang/languages.json 한 곳에서 읽는다 (언어 추가 시 그 파일 + <code>.json 추가).
// 기본 언어: 저장해 둔 선택 → 브라우저 언어(navigator.languages) → 한국어.
import languageConfig from '../../../multilang/languages.json' with { type: 'json' };
import ko from './ko.json' with { type: 'json' };
import en from './en.json' with { type: 'json' };
import zh from './zh.json' with { type: 'json' };
import ja from './ja.json' with { type: 'json' };

const RESOURCES = { ko, en, zh, ja };

export const DEFAULT_LANG = languageConfig.default;
export const LANGUAGES = languageConfig.languages
  .filter((l) => RESOURCES[l.code]) // 리소스 파일이 있는 언어만 화면에 노출
  .map((l) => ({ code: l.code, native: l.native }));
const SUPPORTED = new Set(LANGUAGES.map((l) => l.code));

const STORAGE_KEY = 'ahpoc_lang';
// 사용자가 첫 화면에서 언어를 직접 골랐는지. STORAGE_KEY에는 자동 감지된 언어도 저장되므로 따로 둔다
const CHOSEN_KEY = 'ahpoc_lang_chosen';

// "zh-TW" → "zh", "en-US" → "en". 지원하지 않으면 null
export function normalizeLang(code) {
  const base = String(code || '').trim().toLowerCase().split(/[-_]/)[0];
  return SUPPORTED.has(base) ? base : null;
}

export function initialLang(nav = typeof navigator !== 'undefined' ? navigator : null, storage = safeStorage()) {
  const saved = normalizeLang(storage?.getItem(STORAGE_KEY));
  if (saved) return saved;
  const prefs = nav ? [...(nav.languages || []), nav.language] : [];
  for (const p of prefs) {
    const lang = normalizeLang(p);
    if (lang) return lang;
  }
  return DEFAULT_LANG;
}

export function saveLang(lang) {
  try {
    safeStorage()?.setItem(STORAGE_KEY, lang);
  } catch {
    // 저장소를 못 쓰면 이번 페이지에서만 유지
  }
}

// 첫 접속 언어 선택 화면을 건너뛸지. 저장소를 못 쓰면 false (열 때마다 고른다)
export function hasChosenLang(storage = safeStorage()) {
  try {
    return storage?.getItem(CHOSEN_KEY) === '1';
  } catch {
    return false;
  }
}

export function markLangChosen(storage = safeStorage()) {
  try {
    storage?.setItem(CHOSEN_KEY, '1');
  } catch {
    // 저장소를 못 쓰면 이번 페이지에서만 유지
  }
}

function safeStorage() {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

// t('dept.ask', 'en', { dept: 'Neurology' }). 키가 없으면 한국어, 그것도 없으면 키 자체
export function t(key, lang, vars) {
  const res = RESOURCES[normalizeLang(lang) || DEFAULT_LANG];
  let s = res[key] ?? RESOURCES[DEFAULT_LANG][key] ?? key;
  if (vars) s = s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
  return s;
}

// 진료과 표시 이름. 서버·병원 API에는 한국어 값(코드값)을 그대로 보내고, 화면에만 번역을 쓴다.
// 한국 병원 간판·접수처와 맞춰 볼 수 있게 한국어 원문을 괄호로 함께 적는다.
export function deptName(department, lang) {
  const l = normalizeLang(lang) || DEFAULT_LANG;
  if (!department || l === DEFAULT_LANG) return department;
  const tr = RESOURCES[l].departments?.[department];
  return tr ? `${tr} (${department})` : department;
}

// 근거 유형 표시 이름 (T1~T7). 한국어는 서버가 준 evidence_label을 그대로 쓴다
export function evidenceLabel(type, serverLabel, lang) {
  const l = normalizeLang(lang) || DEFAULT_LANG;
  if (l === DEFAULT_LANG || !type) return serverLabel;
  const key = `evidence.${type}`;
  return RESOURCES[l][key] ?? serverLabel;
}

export const _resources = RESOURCES; // 테스트용
