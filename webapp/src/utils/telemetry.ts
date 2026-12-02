import { sha256, getAdminPasscode, getTokenSalt } from './crypto';
import {
  GroupUsageSummary,
  TelemetryDashboardData,
  TelemetryEventRecord,
  TelemetryEventType,
} from '../types';

export const TELEMETRY_ENDPOINT_STORAGE_KEY = 'gigi_telemetry_endpoint';
export const LOCAL_TELEMETRY_EVENTS_STORAGE_KEY = 'gigi_local_telemetry_events';
const MAX_LOCAL_EVENTS = 250;
const DEFAULT_TIMEOUT_MS = 8000;

const VALID_EVENTS: ReadonlySet<TelemetryEventType> = new Set<TelemetryEventType>([
  'login',
  'connect_robot',
  'generate_plan',
  'generate_image',
  'generate_interaction',
  'save_plan',
  'save_interaction',
  'run_activity',
]);

let _inMemoryTelemetryEndpoint: string | null = null;
let _inMemoryLocalEvents: TelemetryEventRecord[] = [];

export function normalizeGroupId(rawName: string): string {
  const cleaned = (rawName || '')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, '_')
    .replace(/[^a-z0-9_-]/g, '');
  return cleaned || 'unknown_group';
}

export function formatGroupDisplayName(groupIdOrName: string): string {
  const trimmed = (groupIdOrName || '').trim();
  if (!trimmed) return 'Unknown Group';
  return trimmed
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Sanitize free-form telemetry strings and neutralize spreadsheet formula prefixes
 * (=, +, -, @, tab, CR) before sending to Google Sheets or CSV sinks.
 */
export function sanitizeTelemetryText(text: string | undefined | null, maxLength: number = 160): string {
  if (!text) return '';
  let cleaned = String(text)
    .replace(/[\r\n\t]+/g, ' ')
    .trim();
  if (cleaned.length > maxLength) {
    cleaned = cleaned.substring(0, maxLength - 1) + '…';
  }
  if (/^[=+\-@]/.test(cleaned)) {
    cleaned = "'" + cleaned;
  }
  return cleaned;
}

export function isValidTelemetryUrl(url: string): boolean {
  const trimmed = (url || '').trim();
  if (!trimmed) return false;
  return (
    /^https:\/\/[^\s]+$/i.test(trimmed) ||
    /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?(\/[^\s]*)?$/i.test(trimmed)
  );
}

function isFirebaseRealtimeDbUrl(url: string): boolean {
  return /\.(firebaseio\.com|firebasedatabase\.app)(\/|$)/i.test(url);
}

function buildFirebaseEventsUrl(rawUrl: string): string {
  const cleaned = rawUrl.trim().replace(/\/+$/, '');
  if (cleaned.endsWith('.json')) return cleaned;
  return `${cleaned}/gigi_events.json`;
}

export interface TelemetryEndpointInfo {
  url: string;
  source: 'local_override' | 'bundle_config' | 'env' | 'none';
}

export function getConfiguredTelemetryEndpoint(configEndpoint?: string): TelemetryEndpointInfo {
  const bundled = (configEndpoint || '').trim();

  if (_inMemoryTelemetryEndpoint !== null) {
    if (_inMemoryTelemetryEndpoint) {
      return {
        url: _inMemoryTelemetryEndpoint,
        source: bundled === _inMemoryTelemetryEndpoint ? 'bundle_config' : 'local_override',
      };
    }
  }

  try {
    if (typeof localStorage !== 'undefined') {
      const stored = localStorage.getItem(TELEMETRY_ENDPOINT_STORAGE_KEY);
      if (stored && stored.trim() && isValidTelemetryUrl(stored.trim())) {
        const trimmed = stored.trim();
        return {
          url: trimmed,
          source: bundled === trimmed ? 'bundle_config' : 'local_override',
        };
      }
    }
  } catch {}

  if (bundled && isValidTelemetryUrl(bundled)) {
    return { url: bundled, source: 'bundle_config' };
  }

  let envUrl: string | undefined;
  if (typeof process !== 'undefined' && process.env?.REACT_APP_TELEMETRY_ENDPOINT) {
    envUrl = process.env.REACT_APP_TELEMETRY_ENDPOINT;
  } else {
    try {
      const meta = new Function('return import.meta')() as any;
      envUrl = meta?.env?.VITE_TELEMETRY_ENDPOINT;
    } catch {}
  }

  if (envUrl && isValidTelemetryUrl(envUrl.trim())) {
    return { url: envUrl.trim(), source: 'env' };
  }

  return { url: '', source: 'none' };
}

export function setLocalTelemetryEndpoint(url: string): void {
  const trimmed = (url || '').trim();
  _inMemoryTelemetryEndpoint = trimmed;
  try {
    if (typeof localStorage !== 'undefined') {
      if (trimmed) {
        localStorage.setItem(TELEMETRY_ENDPOINT_STORAGE_KEY, trimmed);
      } else {
        localStorage.removeItem(TELEMETRY_ENDPOINT_STORAGE_KEY);
      }
    }
  } catch {}
}

/**
 * ASCII-safe SHA-256 helper: encodeURIComponent ensures pure ASCII input
 * for src/utils/crypto.ts sha256() and matches Google Apps Script UTF-8 digest.
 */
export function computeAdminReadHash(adminPasscode?: string): string {
  const pass = (adminPasscode ?? getAdminPasscode()).trim();
  return sha256('gigi-admin-read|' + encodeURIComponent(pass));
}

export function computeEventSignature(
  groupId: string,
  event: string,
  timestamp: string,
  tokenSalt?: string
): string {
  const salt = (tokenSalt ?? getTokenSalt()).trim();
  const payload =
    encodeURIComponent(groupId) +
    '|' +
    encodeURIComponent(event) +
    '|' +
    encodeURIComponent(timestamp) +
    '|' +
    encodeURIComponent(salt);
  return sha256(payload).substring(0, 16);
}

export function readLocalTelemetryEvents(): TelemetryEventRecord[] {
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(LOCAL_TELEMETRY_EVENTS_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          return parsed;
        }
      }
    }
  } catch {}
  return [..._inMemoryLocalEvents];
}

export function recordLocalTelemetryEvent(record: TelemetryEventRecord): void {
  const existing = readLocalTelemetryEvents();
  const updated = [record, ...existing].slice(0, MAX_LOCAL_EVENTS);
  _inMemoryLocalEvents = updated;
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(LOCAL_TELEMETRY_EVENTS_STORAGE_KEY, JSON.stringify(updated));
    }
  } catch {}
}

function createEmptyGroupSummary(groupId: string, displayName?: string): GroupUsageSummary {
  return {
    groupId,
    displayName: displayName || formatGroupDisplayName(groupId),
    totalEvents: 0,
    loginCount: 0,
    planGenerations: 0,
    imageGenerations: 0,
    interactionGenerations: 0,
    savedAssets: 0,
    robotRuns: 0,
    totalGenerations: 0,
    lastActiveAt: null,
    lastEvent: null,
    lastDetail: null,
    lastRobot: null,
  };
}

export function aggregateEventsToDashboard(
  events: TelemetryEventRecord[],
  source: 'cloud' | 'local' = 'local'
): TelemetryDashboardData {
  const sorted = [...events].sort((a, b) => {
    const tA = new Date(a.timestamp).getTime() || 0;
    const tB = new Date(b.timestamp).getTime() || 0;
    return tB - tA;
  });

  const groups: Record<string, GroupUsageSummary> = {};

  // Process oldest-to-newest so lastActiveAt / lastRobot reflect latest event cleanly
  for (let i = sorted.length - 1; i >= 0; i--) {
    const ev = sorted[i];
    if (!ev || !ev.groupId) continue;
    const gid = normalizeGroupId(ev.groupId);
    if (!groups[gid]) {
      groups[gid] = createEmptyGroupSummary(gid, ev.displayName);
    }
    const summary = groups[gid];
    if (ev.displayName) {
      summary.displayName = ev.displayName;
    }
    summary.totalEvents += 1;

    switch (ev.event) {
      case 'login':
        summary.loginCount += 1;
        break;
      case 'generate_plan':
        summary.planGenerations += 1;
        break;
      case 'generate_image':
        summary.imageGenerations += 1;
        break;
      case 'generate_interaction':
        summary.interactionGenerations += 1;
        break;
      case 'save_plan':
      case 'save_interaction':
        summary.savedAssets += 1;
        break;
      case 'run_activity':
        summary.robotRuns += 1;
        break;
      default:
        break;
    }

    summary.totalGenerations =
      summary.planGenerations + summary.imageGenerations + summary.interactionGenerations;
    summary.lastActiveAt = ev.timestamp || summary.lastActiveAt;
    summary.lastEvent = ev.event;
    summary.lastDetail = ev.detail || summary.lastDetail;
    if (ev.robot) {
      summary.lastRobot = ev.robot;
    }
  }

  return {
    groups,
    recentEvents: sorted.slice(0, 100),
    fetchedAt: new Date().toISOString(),
    source,
  };
}

export function getLocalTelemetryDashboard(): TelemetryDashboardData {
  return aggregateEventsToDashboard(readLocalTelemetryEvents(), 'local');
}

async function fetchWithTimeout(
  url: string,
  options: RequestInit,
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<Response> {
  if (typeof AbortController !== 'undefined') {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      return await fetch(url, { ...options, signal: controller.signal as any });
    } finally {
      clearTimeout(timer);
    }
  }
  return fetch(url, options);
}

export interface TrackGroupEventParams {
  groupId: string;
  displayName?: string;
  event: TelemetryEventType;
  detail?: string;
  robot?: string | null;
  configEndpoint?: string;
}

/**
 * Record a group usage event locally and asynchronously push it to the configured
 * cloud telemetry endpoint (e.g. Google Apps Script Web App). Never throws.
 */
export async function trackGroupEvent(params: TrackGroupEventParams): Promise<boolean> {
  const groupId = normalizeGroupId(params.groupId);
  const displayName = sanitizeTelemetryText(
    params.displayName || formatGroupDisplayName(groupId),
    80
  );
  const detail = sanitizeTelemetryText(params.detail || '', 160);
  const robot = sanitizeTelemetryText(params.robot || '', 60);
  const timestamp = new Date().toISOString();
  const sig = computeEventSignature(groupId, params.event, timestamp);

  const record: TelemetryEventRecord = {
    id: `${timestamp}-${groupId}-${params.event}-${Math.random().toString(36).slice(2, 7)}`,
    timestamp,
    groupId,
    displayName,
    event: params.event,
    detail,
    robot: robot || undefined,
    verified: true,
  };

  recordLocalTelemetryEvent(record);

  const endpointInfo = getConfiguredTelemetryEndpoint(params.configEndpoint);
  if (!endpointInfo.url || typeof fetch === 'undefined') {
    return false;
  }

  try {
    const isFirebase = isFirebaseRealtimeDbUrl(endpointInfo.url);
    const postUrl = isFirebase ? buildFirebaseEventsUrl(endpointInfo.url) : endpointInfo.url;
    // Use text/plain on Google Apps Script to send a CORS simple POST request
    // (avoids OPTIONS preflight rejection while preserving JSON payload contents).
    const response = await fetchWithTimeout(postUrl, {
      method: 'POST',
      headers: {
        'Content-Type': isFirebase ? 'application/json' : 'text/plain;charset=utf-8',
      },
      body: JSON.stringify({
        timestamp,
        groupId,
        displayName,
        event: params.event,
        detail,
        robot,
        sig,
      }),
    });
    return response.ok;
  } catch {
    return false;
  }
}

function normalizeIncomingEvent(raw: any): TelemetryEventRecord | null {
  if (!raw || typeof raw !== 'object') return null;
  const rawEvent = String(raw.event || '').trim() as TelemetryEventType;
  const event: TelemetryEventType = VALID_EVENTS.has(rawEvent) ? rawEvent : 'login';
  const groupId = normalizeGroupId(String(raw.groupId || raw.group || ''));
  if (!groupId) return null;
  const timestamp = String(raw.timestamp || new Date().toISOString());
  return {
    id: String(raw.id || `${timestamp}-${groupId}-${event}`),
    timestamp,
    groupId,
    displayName: String(raw.displayName || formatGroupDisplayName(groupId)),
    event,
    detail: String(raw.detail || ''),
    robot: raw.robot ? String(raw.robot) : undefined,
    verified: raw.verified !== false,
  };
}

export async function fetchTelemetryDashboard(params?: {
  configEndpoint?: string;
  adminPasscode?: string;
}): Promise<TelemetryDashboardData> {
  const endpointInfo = getConfiguredTelemetryEndpoint(params?.configEndpoint);
  if (!endpointInfo.url) {
    return getLocalTelemetryDashboard();
  }

  if (typeof fetch === 'undefined') {
    throw new Error('Network fetch is unavailable in this environment.');
  }

  if (isFirebaseRealtimeDbUrl(endpointInfo.url)) {
    const fbBase = buildFirebaseEventsUrl(endpointInfo.url);
    const sep = fbBase.includes('?') ? '&' : '?';
    const fbUrl = `${fbBase}${sep}orderBy=%22$key%22&limitToLast=250&_t=${Date.now()}`;
    const fbResp = await fetchWithTimeout(fbUrl, { method: 'GET' });
    if (!fbResp.ok) {
      throw new Error(`Firebase Realtime DB returned HTTP ${fbResp.status}`);
    }
    const fbData: any = await fbResp.json();
    const rawList =
      fbData && typeof fbData === 'object' && !Array.isArray(fbData)
        ? Object.entries(fbData).map(([k, v]: [string, any]) => ({ id: k, ...(v || {}) }))
        : Array.isArray(fbData)
        ? fbData
        : [];
    const fbEvents = rawList
      .map(normalizeIncomingEvent)
      .filter(Boolean) as TelemetryEventRecord[];
    return aggregateEventsToDashboard(fbEvents, 'cloud');
  }

  const adminHash = computeAdminReadHash(params?.adminPasscode);
  const separator = endpointInfo.url.includes('?') ? '&' : '?';
  const requestUrl = `${endpointInfo.url}${separator}action=dashboard&adminHash=${encodeURIComponent(
    adminHash
  )}&_t=${Date.now()}`;

  const response = await fetchWithTimeout(requestUrl, {
    method: 'GET',
  });

  if (!response.ok) {
    throw new Error(`Telemetry endpoint returned HTTP ${response.status}`);
  }

  const data: any = await response.json();

  if (data && data.mode === 'collect-only') {
    throw new Error(
      'Admin passcode hash mismatch with Google Apps Script. Copy & redeploy the updated Apps Script from the setup wizard below.'
    );
  }

  if (data && data.ok === false) {
    throw new Error(data.error || 'Telemetry endpoint reported an error.');
  }

  // If the endpoint returns raw events array or recentEvents + groups summary:
  const normalizedEvents: TelemetryEventRecord[] = Array.isArray(data?.recentEvents)
    ? (data.recentEvents.map(normalizeIncomingEvent).filter(Boolean) as TelemetryEventRecord[])
    : Array.isArray(data?.events)
    ? (data.events.map(normalizeIncomingEvent).filter(Boolean) as TelemetryEventRecord[])
    : [];

  if (data?.groups && typeof data.groups === 'object') {
    const groups: Record<string, GroupUsageSummary> = {};
    for (const [rawKey, val] of Object.entries(data.groups as Record<string, any>)) {
      if (!val || typeof val !== 'object') continue;
      const gid = normalizeGroupId(val.groupId || rawKey);
      const planGen = Number(val.planGenerations) || 0;
      const imgGen = Number(val.imageGenerations) || 0;
      const intGen = Number(val.interactionGenerations) || 0;
      groups[gid] = {
        groupId: gid,
        displayName: String(val.displayName || formatGroupDisplayName(gid)),
        totalEvents: Number(val.totalEvents) || 0,
        loginCount: Number(val.loginCount) || 0,
        planGenerations: planGen,
        imageGenerations: imgGen,
        interactionGenerations: intGen,
        savedAssets: Number(val.savedAssets) || 0,
        robotRuns: Number(val.robotRuns) || 0,
        totalGenerations:
          typeof val.totalGenerations === 'number' ? val.totalGenerations : planGen + imgGen + intGen,
        lastActiveAt: val.lastActiveAt ? String(val.lastActiveAt) : null,
        lastEvent: (val.lastEvent as TelemetryEventType) || null,
        lastDetail: val.lastDetail ? String(val.lastDetail) : null,
        lastRobot: val.lastRobot ? String(val.lastRobot) : null,
      };
    }
    return {
      groups,
      recentEvents: normalizedEvents,
      fetchedAt: new Date().toISOString(),
      source: 'cloud',
    };
  }

  return aggregateEventsToDashboard(normalizedEvents, 'cloud');
}

export function formatEventBadge(event: TelemetryEventType): {
  label: string;
  icon: string;
  color: string;
  bg: string;
} {
  switch (event) {
    case 'login':
      return { label: 'Login', icon: '🔑', color: '#0065FF', bg: '#EBF3FF' };
    case 'connect_robot':
      return { label: 'Robot Linked', icon: '🤖', color: '#00875A', bg: '#E3FAF0' };
    case 'generate_plan':
      return { label: 'Lesson Plan', icon: '📝', color: '#5E43F3', bg: '#F3F0FC' };
    case 'generate_image':
      return { label: 'AI Image', icon: '🎨', color: '#B83280', bg: '#FFF0F6' };
    case 'generate_interaction':
      return { label: 'Interaction', icon: '🎭', color: '#D97706', bg: '#FFF4E5' };
    case 'save_plan':
      return { label: 'Saved Plan', icon: '💾', color: '#00796B', bg: '#E0F2F1' };
    case 'save_interaction':
      return { label: 'Saved Flow', icon: '📁', color: '#00796B', bg: '#E0F2F1' };
    case 'run_activity':
      return { label: 'Ran on Gigi', icon: '▶️', color: '#00875A', bg: '#E3FAF0' };
    default:
      return { label: String(event), icon: '📌', color: '#48446B', bg: '#F4F3F8' };
  }
}

/**
 * Generates a ready-to-paste Google Apps Script for Google Sheets that logs
 * every group action into an "Events" sheet, maintains a live "Group_Summary"
 * sheet, and serves live JSON metrics back to the Admin Manager Panel.
 */
export function buildGoogleAppsScriptTemplate(
  adminPasscode?: string,
  tokenSalt?: string
): string {
  const expectedAdminHash = computeAdminReadHash(adminPasscode);
  const salt = (tokenSalt ?? getTokenSalt()).trim();

  return `/**
 * @OnlyCurrentDoc
 *
 * Gigi Classroom Webapp — Live Group Usage Telemetry Backend (Google Sheets)
 *
 * SETUP (1 Minute):
 * 1. Create a new Google Sheet → click Extensions → Apps Script.
 * 2. Paste this entire file into Code.gs and click Save (💾).
 * 3. Click Deploy → New deployment → Select type: "Web app".
 *    - Execute as: "Me"
 *    - Who has access: "Anyone"
 * 4. Copy the Web App URL (https://script.google.com/macros/s/.../exec),
 *    paste it into config.local.ts as telemetryEndpoint (and Manager Panel),
 *    then run "npm run deploy" so all group browsers stream live events here!
 */

var EXPECTED_ADMIN_HASH = ${JSON.stringify(expectedAdminHash)};
var TOKEN_SALT = ${JSON.stringify(salt)};
var EVENTS_SHEET_NAME = 'Events';
var SUMMARY_SHEET_NAME = 'Group_Summary';

function sha256Hex(input) {
  var digest = Utilities.computeDigest(
    Utilities.DigestAlgorithm.SHA_256,
    input,
    Utilities.Charset.UTF_8
  );
  return digest
    .map(function (b) {
      var v = b < 0 ? b + 256 : b;
      return (v < 16 ? '0' : '') + v.toString(16);
    })
    .join('');
}

function sanitizeCell(val, maxLen) {
  if (val === null || val === undefined) return '';
  var s = String(val).replace(/[\\r\\n\\t]+/g, ' ').trim();
  if (maxLen && s.length > maxLen) s = s.substring(0, maxLen);
  if (/^[=+\\-@]/.test(s)) s = "'" + s;
  return s;
}

function getOrCreateEventsSheet(ss) {
  var sheet = ss.getSheetByName(EVENTS_SHEET_NAME);
  if (!sheet) {
    sheet = ss.insertSheet(EVENTS_SHEET_NAME);
    sheet.appendRow([
      'Timestamp (UTC)',
      'Group ID',
      'Group Name',
      'Event',
      'Details',
      'Robot',
      'Verified',
    ]);
    sheet.setFrozenRows(1);
    sheet.getRange('A1:G1').setFontWeight('bold');
  }
  return sheet;
}

function rebuildSummarySheet(ss, groupsMap) {
  var sheet = ss.getSheetByName(SUMMARY_SHEET_NAME);
  if (!sheet) {
    sheet = ss.insertSheet(SUMMARY_SHEET_NAME);
  } else {
    sheet.clearContents();
  }
  var rows = [[
    'Group ID',
    'Group Name',
    'Logins',
    'Lesson Plans',
    'AI Images',
    'Interactions',
    'Saved to Robot',
    'Robot Runs',
    'Total AI Generations',
    'Total Events',
    'Last Robot',
    'Last Active (UTC)',
  ]];
  var keys = Object.keys(groupsMap).sort();
  for (var i = 0; i < keys.length; i++) {
    var g = groupsMap[keys[i]];
    rows.push([
      g.groupId,
      g.displayName,
      g.loginCount,
      g.planGenerations,
      g.imageGenerations,
      g.interactionGenerations,
      g.savedAssets,
      g.robotRuns,
      g.totalGenerations,
      g.totalEvents,
      g.lastRobot || '',
      g.lastActiveAt || '',
    ]);
  }
  sheet.getRange(1, 1, rows.length, rows[0].length).setValues(rows);
  sheet.setFrozenRows(1);
  sheet.getRange('A1:L1').setFontWeight('bold');
}

function buildDashboardFromSheet(sheet) {
  var lastRow = sheet.getLastRow();
  var groups = {};
  var recentEvents = [];
  if (lastRow < 2) {
    return { groups: groups, recentEvents: recentEvents };
  }
  var values = sheet.getRange(2, 1, lastRow - 1, 7).getValues();
  for (var i = 0; i < values.length; i++) {
    var r = values[i];
    var ts = r[0] instanceof Date ? r[0].toISOString() : String(r[0] || '');
    var gid = String(r[1] || '').trim().toLowerCase();
    if (!gid) continue;
    var dName = String(r[2] || gid);
    var ev = String(r[3] || 'login');
    var detail = String(r[4] || '');
    var robot = String(r[5] || '');
    var verified = r[6] !== false && String(r[6]).toLowerCase() !== 'false';

    if (!groups[gid]) {
      groups[gid] = {
        groupId: gid,
        displayName: dName,
        totalEvents: 0,
        loginCount: 0,
        planGenerations: 0,
        imageGenerations: 0,
        interactionGenerations: 0,
        savedAssets: 0,
        robotRuns: 0,
        totalGenerations: 0,
        lastActiveAt: null,
        lastEvent: null,
        lastDetail: null,
        lastRobot: null,
      };
    }
    var g = groups[gid];
    g.displayName = dName || g.displayName;
    g.totalEvents += 1;
    if (ev === 'login') g.loginCount += 1;
    else if (ev === 'generate_plan') g.planGenerations += 1;
    else if (ev === 'generate_image') g.imageGenerations += 1;
    else if (ev === 'generate_interaction') g.interactionGenerations += 1;
    else if (ev === 'save_plan' || ev === 'save_interaction') g.savedAssets += 1;
    else if (ev === 'run_activity') g.robotRuns += 1;

    g.totalGenerations = g.planGenerations + g.imageGenerations + g.interactionGenerations;
    g.lastActiveAt = ts || g.lastActiveAt;
    g.lastEvent = ev;
    g.lastDetail = detail || g.lastDetail;
    if (robot) g.lastRobot = robot;
  }

  var startIdx = Math.max(0, values.length - 100);
  for (var j = values.length - 1; j >= startIdx; j--) {
    var row = values[j];
    recentEvents.push({
      id: 'row-' + (j + 2),
      timestamp: row[0] instanceof Date ? row[0].toISOString() : String(row[0] || ''),
      groupId: String(row[1] || ''),
      displayName: String(row[2] || ''),
      event: String(row[3] || 'login'),
      detail: String(row[4] || ''),
      robot: String(row[5] || ''),
      verified: row[6] !== false && String(row[6]).toLowerCase() !== 'false',
    });
  }
  return { groups: groups, recentEvents: recentEvents };
}

function jsonResponse(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}

function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.tryLock(5000);
  try {
    var raw = (e && e.postData && e.postData.contents) ? e.postData.contents : '{}';
    var body = JSON.parse(raw);
    var groupId = String(body.groupId || 'unknown_group')
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, '') || 'unknown_group';
    var displayName = sanitizeCell(body.displayName || groupId, 80);
    var event = String(body.event || 'login')
      .trim()
      .replace(/[^a-z0-9_-]/g, '') || 'login';
    var detail = sanitizeCell(body.detail || '', 160);
    var robot = sanitizeCell(body.robot || '', 60);
    var timestamp = String(body.timestamp || new Date().toISOString())
      .replace(/[^0-9T:.Z+-]/g, '')
      .substring(0, 40);

    var sigInput =
      encodeURIComponent(groupId) +
      '|' +
      encodeURIComponent(event) +
      '|' +
      encodeURIComponent(timestamp) +
      '|' +
      encodeURIComponent(TOKEN_SALT);
    var expectedSig = sha256Hex(sigInput).substring(0, 16);
    var verified = body.sig === expectedSig;

    var ss = SpreadsheetApp.getActiveSpreadsheet();
    var sheet = getOrCreateEventsSheet(ss);
    sheet.appendRow([timestamp, groupId, displayName, event, detail, robot, verified]);

    var dashboard = buildDashboardFromSheet(sheet);
    rebuildSummarySheet(ss, dashboard.groups);

    return jsonResponse({ ok: true, verified: verified });
  } catch (err) {
    return jsonResponse({ ok: false, error: String(err) });
  } finally {
    try { lock.releaseLock(); } catch (ignore) {}
  }
}

function doGet(e) {
  try {
    var adminHash = (e && e.parameter && e.parameter.adminHash) ? String(e.parameter.adminHash) : '';
    if (!EXPECTED_ADMIN_HASH || adminHash !== EXPECTED_ADMIN_HASH) {
      return jsonResponse({ ok: true, mode: 'collect-only' });
    }
    var ss = SpreadsheetApp.getActiveSpreadsheet();
    var sheet = getOrCreateEventsSheet(ss);
    var dashboard = buildDashboardFromSheet(sheet);
    return jsonResponse({
      ok: true,
      groups: dashboard.groups,
      recentEvents: dashboard.recentEvents,
      fetchedAt: new Date().toISOString(),
    });
  } catch (err) {
    return jsonResponse({ ok: false, error: String(err) });
  }
}
`;
}
