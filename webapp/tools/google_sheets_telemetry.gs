/**
 * @OnlyCurrentDoc
 *
 * Gigi Classroom Webapp — Live Group Usage Telemetry Backend (Google Sheets)
 *
 * NOTE: You can also copy a pre-configured version of this script (with your
 * custom Admin Passcode hash already filled in) directly from:
 * Gigi Webapp -> Manager Panel -> "1-Minute Google Sheet Setup" -> "Copy Apps Script".
 */

// Default hash corresponds to default admin passcode ("gigi2026").
// If you changed your Admin Passcode in Manager Panel, copy the script from Manager Panel instead!
var EXPECTED_ADMIN_HASH = "73de043e56b3f228e9e2ffe1e0e5a13d39ae3ddd52db371db6f325860874510f";
var TOKEN_SALT = "gigi-token-salt-2026";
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
  var s = String(val).replace(/[\r\n\t]+/g, ' ').trim();
  if (maxLen && s.length > maxLen) s = s.substring(0, maxLen);
  if (/^[=+\-@]/.test(s)) s = "'" + s;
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
