import React, { useState, useMemo, useEffect } from 'react';
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  ScrollView,
  ActivityIndicator,
} from 'react-native';
import { styles } from '../../styles/theme';
import { QRCodeDisplay } from '../Common/QRCodeDisplay';
import {
  GroupUsageSummary,
  IssuedToken,
  TelemetryDashboardData,
} from '../../types';
import { getAdminPasscode, setAdminPasscode } from '../../utils/crypto';
import {
  buildGoogleAppsScriptTemplate,
  formatEventBadge,
  formatGroupDisplayName,
  isValidTelemetryUrl,
  normalizeGroupId,
} from '../../utils/telemetry';

export interface ManagerViewProps {
  adminApiKey: string;
  handleSaveAdminApiKey: (key: string) => void;
  setDecryptedApiKey?: (key: string) => void;
  newUserName: string;
  setNewUserName: (name: string) => void;
  newUserExpiration: string;
  setNewUserExpiration: (exp: string) => void;
  generatedToken: string;
  generateUserToken: () => void;
  issuedTokens: IssuedToken[];
  blacklist: string[];
  handleToggleBlacklist: (username: string) => void;
  copyToClipboard: (text: string, successMessage?: string) => void;
  activeQrUser: string | null;
  setActiveQrUser: (user: string | null) => void;
  exportBackup: () => void;
  importBackup: () => void;
  // Live Group Monitoring Props (optional for backwards compatibility)
  telemetryDashboard?: TelemetryDashboardData | null;
  isSyncingTelemetry?: boolean;
  telemetryError?: string | null;
  telemetryEndpoint?: string;
  telemetryEndpointSource?: 'local_override' | 'bundle_config' | 'env' | 'none';
  onSaveTelemetryEndpoint?: (url: string) => void;
  onRefreshTelemetry?: () => void;
  isAutoRefreshTelemetry?: boolean;
  onToggleAutoRefreshTelemetry?: () => void;
}

function formatTimestampShort(isoString: string | null | undefined): string {
  if (!isoString) return 'Never';
  const d = new Date(isoString);
  if (isNaN(d.getTime())) return isoString;
  return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })}`;
}

export const ManagerView: React.FC<ManagerViewProps> = ({
  adminApiKey,
  handleSaveAdminApiKey,
  setDecryptedApiKey,
  newUserName,
  setNewUserName,
  newUserExpiration,
  setNewUserExpiration,
  generatedToken,
  generateUserToken,
  issuedTokens,
  blacklist,
  handleToggleBlacklist,
  copyToClipboard,
  activeQrUser,
  setActiveQrUser,
  exportBackup,
  importBackup,
  telemetryDashboard = null,
  isSyncingTelemetry = false,
  telemetryError = null,
  telemetryEndpoint = '',
  telemetryEndpointSource = 'none',
  onSaveTelemetryEndpoint,
  onRefreshTelemetry,
  isAutoRefreshTelemetry = true,
  onToggleAutoRefreshTelemetry,
}) => {
  const [customPasscode, setCustomPasscode] = useState(getAdminPasscode());
  const [passcodeSavedMsg, setPasscodeSavedMsg] = useState(false);

  const [endpointDraft, setEndpointDraft] = useState(telemetryEndpoint);
  const [endpointSavedMsg, setEndpointSavedMsg] = useState<string | null>(null);
  const [endpointValidationErr, setEndpointValidationErr] = useState<string | null>(null);
  const [showSetupWizard, setShowSetupWizard] = useState(false);
  const [selectedGroupFilter, setSelectedGroupFilter] = useState<string>('all');

  useEffect(() => {
    setEndpointDraft(telemetryEndpoint);
  }, [telemetryEndpoint]);

  const handleUpdatePasscode = () => {
    if (customPasscode.trim()) {
      setAdminPasscode(customPasscode.trim());
      setPasscodeSavedMsg(true);
      setTimeout(() => setPasscodeSavedMsg(false), 3000);
    }
  };

  const handleApplyEndpoint = () => {
    setEndpointValidationErr(null);
    const trimmed = endpointDraft.trim();
    if (trimmed && !isValidTelemetryUrl(trimmed)) {
      setEndpointValidationErr(
        'Please enter a valid HTTPS Web App URL (e.g. https://script.google.com/macros/s/.../exec).'
      );
      return;
    }
    if (onSaveTelemetryEndpoint) {
      onSaveTelemetryEndpoint(trimmed);
    }
    setEndpointSavedMsg(
      trimmed
        ? 'Monitoring endpoint saved! Remember to also paste it into config.local.ts before deploying so student devices report to it.'
        : 'Monitoring endpoint cleared (using local browser logs only).'
    );
    setTimeout(() => setEndpointSavedMsg(null), 5000);
  };

  // Merge locally issued tokens with any remote groups discovered from live telemetry
  const mergedGroupEntries = useMemo(() => {
    const map = new Map<
      string,
      {
        username: string;
        displayName: string;
        tokenItem: IssuedToken | null;
        usage: GroupUsageSummary | null;
      }
    >();

    for (const item of issuedTokens) {
      const gid = normalizeGroupId(item.username);
      map.set(gid, {
        username: gid,
        displayName: formatGroupDisplayName(item.username),
        tokenItem: item,
        usage: telemetryDashboard?.groups?.[gid] || null,
      });
    }

    if (telemetryDashboard?.groups) {
      for (const [gid, usage] of Object.entries(telemetryDashboard.groups)) {
        if (gid === 'admin' && !map.has('admin')) {
          continue;
        }
        const existing = map.get(gid);
        if (existing) {
          existing.usage = usage;
        } else {
          map.set(gid, {
            username: gid,
            displayName: usage.displayName || formatGroupDisplayName(gid),
            tokenItem: null,
            usage,
          });
        }
      }
    }

    return Array.from(map.values()).sort((a, b) => {
      const tA = a.usage?.lastActiveAt ? new Date(a.usage.lastActiveAt).getTime() : 0;
      const tB = b.usage?.lastActiveAt ? new Date(b.usage.lastActiveAt).getTime() : 0;
      if (tB !== tA) return tB - tA;
      return a.username.localeCompare(b.username);
    });
  }, [issuedTokens, telemetryDashboard]);

  const recentEvents = telemetryDashboard?.recentEvents || [];
  const availableEventGroups = useMemo(() => {
    const ids = new Set<string>();
    for (const ev of recentEvents) {
      if (ev.groupId) ids.add(ev.groupId);
    }
    for (const entry of mergedGroupEntries) {
      ids.add(entry.username);
    }
    return Array.from(ids).sort();
  }, [recentEvents, mergedGroupEntries]);

  const filteredEvents = useMemo(() => {
    if (selectedGroupFilter === 'all') return recentEvents.slice(0, 35);
    return recentEvents.filter((ev) => ev.groupId === selectedGroupFilter).slice(0, 35);
  }, [recentEvents, selectedGroupFilter]);

  const totalLiveGroupsActive = useMemo(() => {
    return Object.keys(telemetryDashboard?.groups || {}).filter((k) => k !== 'admin').length;
  }, [telemetryDashboard]);

  return (
    <ScrollView
      style={styles.scrollView}
      contentContainerStyle={styles.scrollContent}
      showsVerticalScrollIndicator={false}
    >
      <View style={{ gap: 18 }}>
        {/* Live Group Monitoring Card */}
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#0065FF' }]} />
          <View
            style={{
              flexDirection: 'row',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 8,
            }}
          >
            <Text style={styles.cardSectionTitle}>📡 Live Group Monitoring</Text>
            <View
              style={{
                backgroundColor:
                  telemetryEndpointSource === 'bundle_config' || telemetryEndpointSource === 'env'
                    ? '#E3FAF0'
                    : telemetryEndpointSource === 'local_override'
                    ? '#FFF4E5'
                    : '#F4F3F8',
                borderColor:
                  telemetryEndpointSource === 'bundle_config' || telemetryEndpointSource === 'env'
                    ? '#A3EAD0'
                    : telemetryEndpointSource === 'local_override'
                    ? '#FFD8B3'
                    : '#D1CCE6',
                borderWidth: 1,
                paddingHorizontal: 10,
                paddingVertical: 4,
                borderRadius: 12,
              }}
            >
              <Text
                style={{
                  fontSize: 11,
                  fontWeight: '700',
                  color:
                    telemetryEndpointSource === 'bundle_config' || telemetryEndpointSource === 'env'
                      ? '#00875A'
                      : telemetryEndpointSource === 'local_override'
                      ? '#D97706'
                      : '#48446B',
                }}
              >
                {telemetryEndpointSource === 'bundle_config' || telemetryEndpointSource === 'env'
                  ? '🟢 Cloud Sync Active (All Devices)'
                  : telemetryEndpointSource === 'local_override'
                  ? '🟡 Connected Locally (Add to config.local.ts for Students)'
                  : '⚪ Local Browser Only (Connect Google Sheet Below)'}
              </Text>
            </View>
          </View>

          <Text style={{ color: '#706B8E', fontSize: 13, marginTop: 6, lineHeight: 19 }}>
            Monitor every group code in real time (logins, AI lesson plans, images, custom interactions, and robot runs) without re-issuing existing group codes.
          </Text>

          {/* Sync Status & Refresh Bar */}
          <View
            style={{
              marginTop: 12,
              backgroundColor: '#F4F3F8',
              borderRadius: 10,
              padding: 10,
              borderWidth: 1,
              borderColor: '#E2DFF0',
              flexDirection: 'row',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 8,
            }}
          >
            <View style={{ flexShrink: 1 }}>
              <Text style={{ fontSize: 12, fontWeight: '700', color: '#2A2738' }}>
                {telemetryDashboard?.source === 'cloud' ? '☁️ Cloud Feed' : '💻 Local Browser Feed'} •{' '}
                {totalLiveGroupsActive} active group{totalLiveGroupsActive === 1 ? '' : 's'} •{' '}
                {recentEvents.length} recent event{recentEvents.length === 1 ? '' : 's'}
              </Text>
              <Text style={{ fontSize: 11, color: '#706B8E', marginTop: 2 }}>
                Last synced:{' '}
                {telemetryDashboard?.fetchedAt
                  ? formatTimestampShort(telemetryDashboard.fetchedAt)
                  : 'Waiting for first sync...'}
              </Text>
            </View>

            <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
              {onToggleAutoRefreshTelemetry && (
                <TouchableOpacity
                  onPress={onToggleAutoRefreshTelemetry}
                  style={{
                    backgroundColor: isAutoRefreshTelemetry ? '#E3FAF0' : '#FFFFFF',
                    borderColor: isAutoRefreshTelemetry ? '#00C853' : '#D1CCE6',
                    borderWidth: 1,
                    paddingHorizontal: 10,
                    paddingVertical: 6,
                    borderRadius: 8,
                  }}
                >
                  <Text
                    style={{
                      fontSize: 11,
                      fontWeight: '700',
                      color: isAutoRefreshTelemetry ? '#00875A' : '#706B8E',
                    }}
                  >
                    {isAutoRefreshTelemetry ? '⏱ Auto (15s): ON' : '⏱ Auto: OFF'}
                  </Text>
                </TouchableOpacity>
              )}

              {onRefreshTelemetry && (
                <TouchableOpacity
                  onPress={onRefreshTelemetry}
                  disabled={isSyncingTelemetry}
                  style={{
                    backgroundColor: '#5E43F3',
                    paddingHorizontal: 12,
                    paddingVertical: 6,
                    borderRadius: 8,
                    flexDirection: 'row',
                    alignItems: 'center',
                    gap: 6,
                    opacity: isSyncingTelemetry ? 0.7 : 1,
                  }}
                >
                  {isSyncingTelemetry ? (
                    <ActivityIndicator size="small" color="#FFFFFF" />
                  ) : null}
                  <Text style={{ color: '#FFFFFF', fontSize: 11, fontWeight: '700' }}>
                    {isSyncingTelemetry ? 'Syncing...' : '🔄 Refresh Now'}
                  </Text>
                </TouchableOpacity>
              )}
            </View>
          </View>

          {telemetryError ? (
            <View
              style={{
                marginTop: 10,
                backgroundColor: '#FFEBEF',
                borderColor: '#FFCCD6',
                borderWidth: 1,
                borderRadius: 8,
                padding: 10,
              }}
            >
              <Text style={{ color: '#DE350B', fontSize: 12, fontWeight: '600' }}>
                ⚠️ Live Sync Error: {telemetryError}
              </Text>
            </View>
          ) : null}

          {/* Endpoint Input */}
          <View style={{ marginTop: 14 }}>
            <Text style={styles.inputLabel}>Google Apps Script / Telemetry Web App URL</Text>
            <View style={{ flexDirection: 'row', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              <TextInput
                style={[styles.input, { flex: 1, minWidth: 220, marginBottom: 0 }]}
                value={endpointDraft}
                onChangeText={setEndpointDraft}
                placeholder="https://script.google.com/macros/s/.../exec"
                placeholderTextColor="#8F8AA9"
                autoCapitalize="none"
                autoCorrect={false}
              />
              <TouchableOpacity
                onPress={handleApplyEndpoint}
                style={{
                  backgroundColor: '#0065FF',
                  paddingHorizontal: 14,
                  paddingVertical: 12,
                  borderRadius: 10,
                }}
              >
                <Text style={{ color: '#FFFFFF', fontSize: 12, fontWeight: '700' }}>
                  SAVE URL
                </Text>
              </TouchableOpacity>
            </View>
            {endpointValidationErr ? (
              <Text style={{ color: '#DE350B', fontSize: 12, marginTop: 6, fontWeight: '600' }}>
                {endpointValidationErr}
              </Text>
            ) : null}
            {endpointSavedMsg ? (
              <Text style={{ color: '#00875A', fontSize: 12, marginTop: 6, fontWeight: '600' }}>
                ✓ {endpointSavedMsg}
              </Text>
            ) : null}
          </View>

          {/* 1-Minute Setup Wizard Toggle */}
          <TouchableOpacity
            onPress={() => setShowSetupWizard(!showSetupWizard)}
            style={{
              marginTop: 12,
              paddingVertical: 8,
              paddingHorizontal: 10,
              backgroundColor: '#F3F0FC',
              borderRadius: 8,
              borderWidth: 1,
              borderColor: '#D1CCE6',
              flexDirection: 'row',
              justifyContent: 'space-between',
              alignItems: 'center',
            }}
          >
            <Text style={{ fontSize: 12, fontWeight: '700', color: '#5E43F3' }}>
              ⚡ 1-Minute Google Sheet Live Backend Setup Instructions
            </Text>
            <Text style={{ fontSize: 12, fontWeight: '700', color: '#5E43F3' }}>
              {showSetupWizard ? '▲ Hide' : '▼ Show'}
            </Text>
          </TouchableOpacity>

          {showSetupWizard && (
            <View
              style={{
                marginTop: 10,
                backgroundColor: '#F9F8FD',
                borderRadius: 10,
                padding: 12,
                borderWidth: 1,
                borderColor: '#E2DFF0',
                gap: 8,
              }}
            >
              <Text style={{ fontSize: 12, color: '#2A2738', lineHeight: 18 }}>
                <Text style={{ fontWeight: '700' }}>1.</Text> Create a blank Google Sheet and click{' '}
                <Text style={{ fontWeight: '700' }}>Extensions → Apps Script</Text>.{'\n'}
                <Text style={{ fontWeight: '700' }}>2.</Text> Click the button below to copy the ready-to-use backend script (pre-locked to your Admin Passcode so students cannot read logs), paste it into{' '}
                <Text style={{ fontFamily: 'monospace' }}>Code.gs</Text>, and save.{'\n'}
                <Text style={{ fontWeight: '700' }}>3.</Text> Click{' '}
                <Text style={{ fontWeight: '700' }}>Deploy → New deployment → Web app</Text>, set{' '}
                <Text style={{ fontWeight: '700' }}>Execute as: Me</Text> and{' '}
                <Text style={{ fontWeight: '700' }}>Who has access: Anyone</Text>, then copy the{' '}
                <Text style={{ fontFamily: 'monospace' }}>.../exec</Text> URL.{'\n'}
                <Text style={{ fontWeight: '700' }}>4.</Text> Paste that URL above AND into{' '}
                <Text style={{ fontFamily: 'monospace' }}>config.local.ts</Text>{' '}
                (<Text style={{ fontFamily: 'monospace' }}>telemetryEndpoint</Text>), then run{' '}
                <Text style={{ fontFamily: 'monospace' }}>npm run deploy</Text>. All existing group codes will immediately report live!
              </Text>

              <TouchableOpacity
                onPress={() =>
                  copyToClipboard(
                    buildGoogleAppsScriptTemplate(customPasscode.trim() || getAdminPasscode()),
                    'Pre-configured Google Apps Script copied to clipboard!'
                  )
                }
                style={{
                  backgroundColor: '#5E43F3',
                  paddingVertical: 10,
                  paddingHorizontal: 14,
                  borderRadius: 8,
                  alignItems: 'center',
                  marginTop: 4,
                }}
              >
                <Text style={{ color: '#FFFFFF', fontSize: 12, fontWeight: '700' }}>
                  📋 COPY GOOGLE APPS SCRIPT (PRE-CONFIGURED FOR YOUR ADMIN KEY)
                </Text>
              </TouchableOpacity>
            </View>
          )}
        </View>

        {/* Issued Tokens & Live Group Usage List */}
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#00FF66' }]} />
          <Text style={styles.cardSectionTitle}>📊 Active Groups & Live Usage Logs</Text>
          <Text style={{ color: '#706B8E', fontSize: 14, marginTop: 6, marginBottom: 12, lineHeight: 20 }}>
            Live per-group breakdown of logins, AI lesson plans, images, custom interactions, and robot executions. Groups using previously issued codes appear automatically as soon as they use the app.
          </Text>

          {mergedGroupEntries.length > 0 ? (
            <View style={{ gap: 12 }}>
              {mergedGroupEntries.map(({ username, displayName, tokenItem, usage }) => {
                const isRevoked = blacklist.includes(username.toLowerCase());
                const totalGen = usage
                  ? usage.totalGenerations
                  : tokenItem?.generationCount || 0;
                const lastBadge = usage?.lastEvent ? formatEventBadge(usage.lastEvent) : null;

                return (
                  <View
                    key={username}
                    style={{
                      backgroundColor: '#F9F8FD',
                      borderRadius: 12,
                      padding: 12,
                      borderWidth: 1.5,
                      borderColor: isRevoked ? '#FFCCD6' : usage ? '#C5D8FF' : '#ECE9F5',
                      gap: 8,
                    }}
                  >
                    <View
                      style={{
                        flexDirection: 'row',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        flexWrap: 'wrap',
                        gap: 6,
                      }}
                    >
                      <View style={{ flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
                        <Text
                          style={{
                            fontWeight: '700',
                            fontSize: 15,
                            color: isRevoked ? '#DE350B' : '#1A153B',
                          }}
                        >
                          {displayName}
                        </Text>
                        <Text
                          style={{
                            fontSize: 11,
                            color: '#706B8E',
                            fontFamily: 'monospace',
                          }}
                        >
                          ({username})
                        </Text>
                        {!tokenItem && (
                          <Text
                            style={{
                              fontSize: 10,
                              color: '#0065FF',
                              fontWeight: '700',
                              backgroundColor: '#EBF3FF',
                              paddingHorizontal: 6,
                              paddingVertical: 2,
                              borderRadius: 6,
                              borderWidth: 1,
                              borderColor: '#B3D4FF',
                            }}
                          >
                            ☁️ DISCOVERED LIVE
                          </Text>
                        )}
                        {isRevoked && (
                          <Text
                            style={{
                              fontSize: 10,
                              color: '#DE350B',
                              fontWeight: '700',
                              backgroundColor: '#FFEBEF',
                              paddingHorizontal: 6,
                              paddingVertical: 1,
                              borderRadius: 6,
                              borderWidth: 1,
                              borderColor: '#FFCCD6',
                            }}
                          >
                            REVOKED
                          </Text>
                        )}
                      </View>
                      <TouchableOpacity
                        onPress={() => handleToggleBlacklist(username)}
                        style={{
                          backgroundColor: isRevoked ? '#E6FFF0' : '#FFEBEF',
                          paddingHorizontal: 10,
                          paddingVertical: 5,
                          borderRadius: 6,
                          borderWidth: 1,
                          borderColor: isRevoked ? '#00E676' : '#FFCCD6',
                        }}
                      >
                        <Text
                          style={{
                            color: isRevoked ? '#00C853' : '#DE350B',
                            fontSize: 11,
                            fontWeight: '700',
                          }}
                        >
                          {isRevoked ? 'Restore Access' : 'Revoke Access'}
                        </Text>
                      </TouchableOpacity>
                    </View>

                    <View
                      style={{
                        flexDirection: 'row',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        flexWrap: 'wrap',
                        gap: 6,
                      }}
                    >
                      {tokenItem ? (
                        <Text style={{ color: '#706B8E', fontSize: 12 }}>
                          Issued:{' '}
                          <Text style={{ color: '#3A355A', fontWeight: '600' }}>
                            {tokenItem.createdAt}
                          </Text>{' '}
                          | Exp:{' '}
                          <Text style={{ color: '#3A355A', fontWeight: '600' }}>
                            {tokenItem.expiration}
                          </Text>
                        </Text>
                      ) : (
                        <Text style={{ color: '#706B8E', fontSize: 12 }}>
                          Active token issued externally / earlier session
                        </Text>
                      )}

                      <View style={{ flexDirection: 'row', gap: 6, alignItems: 'center' }}>
                        <Text
                          style={{
                            color: '#5E43F3',
                            fontSize: 12,
                            fontWeight: '700',
                            backgroundColor: '#F3F0FC',
                            paddingHorizontal: 8,
                            paddingVertical: 2,
                            borderRadius: 8,
                          }}
                        >
                          {totalGen} AI generation{totalGen === 1 ? '' : 's'}
                        </Text>
                        {usage ? (
                          <Text
                            style={{
                              color: '#00875A',
                              fontSize: 12,
                              fontWeight: '700',
                              backgroundColor: '#E3FAF0',
                              paddingHorizontal: 8,
                              paddingVertical: 2,
                              borderRadius: 8,
                            }}
                          >
                            {usage.totalEvents} total event{usage.totalEvents === 1 ? '' : 's'}
                          </Text>
                        ) : null}
                      </View>
                    </View>

                    {/* Detailed Per-Group Live Breakdown Pills */}
                    <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 6 }}>
                      {[
                        { label: 'Logins', val: usage?.loginCount || 0, icon: '🔑' },
                        { label: 'Plans', val: usage?.planGenerations || 0, icon: '📝' },
                        { label: 'Images', val: usage?.imageGenerations || 0, icon: '🎨' },
                        { label: 'Interactions', val: usage?.interactionGenerations || 0, icon: '🎭' },
                        { label: 'Saved', val: usage?.savedAssets || 0, icon: '💾' },
                        { label: 'Robot Runs', val: usage?.robotRuns || 0, icon: '▶️' },
                      ].map((metric) => (
                        <View
                          key={metric.label}
                          style={{
                            backgroundColor: metric.val > 0 ? '#FFFFFF' : '#F4F3F8',
                            borderWidth: 1,
                            borderColor: metric.val > 0 ? '#D1CCE6' : '#ECE9F5',
                            borderRadius: 6,
                            paddingHorizontal: 8,
                            paddingVertical: 3,
                          }}
                        >
                          <Text
                            style={{
                              fontSize: 11,
                              color: metric.val > 0 ? '#2A2738' : '#8F8AA9',
                              fontWeight: metric.val > 0 ? '700' : '500',
                            }}
                          >
                            {metric.icon} {metric.label}: {metric.val}
                          </Text>
                        </View>
                      ))}
                    </View>

                    {/* Last Seen & Robot Info */}
                    {usage?.lastActiveAt ? (
                      <View
                        style={{
                          flexDirection: 'row',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          flexWrap: 'wrap',
                          gap: 6,
                          backgroundColor: '#FFFFFF',
                          paddingHorizontal: 8,
                          paddingVertical: 5,
                          borderRadius: 6,
                          borderWidth: 1,
                          borderColor: '#ECE9F5',
                        }}
                      >
                        <Text style={{ fontSize: 11, color: '#48446B' }}>
                          🕒 Last active:{' '}
                          <Text style={{ fontWeight: '700' }}>
                            {formatTimestampShort(usage.lastActiveAt)}
                          </Text>
                          {lastBadge
                            ? ` • ${lastBadge.icon} ${lastBadge.label}${
                                usage.lastDetail ? ` (${usage.lastDetail})` : ''
                              }`
                            : ''}
                        </Text>
                        {usage.lastRobot ? (
                          <Text
                            style={{
                              fontSize: 11,
                              fontWeight: '700',
                              color: '#00875A',
                            }}
                          >
                            🤖 {usage.lastRobot}
                          </Text>
                        ) : null}
                      </View>
                    ) : null}

                    {/* Token Copy & QR Display (if stored locally) */}
                    {tokenItem ? (
                      <>
                        <View
                          style={{
                            flexDirection: 'row',
                            gap: 6,
                            alignItems: 'center',
                            backgroundColor: '#FFFFFF',
                            paddingHorizontal: 8,
                            paddingVertical: 6,
                            borderRadius: 6,
                            borderWidth: 1,
                            borderColor: '#ECE9F5',
                          }}
                        >
                          <TextInput
                            style={{
                              flex: 1,
                              fontSize: 11,
                              color: '#48446B',
                              fontFamily: 'monospace',
                              padding: 0,
                            }}
                            value={tokenItem.token}
                            editable={false}
                            selectTextOnFocus={true}
                          />
                          <TouchableOpacity
                            style={{
                              backgroundColor: '#F4F3F8',
                              paddingHorizontal: 8,
                              paddingVertical: 4,
                              borderRadius: 4,
                              borderWidth: 1,
                              borderColor: '#D1CCE6',
                            }}
                            onPress={() => copyToClipboard(tokenItem.token)}
                          >
                            <Text style={{ fontSize: 10, color: '#5E43F3', fontWeight: '700' }}>
                              Copy
                            </Text>
                          </TouchableOpacity>
                          <TouchableOpacity
                            style={{
                              backgroundColor:
                                activeQrUser === tokenItem.username ? '#5E43F3' : '#F4F3F8',
                              paddingHorizontal: 8,
                              paddingVertical: 4,
                              borderRadius: 4,
                              borderWidth: 1,
                              borderColor:
                                activeQrUser === tokenItem.username ? '#5E43F3' : '#D1CCE6',
                            }}
                            onPress={() =>
                              setActiveQrUser(
                                activeQrUser === tokenItem.username ? null : tokenItem.username
                              )
                            }
                          >
                            <Text
                              style={{
                                fontSize: 10,
                                color:
                                  activeQrUser === tokenItem.username ? '#FFFFFF' : '#5E43F3',
                                fontWeight: '700',
                              }}
                            >
                              QR Code
                            </Text>
                          </TouchableOpacity>
                        </View>

                        {activeQrUser === tokenItem.username &&
                          (() => {
                            const currentOrigin =
                              typeof window !== 'undefined'
                                ? window.location.origin + window.location.pathname
                                : 'https://gogordon-iu.github.io/gigi-app/';
                            const fullUrl = `${currentOrigin}?key=${tokenItem.token}`;
                            return (
                              <View
                                style={{
                                  alignItems: 'center',
                                  marginTop: 6,
                                  padding: 12,
                                  backgroundColor: '#FFFFFF',
                                  borderRadius: 8,
                                  borderWidth: 1,
                                  borderColor: '#E2DFF0',
                                }}
                              >
                                <QRCodeDisplay value={fullUrl} size={150} />
                                <Text
                                  style={{
                                    fontSize: 11,
                                    color: '#706B8E',
                                    marginTop: 8,
                                    textAlign: 'center',
                                  }}
                                >
                                  Scan this QR code with a phone to log in instantly.
                                </Text>
                              </View>
                            );
                          })()}
                      </>
                    ) : null}
                  </View>
                );
              })}
            </View>
          ) : (
            <Text style={{ color: '#706B8E', fontStyle: 'italic', fontSize: 13 }}>
              No groups recorded yet. Issue a new group token below or connect your Google Sheet Web App URL above to pull live group activity.
            </Text>
          )}

          <View
            style={{
              flexDirection: 'row',
              gap: 10,
              marginTop: 16,
              borderTopWidth: 1,
              borderTopColor: '#ECE9F5',
              paddingTop: 12,
            }}
          >
            <TouchableOpacity
              onPress={exportBackup}
              style={{
                flex: 1,
                backgroundColor: '#F4F3F8',
                paddingVertical: 8,
                borderRadius: 8,
                borderWidth: 1,
                borderColor: '#D1CCE6',
                alignItems: 'center',
              }}
            >
              <Text style={{ fontSize: 11, color: '#5E43F3', fontWeight: '700' }}>
                📤 Export Tokens Backup
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              onPress={importBackup}
              style={{
                flex: 1,
                backgroundColor: '#F4F3F8',
                paddingVertical: 8,
                borderRadius: 8,
                borderWidth: 1,
                borderColor: '#D1CCE6',
                alignItems: 'center',
              }}
            >
              <Text style={{ fontSize: 11, color: '#5E43F3', fontWeight: '700' }}>
                📥 Import Tokens Backup
              </Text>
            </TouchableOpacity>
          </View>
        </View>

        {/* Live Group Activity Stream Card */}
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#8B5CF6' }]} />
          <Text style={styles.cardSectionTitle}>🕒 Live Group Activity Stream</Text>
          <Text style={{ color: '#706B8E', fontSize: 13, marginTop: 6, marginBottom: 10, lineHeight: 19 }}>
            Real-time chronological log of actions taken by each group across the app.
          </Text>

          {availableEventGroups.length > 0 && (
            <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginBottom: 12 }}>
              <TouchableOpacity
                onPress={() => setSelectedGroupFilter('all')}
                style={{
                  backgroundColor: selectedGroupFilter === 'all' ? '#5E43F3' : '#F4F3F8',
                  paddingHorizontal: 10,
                  paddingVertical: 5,
                  borderRadius: 14,
                  borderWidth: 1,
                  borderColor: selectedGroupFilter === 'all' ? '#5E43F3' : '#D1CCE6',
                }}
              >
                <Text
                  style={{
                    fontSize: 11,
                    fontWeight: '700',
                    color: selectedGroupFilter === 'all' ? '#FFFFFF' : '#48446B',
                  }}
                >
                  All Groups ({recentEvents.length})
                </Text>
              </TouchableOpacity>

              {availableEventGroups.map((gid) => {
                const active = selectedGroupFilter === gid;
                return (
                  <TouchableOpacity
                    key={gid}
                    onPress={() => setSelectedGroupFilter(gid)}
                    style={{
                      backgroundColor: active ? '#5E43F3' : '#F4F3F8',
                      paddingHorizontal: 10,
                      paddingVertical: 5,
                      borderRadius: 14,
                      borderWidth: 1,
                      borderColor: active ? '#5E43F3' : '#D1CCE6',
                    }}
                  >
                    <Text
                      style={{
                        fontSize: 11,
                        fontWeight: '700',
                        color: active ? '#FFFFFF' : '#48446B',
                      }}
                    >
                      {formatGroupDisplayName(gid)}
                    </Text>
                  </TouchableOpacity>
                );
              })}
            </View>
          )}

          {filteredEvents.length > 0 ? (
            <View style={{ gap: 6 }}>
              {filteredEvents.map((ev, idx) => {
                const badge = formatEventBadge(ev.event);
                return (
                  <View
                    key={ev.id || `${ev.timestamp}-${idx}`}
                    style={{
                      flexDirection: 'row',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: 6,
                      backgroundColor: '#F9F8FD',
                      paddingHorizontal: 10,
                      paddingVertical: 7,
                      borderRadius: 8,
                      borderWidth: 1,
                      borderColor: '#ECE9F5',
                    }}
                  >
                    <View
                      style={{
                        flexDirection: 'row',
                        alignItems: 'center',
                        flexWrap: 'wrap',
                        gap: 6,
                        flexShrink: 1,
                      }}
                    >
                      <View
                        style={{
                          backgroundColor: badge.bg,
                          paddingHorizontal: 7,
                          paddingVertical: 2,
                          borderRadius: 6,
                        }}
                      >
                        <Text style={{ fontSize: 11, fontWeight: '700', color: badge.color }}>
                          {badge.icon} {badge.label}
                        </Text>
                      </View>
                      <Text style={{ fontSize: 12, fontWeight: '700', color: '#1A153B' }}>
                        {ev.displayName || formatGroupDisplayName(ev.groupId)}
                      </Text>
                      {ev.detail ? (
                        <Text style={{ fontSize: 12, color: '#48446B' }} numberOfLines={1}>
                          — {ev.detail}
                        </Text>
                      ) : null}
                      {ev.robot ? (
                        <Text style={{ fontSize: 11, color: '#00875A', fontWeight: '600' }}>
                          [🤖 {ev.robot}]
                        </Text>
                      ) : null}
                    </View>
                    <Text style={{ fontSize: 11, color: '#8F8AA9', fontFamily: 'monospace' }}>
                      {formatTimestampShort(ev.timestamp)}
                    </Text>
                  </View>
                );
              })}
            </View>
          ) : (
            <Text style={{ color: '#706B8E', fontStyle: 'italic', fontSize: 13 }}>
              No events recorded yet for this filter.
            </Text>
          )}
        </View>

        {/* Issue Token Card */}
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#5C38FF' }]} />
          <Text style={styles.cardSectionTitle}>🎫 Issue New User / Group Token</Text>
          <Text style={{ color: '#706B8E', fontSize: 14, marginTop: 6, lineHeight: 20 }}>
            Generate custom signed access keys for groups. A signed key lets them use the robot and your Azure key safely while attributing usage to their group ID.
          </Text>

          <View style={{ marginTop: 10, marginBottom: 12 }}>
            <Text style={styles.inputLabel}>Group Name / Class ID</Text>
            <TextInput
              style={styles.input}
              value={newUserName}
              onChangeText={setNewUserName}
              placeholder="e.g. group_1 or mrs_smith"
              placeholderTextColor="#8F8AA9"
              autoCapitalize="none"
              autoCorrect={false}
            />
          </View>

          <View style={{ marginBottom: 16 }}>
            <Text style={styles.inputLabel}>Expiration Date (YYYY-MM-DD)</Text>
            <TextInput
              style={styles.input}
              value={newUserExpiration}
              onChangeText={setNewUserExpiration}
              placeholder="2026-12-31"
              placeholderTextColor="#8F8AA9"
            />
          </View>

          <TouchableOpacity
            style={styles.connectButton}
            onPress={generateUserToken}
            activeOpacity={0.85}
          >
            <Text style={styles.buttonText}>GENERATE USER KEY</Text>
          </TouchableOpacity>

          {generatedToken ? (
            <View
              style={{
                marginTop: 16,
                backgroundColor: '#F4F3F8',
                borderRadius: 12,
                padding: 14,
                borderWidth: 1.5,
                borderColor: '#E2DFF0',
                gap: 10,
              }}
            >
              <Text style={[styles.inputLabel, { fontSize: 13 }]}>
                Generated Token (Copy and send to group):
              </Text>
              <TextInput
                style={[
                  styles.input,
                  {
                    backgroundColor: '#FFFFFF',
                    fontSize: 13,
                    minHeight: 45,
                    color: '#5E43F3',
                    fontWeight: '600',
                  },
                ]}
                value={generatedToken}
                editable={false}
                selectTextOnFocus={true}
              />
              {(() => {
                const currentOrigin =
                  typeof window !== 'undefined'
                    ? window.location.origin + window.location.pathname
                    : 'https://gogordon-iu.github.io/gigi-app/';
                const fullUrl = `${currentOrigin}?key=${generatedToken}`;
                return (
                  <View
                    style={{
                      alignItems: 'center',
                      backgroundColor: '#FFFFFF',
                      padding: 12,
                      borderRadius: 8,
                      borderWidth: 1,
                      borderColor: '#E2DFF0',
                    }}
                  >
                    <QRCodeDisplay value={fullUrl} size={160} />
                    <Text
                      style={{
                        fontSize: 11,
                        color: '#706B8E',
                        marginTop: 8,
                        textAlign: 'center',
                      }}
                    >
                      Scan this QR code with a phone to log in instantly.
                    </Text>
                  </View>
                );
              })()}
            </View>
          ) : null}
        </View>

        {/* Azure API Key Configuration Card */}
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#FF9900' }]} />
          <Text style={styles.cardSectionTitle}>🔑 Azure OpenAI API Key Settings</Text>
          <Text style={{ color: '#706B8E', fontSize: 14, marginTop: 6, lineHeight: 20 }}>
            Configure the Azure OpenAI API key. This key will be securely embedded inside new user tokens and saved locally in your browser.
          </Text>

          <View style={{ marginTop: 12, marginBottom: 16 }}>
            <Text style={styles.inputLabel}>Azure API Key</Text>
            <TextInput
              style={styles.input}
              value={adminApiKey}
              onChangeText={(val) => {
                handleSaveAdminApiKey(val);
                if (typeof setDecryptedApiKey !== 'undefined') {
                  setDecryptedApiKey(val);
                }
              }}
              placeholder="Enter Azure OpenAI API Key"
              placeholderTextColor="#8F8AA9"
              secureTextEntry={true}
              autoCapitalize="none"
              autoCorrect={false}
            />
            {!adminApiKey && (
              <Text style={{ color: '#DE350B', fontSize: 12, marginTop: 6, fontWeight: '600' }}>
                ⚠️ API Key is currently not set! Users will not be able to generate plans or tokens.
              </Text>
            )}
          </View>
        </View>

        {/* Admin Passcode Card */}
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#00C853' }]} />
          <Text style={styles.cardSectionTitle}>🔒 Admin Master Passcode</Text>
          <Text style={{ color: '#706B8E', fontSize: 14, marginTop: 6, lineHeight: 20 }}>
            Customize your local administrator passcode used to unlock this system.
          </Text>

          <View style={{ marginTop: 12, marginBottom: 12 }}>
            <Text style={styles.inputLabel}>Admin Passcode</Text>
            <TextInput
              style={styles.input}
              value={customPasscode}
              onChangeText={setCustomPasscode}
              placeholder="Enter new admin passcode"
              placeholderTextColor="#8F8AA9"
              autoCapitalize="none"
              autoCorrect={false}
            />
          </View>

          <TouchableOpacity
            style={styles.connectButton}
            onPress={handleUpdatePasscode}
            activeOpacity={0.85}
          >
            <Text style={styles.buttonText}>UPDATE ADMIN PASSCODE</Text>
          </TouchableOpacity>
          {passcodeSavedMsg && (
            <Text
              style={{
                color: '#00C853',
                fontSize: 13,
                fontWeight: '700',
                marginTop: 8,
                textAlign: 'center',
              }}
            >
              ✓ Admin passcode saved successfully!
            </Text>
          )}
        </View>

        {/* Revoke Access Card */}
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#DE350B' }]} />
          <Text style={styles.cardSectionTitle}>🚫 Revoke User Access (Manual Search)</Text>
          <Text style={{ color: '#706B8E', fontSize: 14, marginTop: 6, lineHeight: 20 }}>
            Revoke a group's token locally by typing their ID below.
          </Text>

          <View style={{ flexDirection: 'row', gap: 10, marginTop: 10, marginBottom: 16 }}>
            <TextInput
              style={[styles.input, { flex: 2 }]}
              placeholder="Enter group ID to revoke (e.g. group_1)"
              placeholderTextColor="#8F8AA9"
              onSubmitEditing={(e) => {
                const val = e.nativeEvent.text.trim();
                if (val) handleToggleBlacklist(val);
              }}
            />
          </View>

          {blacklist.length > 0 ? (
            <View style={{ gap: 8 }}>
              <Text style={styles.inputLabel}>Revoked Accounts:</Text>
              {blacklist.map((user) => (
                <View
                  key={user}
                  style={{
                    flexDirection: 'row',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    backgroundColor: '#FFEBEF',
                    padding: 10,
                    borderRadius: 10,
                    borderWidth: 1.5,
                    borderColor: '#FFCCD6',
                  }}
                >
                  <Text style={{ color: '#DE350B', fontWeight: '700', fontSize: 14 }}>
                    {user}
                  </Text>
                  <TouchableOpacity
                    onPress={() => handleToggleBlacklist(user)}
                    style={{
                      backgroundColor: '#FFFFFF',
                      paddingHorizontal: 12,
                      paddingVertical: 6,
                      borderRadius: 6,
                      borderWidth: 1.5,
                      borderColor: '#FFCCD6',
                    }}
                  >
                    <Text style={{ color: '#DE350B', fontSize: 12, fontWeight: '700' }}>
                      Restore
                    </Text>
                  </TouchableOpacity>
                </View>
              ))}
            </View>
          ) : (
            <Text style={{ color: '#706B8E', fontStyle: 'italic', fontSize: 13 }}>
              No accounts currently revoked.
            </Text>
          )}
        </View>
      </View>
    </ScrollView>
  );
};

export default ManagerView;
