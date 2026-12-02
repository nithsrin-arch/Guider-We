import React from 'react';
import ReactTestRenderer from 'react-test-renderer';
import ManagerView from '../src/components/Manager/ManagerView';
import {
  aggregateEventsToDashboard,
  buildGoogleAppsScriptTemplate,
  computeAdminReadHash,
  computeEventSignature,
  fetchTelemetryDashboard,
  isValidTelemetryUrl,
  normalizeGroupId,
  sanitizeTelemetryText,
  setLocalTelemetryEndpoint,
  trackGroupEvent,
} from '../src/utils/telemetry';
import { TelemetryEventRecord } from '../src/types';

describe('Live Group Telemetry & Monitoring', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    setLocalTelemetryEndpoint('');
  });

  test('normalizes group IDs and neutralizes spreadsheet formula injection', () => {
    expect(normalizeGroupId('  Group 1 (Morning) ')).toBe('group_1_morning');
    expect(normalizeGroupId('Mrs_Smith')).toBe('mrs_smith');

    expect(sanitizeTelemetryText('=HYPERLINK("http://evil")')).toBe('\'=HYPERLINK("http://evil")');
    expect(sanitizeTelemetryText('+SUM(A1:A5)')).toBe("'+SUM(A1:A5)");
    expect(sanitizeTelemetryText('Normal Activity\nLine 2')).toBe('Normal Activity Line 2');
  });

  test('validates telemetry URLs strictly', () => {
    expect(isValidTelemetryUrl('https://script.google.com/macros/s/abc123/exec')).toBe(true);
    expect(isValidTelemetryUrl('http://localhost:3000/telemetry')).toBe(true);
    expect(isValidTelemetryUrl('http://insecure.example.com/hook')).toBe(false);
    expect(isValidTelemetryUrl('not-a-url')).toBe(false);
  });

  test('computes ASCII-safe signatures and admin hashes even with Unicode input', () => {
    const adminHash = computeAdminReadHash('gigi2026-🚀');
    expect(adminHash).toHaveLength(64);
    expect(/^[0-9a-f]{64}$/.test(adminHash)).toBe(true);

    const sig = computeEventSignature('group_α', 'generate_plan', '2026-11-12T12:00:00.000Z');
    expect(sig).toHaveLength(16);
    expect(/^[0-9a-f]{16}$/.test(sig)).toBe(true);

    const gsScript = buildGoogleAppsScriptTemplate('gigi2026-🚀');
    expect(gsScript).toContain(adminHash);
  });

  test('aggregates per-group events accurately', () => {
    const sampleEvents: TelemetryEventRecord[] = [
      {
        timestamp: '2026-11-12T10:00:00.000Z',
        groupId: 'group_a',
        displayName: 'Group A',
        event: 'login',
        detail: 'QR / Link Unlock',
      },
      {
        timestamp: '2026-11-12T10:05:00.000Z',
        groupId: 'group_a',
        displayName: 'Group A',
        event: 'generate_plan',
        detail: 'Solar System Lesson',
        robot: 'gigi-02',
      },
      {
        timestamp: '2026-11-12T10:07:00.000Z',
        groupId: 'group_a',
        displayName: 'Group A',
        event: 'generate_image',
        detail: 'mars.png',
        robot: 'gigi-02',
      },
      {
        timestamp: '2026-11-12T10:10:00.000Z',
        groupId: 'group_a',
        displayName: 'Group A',
        event: 'run_activity',
        detail: 'activity_plan_solar',
        robot: 'gigi-02',
      },
      {
        timestamp: '2026-11-12T10:12:00.000Z',
        groupId: 'group_b',
        displayName: 'Group B',
        event: 'generate_interaction',
        detail: 'Math Quiz',
      },
    ];

    const dashboard = aggregateEventsToDashboard(sampleEvents, 'cloud');
    expect(dashboard.groups.group_a.loginCount).toBe(1);
    expect(dashboard.groups.group_a.planGenerations).toBe(1);
    expect(dashboard.groups.group_a.imageGenerations).toBe(1);
    expect(dashboard.groups.group_a.robotRuns).toBe(1);
    expect(dashboard.groups.group_a.totalGenerations).toBe(2);
    expect(dashboard.groups.group_a.lastRobot).toBe('gigi-02');
    expect(dashboard.groups.group_b.interactionGenerations).toBe(1);
    expect(dashboard.groups.group_b.totalGenerations).toBe(1);
  });

  test('dispatches CORS-safe POST on trackGroupEvent and fetches cloud dashboard', async () => {
    const mockFetch = jest.fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ ok: true, verified: true }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          ok: true,
          groups: {
            group_alpha: {
              groupId: 'group_alpha',
              displayName: 'Group Alpha',
              totalEvents: 3,
              loginCount: 1,
              planGenerations: 2,
              imageGenerations: 0,
              interactionGenerations: 0,
              savedAssets: 1,
              robotRuns: 1,
              totalGenerations: 2,
              lastActiveAt: '2026-11-12T12:30:00.000Z',
              lastEvent: 'run_activity',
              lastDetail: 'reading_fluency',
              lastRobot: 'gigi-04',
            },
          },
          recentEvents: [
            {
              id: 'row-2',
              timestamp: '2026-11-12T12:30:00.000Z',
              groupId: 'group_alpha',
              displayName: 'Group Alpha',
              event: 'run_activity',
              detail: 'reading_fluency',
              robot: 'gigi-04',
              verified: true,
            },
          ],
        }),
      });

    global.fetch = mockFetch as any;
    const testEndpoint = 'https://script.google.com/macros/s/test-deploy/exec';

    const sent = await trackGroupEvent({
      groupId: 'group_alpha',
      displayName: 'Group Alpha',
      event: 'generate_plan',
      detail: 'Fraction Adventure',
      robot: 'gigi-04',
      configEndpoint: testEndpoint,
    });

    expect(sent).toBe(true);
    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [postUrl, postInit] = mockFetch.mock.calls[0];
    expect(postUrl).toBe(testEndpoint);
    expect(postInit.method).toBe('POST');
    expect(postInit.headers['Content-Type']).toBe('text/plain;charset=utf-8');
    const parsedBody = JSON.parse(postInit.body);
    expect(parsedBody.groupId).toBe('group_alpha');
    expect(parsedBody.event).toBe('generate_plan');
    expect(parsedBody.sig).toHaveLength(16);

    const cloudDash = await fetchTelemetryDashboard({ configEndpoint: testEndpoint });
    expect(cloudDash.source).toBe('cloud');
    expect(cloudDash.groups.group_alpha.totalGenerations).toBe(2);
    expect(cloudDash.groups.group_alpha.lastRobot).toBe('gigi-04');
    expect(cloudDash.recentEvents).toHaveLength(1);
  });

  test('ManagerView renders live monitoring and cloud-discovered groups cleanly', async () => {
    let renderer: ReactTestRenderer.ReactTestRenderer | undefined;
    const dash = aggregateEventsToDashboard(
      [
        {
          timestamp: '2026-11-12T12:00:00.000Z',
          groupId: 'remote_team_7',
          displayName: 'Remote Team 7',
          event: 'generate_plan',
          detail: 'Ocean Ecosystems',
          robot: 'gigi-07',
        },
      ],
      'cloud'
    );

    try {
      await ReactTestRenderer.act(() => {
        renderer = ReactTestRenderer.create(
          <ManagerView
            adminApiKey="test-key"
            handleSaveAdminApiKey={jest.fn()}
            newUserName=""
            setNewUserName={jest.fn()}
            newUserExpiration="2026-12-31"
            setNewUserExpiration={jest.fn()}
            generatedToken=""
            generateUserToken={jest.fn()}
            issuedTokens={[
              {
                username: 'local_team_1',
                token: 'tok123',
                expiration: '2026-12-31',
                generationCount: 0,
                createdAt: '2026-11-01',
              },
            ]}
            blacklist={[]}
            handleToggleBlacklist={jest.fn()}
            copyToClipboard={jest.fn()}
            activeQrUser={null}
            setActiveQrUser={jest.fn()}
            exportBackup={jest.fn()}
            importBackup={jest.fn()}
            telemetryDashboard={dash}
            telemetryEndpoint="https://script.google.com/macros/s/demo/exec"
            telemetryEndpointSource="bundle_config"
            onSaveTelemetryEndpoint={jest.fn()}
            onRefreshTelemetry={jest.fn()}
            isAutoRefreshTelemetry={true}
            onToggleAutoRefreshTelemetry={jest.fn()}
          />
        );
      });

      const treeStr = JSON.stringify(renderer!.toJSON());
      expect(treeStr).toContain('Remote Team 7');
      expect(treeStr).toContain('Ocean Ecosystems');
      expect(treeStr).toContain('gigi-07');
    } finally {
      await ReactTestRenderer.act(() => {
        renderer?.unmount();
      });
    }
  });
});
