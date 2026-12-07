import React, { useEffect, useMemo, useState } from 'react';
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  ScrollView,
  StyleSheet,
  Image,
} from 'react-native';
import { styles } from '../../styles/theme';
import { ConnectionStatus } from '../../types';

/**
 * Guide Mode tab
 * --------------
 * Controls Gigi's camera guide mode (gigi.guide on the robot):
 *  - camera guidance with spoken directions + a pat when the person arrives
 *  - indoor + outdoor vision (stop signs, vehicles, stairs, doors ...)
 *  - robot <-> person conversation (typed here or spoken to the robot)
 *  - right-hand feedback: a pat on arrival, a tap for alerts, and the spoken
 *    warning "Stop! Stop! Stop!" for emergencies (no extra motors)
 * Everything travels over the existing Bluetooth / Wi-Fi link using the
 * daemon commands guide_status, guide_config and guide_control.
 */

export interface GuideTranscriptEntry {
  who: 'robot' | 'person' | 'system';
  text: string;
  t: number;
}

export interface GuideViewProps {
  connectionStatus: ConnectionStatus;
  isRobotCalibrated: boolean | null;
  isGuideRunning: boolean;
  guideStatus: any;
  guideConfig: any;
  guideModelInfo: { model: string | null; present: boolean } | null;
  guideTranscript: GuideTranscriptEntry[];
  guideEvents: any[];
  onStartGuide: (target?: string) => void;
  onStopGuide: () => void;
  onRefresh: () => void;
  onControl: (action: string, extra?: Record<string, any>) => void;
  onSaveConfig: (config: Record<string, any>) => void;
  onCalibrate: () => void;
  robotUpdate?: { running: boolean; pct: number; text: string } | null;
  guideNeedsUpdate?: boolean;
  onInstallUpdate?: () => void;
  onInstallModel?: () => void;
  guideFrame?: { jpeg: string; w: number; h: number; t: number } | null;
  guideCameraOn?: boolean;
  onCamera?: (enabled: boolean) => void;
  guideRoute?: any;
  headsetStatus?: any;
  headsetDevices?: any[];
  headsetBusy?: string | null;
  headsetMessage?: string;
  onInstallHeadsetSupport?: () => void;
  onHeadsetScan?: () => void;
  onHeadsetConnect?: (mac: string, mode: 'talk' | 'listen', mirror: boolean) => void;
  onHeadsetSet?: (patch: Record<string, any>) => void;
  onHeadsetDisconnect?: () => void;
  onHeadsetRefresh?: () => void;
  onHeadsetTest?: () => void;
  onHeadsetMicTest?: () => void;
  onHeadsetRepair?: () => void;
}

/** 0-100 % volume control: − / tappable 10-step bar / +. */
const VolumeBar: React.FC<{ value: number; onChange: (v: number) => void; disabled?: boolean }> = ({ value, onChange, disabled }) => {
  const steps = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
  const set = (v: number) => !disabled && onChange(Math.max(0, Math.min(100, v)));
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 6, opacity: disabled ? 0.45 : 1 } as any}>
      <TouchableOpacity onPress={() => set(value - 10)} accessibilityRole="button" accessibilityLabel="Volume down"
        style={{ width: 36, height: 36, borderRadius: 18, backgroundColor: '#ECE8FF', alignItems: 'center', justifyContent: 'center' }}>
        <Text style={{ fontSize: 18, fontWeight: '800', color: '#5E43F3' }}>−</Text>
      </TouchableOpacity>
      <View style={{ flexDirection: 'row', alignItems: 'flex-end', gap: 3, flex: 1, height: 30 } as any}
        accessibilityRole="adjustable" accessibilityLabel={`Volume ${value} percent`}>
        {steps.map((st) => (
          <TouchableOpacity key={st} onPress={() => set(st)} style={{ flex: 1, height: 8 + st * 0.22, borderRadius: 3,
            backgroundColor: st <= value ? '#B04BE0' : '#E2DFF0' }} accessibilityLabel={`Set volume to ${st}%`} />
        ))}
      </View>
      <TouchableOpacity onPress={() => set(value + 10)} accessibilityRole="button" accessibilityLabel="Volume up"
        style={{ width: 36, height: 36, borderRadius: 18, backgroundColor: '#ECE8FF', alignItems: 'center', justifyContent: 'center' }}>
        <Text style={{ fontSize: 18, fontWeight: '800', color: '#5E43F3' }}>+</Text>
      </TouchableOpacity>
      <Text style={{ width: 46, textAlign: 'right', fontWeight: '800', color: '#2A2738' }}>{value}%</Text>
    </View>
  );
};

/** Rough top-down sketch of the route (no odometry): dots along the path. */
const RouteSketch: React.FC<{ points: number[][] }> = ({ points }) => {
  const size = 220;
  if (!points || points.length < 2) return null;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const span = Math.max(maxX - minX, maxY - minY, 1);
  const px = (x: number) => 16 + ((x - minX) / span) * (size - 32) + ((size - 32) - ((maxX - minX) / span) * (size - 32)) / 2;
  const py = (y: number) => size - 16 - ((y - minY) / span) * (size - 32) - ((size - 32) - ((maxY - minY) / span) * (size - 32)) / 2;
  const dots: { x: number; y: number }[] = [];
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1];
    const [x1, y1] = points[i];
    const n = Math.max(2, Math.round(Math.hypot(px(x1) - px(x0), py(y1) - py(y0)) / 7));
    for (let k = 0; k <= n; k++) dots.push({ x: px(x0 + ((x1 - x0) * k) / n), y: py(y0 + ((y1 - y0) * k) / n) });
  }
  const start = points[0];
  const end = points[points.length - 1];
  return (
    <View style={{ width: size, height: size, backgroundColor: '#F3F1FF', borderRadius: 12, alignSelf: 'center', marginTop: 8 }}>
      {dots.map((d, i) => (
        <View key={i} style={{ position: 'absolute', left: d.x - 2, top: d.y - 2, width: 4, height: 4, borderRadius: 2, backgroundColor: '#5E43F3' }} />
      ))}
      <Text style={{ position: 'absolute', left: px(start[0]) - 9, top: py(start[1]) - 11, fontSize: 16 }}>🧍</Text>
      <Text style={{ position: 'absolute', left: px(end[0]) - 9, top: py(end[1]) - 11, fontSize: 16 }}>🏁</Text>
    </View>
  );
};

const QUICK_TARGETS = ['door', 'exit', 'chair', 'stairs', 'table', 'elevator', 'toilet', 'kitchen', 'classroom'];
const HAND_ACTIONS: { key: string; label: string; color: string; meaning: string }[] = [
  { key: 'pat', label: '🤚 Test pat', color: '#1F9D6B', meaning: 'gentle right-hand pat – you have arrived' },
  { key: 'tap', label: '✋ Test tap', color: '#F08C00', meaning: 'arm test only: right shoulder goes to its calibrated MIN and back to CENTER (alerts no longer use the arm)' },
  { key: 'warn', label: '🚨 Stop warning', color: '#E5384F', meaning: 'Guider-We says “Stop! Stop! Stop!” (voice only, no arm) – emergency (vehicle or stairs in the path, or “help”)' },
];

const STATE_META: Record<string, { label: string; color: string; icon: string }> = {
  conversation: { label: 'Conversation', color: '#5E43F3', icon: '💬' },
  guiding: { label: 'Guiding', color: '#0E8BD8', icon: '🧭' },
  decision: { label: 'Decision', color: '#B04BE0', icon: '❓' },
  arrived: { label: 'Arrived', color: '#1F9D6B', icon: '🏁' },
  paused: { label: 'Paused', color: '#7A7790', icon: '⏸️' },
  help: { label: 'HELP', color: '#E5384F', icon: '🚨' },
  stopped: { label: 'Stopped', color: '#7A7790', icon: '⏹️' },
};

const directionIcon = (dir?: string, phase?: string) => {
  if (phase === 'arrived') return '✅';
  if (phase === 'searching') return '🔍';
  if (phase === 'lost') return '❔';
  switch (dir) {
    case 'left': return '⬅️';
    case 'slightly left': return '↖️';
    case 'straight': return '⬆️';
    case 'slightly right': return '↗️';
    case 'right': return '➡️';
    default: return '🧭';
  }
};

const severityColor = (sev?: string) =>
  sev === 'emergency' ? '#E5384F' : sev === 'alert' ? '#F08C00' : '#0E8BD8';

export const GuideView: React.FC<GuideViewProps> = ({
  connectionStatus,
  isRobotCalibrated,
  isGuideRunning,
  guideStatus,
  guideConfig,
  guideModelInfo,
  guideTranscript,
  guideEvents,
  onStartGuide,
  onStopGuide,
  onRefresh,
  onControl,
  onSaveConfig,
  onCalibrate,
  robotUpdate,
  guideNeedsUpdate,
  onInstallUpdate,
  onInstallModel,
  guideFrame,
  guideCameraOn,
  onCamera,
  guideRoute,
  headsetStatus,
  headsetDevices = [],
  headsetBusy,
  headsetMessage,
  onInstallHeadsetSupport,
  onHeadsetScan,
  onHeadsetConnect,
  onHeadsetSet,
  onHeadsetDisconnect,
  onHeadsetRefresh,
  onHeadsetTest,
  onHeadsetMicTest,
  onHeadsetRepair,
}) => {
  const [headsetMode, setHeadsetMode] = useState<'talk' | 'listen'>('talk');
  const [headsetMirror, setHeadsetMirror] = useState(true);
  const [headsetVolume, setHeadsetVolume] = useState<number>(80);
  useEffect(() => {
    if (typeof headsetStatus?.volume === 'number') setHeadsetVolume(headsetStatus.volume);
  }, [headsetStatus?.volume]);
  const changeVolume = (v: number) => {
    setHeadsetVolume(v);
    onHeadsetSet && onHeadsetSet({ volume: v });
  };
  const connected = connectionStatus === 'connected';
  const [targetText, setTargetText] = useState('');
  const [talkText, setTalkText] = useState('');
  const [draft, setDraft] = useState<Record<string, any>>({});
  const [showRequirements, setShowRequirements] = useState(!connected);

  useEffect(() => {
    if (guideConfig) {
      setDraft({
        target: guideConfig.target ?? '',
        camera_facing: guideConfig.camera_facing ?? 'forward',
        arrival_area: String(guideConfig.arrival_area ?? 0.2),
        center_tolerance: String(guideConfig.center_tolerance ?? 0.2),
        hazards_enabled: guideConfig.hazards_enabled ?? true,
        use_llm: guideConfig.use_llm ?? false,
        speak_interval: String(guideConfig.speak_interval ?? 4),
      });
    }
  }, [guideConfig]);

  const state: string = (guideStatus && guideStatus.state) || (isGuideRunning ? 'conversation' : 'stopped');
  const meta = STATE_META[state] || STATE_META.stopped;
  const guidance = guideStatus?.guidance;
  const hazard = guideStatus?.hazard;
  const decision = guideStatus?.decision;
  const persona: string = guideStatus?.persona || '';
  const detections: any[] = guideStatus?.detections || [];
  const detector = guideStatus?.detector || {};
  const feedback = guideStatus?.feedback || {};
  const areaPct = Math.min(100, Math.round(((guidance?.area || 0) / Math.max(0.01, Number(guideConfig?.arrival_area || 0.2))) * 100));

  const recentEvents = useMemo(
    () => guideEvents.filter((e) => !['status', 'said', 'heard', 'listening'].includes(e.event)).slice(-8).reverse(),
    [guideEvents]
  );

  const disabled = !connected;
  const sendTarget = (t: string) => {
    const target = t.trim();
    if (!target) return;
    if (!isGuideRunning) {
      onStartGuide(target); // cold start first, then the destination is sent
    } else {
      onControl('set_target', { target });
    }
    setTargetText('');
  };

  const saveSettings = () => {
    onSaveConfig({
      camera_facing: draft.camera_facing,
      arrival_area: parseFloat(draft.arrival_area) || 0.2,
      center_tolerance: parseFloat(draft.center_tolerance) || 0.2,
      hazards_enabled: !!draft.hazards_enabled,
      use_llm: !!draft.use_llm,
      speak_interval: parseFloat(draft.speak_interval) || 4,
    });
  };

  const Btn = ({ label, onPress, color = '#5E43F3', off = false, flex = false }: any) => (
    <TouchableOpacity
      style={[g.btn, { backgroundColor: color }, flex && { flex: 1 }, (off || disabled) && g.btnOff]}
      onPress={onPress}
      disabled={off || disabled}
      activeOpacity={0.85}
      accessibilityRole="button"
      accessibilityLabel={label}
    >
      <Text style={g.btnText}>{label}</Text>
    </TouchableOpacity>
  );

  const Toggle = ({ value, onChange, labels }: { value: any; onChange: (v: any) => void; labels: [any, string][] }) => (
    <View style={g.toggleRow}>
      {labels.map(([v, l]) => (
        <TouchableOpacity key={String(v)} style={[g.toggle, value === v && g.toggleOn]} onPress={() => onChange(v)}>
          <Text style={[g.toggleText, value === v && g.toggleTextOn]}>{l}</Text>
        </TouchableOpacity>
      ))}
    </View>
  );

  return (
    <ScrollView style={styles.scrollView} contentContainerStyle={styles.scrollContent} showsVerticalScrollIndicator={false}>
      {/* ---------------- Status & start/stop ---------------- */}
      <View style={styles.card}>
        <View style={[styles.cardHeaderAccent, { backgroundColor: meta.color }]} />
        <Text accessibilityRole="header" aria-level={2} style={styles.cardSectionTitle}>
          🧭 Guide Mode – camera guidance, right-hand pat & tap
        </Text>
        <View style={g.rowWrap}>
          <View style={[g.pill, { borderColor: meta.color }]}>
            <Text style={[g.pillText, { color: meta.color }]}>{meta.icon} {isGuideRunning ? meta.label : 'Not running'}</Text>
          </View>
          {!!guideStatus?.target && (
            <View style={[g.pill, { borderColor: '#0E8BD8' }]}>
              <Text style={[g.pillText, { color: '#0E8BD8' }]}>🎯 {guideStatus.target}</Text>
            </View>
          )}
          <View style={[g.pill, { borderColor: '#A3A0BA' }]}>
            <Text style={[g.pillText, { color: '#48446B' }]}>
              👁️ {detector.backend || (guideModelInfo?.present ? 'model ready' : 'markers only')}
              {guideStatus?.fps ? ` · ${guideStatus.fps} fps` : ''}
            </Text>
          </View>
          <View style={[g.pill, { borderColor: '#A3A0BA' }]}>
            <Text style={[g.pillText, { color: '#48446B' }]}>✋ right hand{feedback.hand_available === false ? ' (sim)' : ''}</Text>
          </View>
          {!!guideStatus?.stt && (
            <View style={[g.pill, { borderColor: guideStatus.stt === 'off' ? '#F08C00' : '#A3A0BA' }]}>
              <Text style={[g.pillText, { color: guideStatus.stt === 'off' ? '#B25E00' : '#48446B' }]}>
                🎤 {guideStatus.stt === 'off' ? 'not listening (type below)' : guideStatus.stt}
              </Text>
            </View>
          )}
        </View>

        {!connected && (
          <Text style={g.note}>Connect to Guider-We in the “Chat & Manual Control” tab first (Bluetooth or Wi-Fi). You can still read the requirements below.</Text>
        )}
        {connected && isRobotCalibrated === false && (
          <TouchableOpacity onPress={onCalibrate}>
            <Text style={[g.note, { color: '#E5384F' }]}>⚠️ Motors are uncalibrated – the right-hand pat/tap is locked (voice warnings still work). Tap to calibrate.</Text>
          </TouchableOpacity>
        )}
        {connected && guideModelInfo && !guideModelInfo.present && (
          <Text style={g.note}>ℹ️ No detector model on the robot yet – guide mode will use ArUco place markers only. See “Requirements” to install the vision model.</Text>
        )}

        <View style={g.row}>
          {isGuideRunning ? (
            <Btn label="⏹ STOP GUIDE MODE" color="#E5384F" onPress={onStopGuide} flex />
          ) : (
            <Btn label="▶ START GUIDE MODE" color="#1F9D6B" onPress={() => onStartGuide()} flex />
          )}
          <Btn label="↻ Refresh" color="#48446B" onPress={onRefresh} />
        </View>
      </View>

      {/* ---------------- Install / update robot code over Bluetooth ---------------- */}
      {onInstallUpdate && (
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: guideNeedsUpdate ? '#E5384F' : '#48446B' }]} />
          <Text style={styles.cardSectionTitle}>⬆️ Install Guide Mode on the robot (over Bluetooth)</Text>
          {guideNeedsUpdate && (
            <Text style={[g.note, { color: '#E5384F', fontWeight: '700' }]}>
              This robot is running older code without Guide Mode. Install the update below.
            </Text>
          )}
          <Text style={g.note}>
            Sends the new robot files from this computer to the robot through the current Bluetooth connection (the robot
            does not need internet). Files are checked before installing, the old ones are backed up, and Bluetooth settings
            are not changed. At the end the robot service restarts and Bluetooth disconnects – reconnect after ~30 seconds.
          </Text>
          {robotUpdate && (
            <View style={{ marginTop: 10 }}>
              <View style={g.barTrack}>
                <View style={[g.barFill, { width: `${robotUpdate.pct}%`, backgroundColor: robotUpdate.text.startsWith('Update failed') ? '#E5384F' : '#1F9D6B' }]} />
              </View>
              <Text style={[g.small, robotUpdate.text.startsWith('Update failed') && { color: '#E5384F' }]}>
                {robotUpdate.pct > 0 ? `${robotUpdate.pct}% · ` : ''}{robotUpdate.text}
              </Text>
            </View>
          )}
          <View style={g.row}>
            <Btn
              label={robotUpdate?.running ? 'Installing…' : '⬆️ INSTALL UPDATE OVER BLUETOOTH'}
              color="#5E43F3"
              onPress={onInstallUpdate}
              off={!!robotUpdate?.running || isGuideRunning}
              flex
            />
          </View>
          {onInstallModel && (
            <View style={g.row}>
              <Btn
                label={guideModelInfo?.present ? '🧠 Re-install vision model (~10 MB, a few minutes)' : '🧠 INSTALL VISION MODEL (~10 MB, a few minutes)'}
                color={guideModelInfo?.present ? '#48446B' : '#0E8BD8'}
                onPress={onInstallModel}
                off={!!robotUpdate?.running || isGuideRunning}
                flex
              />
            </View>
          )}
          <Text style={g.small}>
            The vision model is the indoor + outdoor detector (door, stairs, stop sign, traffic light, vehicles, people, furniture…).
            Install the code update first, then the model.
          </Text>
          {isGuideRunning && <Text style={g.small}>Stop guide mode before updating.</Text>}
        </View>
      )}

      {/* ---------------- Destination ---------------- */}
      <View style={styles.card}>
        <View style={[styles.cardHeaderAccent, { backgroundColor: '#0E8BD8' }]} />
        <Text style={styles.cardSectionTitle}>🎯 Where should Guider-We guide?</Text>
        <View style={styles.exampleRow}>
          {QUICK_TARGETS.concat((guideStatus?.places || []).filter((p: string) => !QUICK_TARGETS.includes(p))).map((t) => (
            <TouchableOpacity key={t} style={styles.exampleChip} onPress={() => sendTarget(t)} disabled={disabled}>
              <Text style={styles.exampleChipText}>{t}</Text>
            </TouchableOpacity>
          ))}
        </View>
        <View style={g.row}>
          <TextInput
            style={[styles.input, { flex: 1, marginBottom: 0 }]}
            value={targetText}
            onChangeText={setTargetText}
            placeholder="door, chair, marker 3, kitchen…"
            placeholderTextColor="#8A86A8"
            onSubmitEditing={() => sendTarget(targetText)}
          />
          <Btn label="Guide me" onPress={() => sendTarget(targetText)} />
        </View>
      </View>

      {/* ---------------- Live guidance ---------------- */}
      <View style={styles.card}>
        <View style={[styles.cardHeaderAccent, { backgroundColor: '#5E43F3' }]} />
        <Text style={styles.cardSectionTitle}>📡 Live guidance</Text>
        <View style={g.guideBox}>
          <Text style={g.arrow}>{directionIcon(guidance?.direction, guidance?.phase)}</Text>
          <View style={{ flex: 1 }}>
            <Text style={g.guideMsg}>{guidance?.message || (isGuideRunning ? 'Waiting for a destination…' : 'Guide mode is not running.')}</Text>
            <Text style={g.small}>
              {guidance?.direction ? `Direction: ${guidance.direction}` : ''}
              {guidance?.distance ? `   ·   Distance: ${guidance.distance}` : ''}
            </Text>
            <View style={g.barTrack}>
              <View style={[g.barFill, { width: `${areaPct}%`, backgroundColor: areaPct >= 100 ? '#1F9D6B' : '#0E8BD8' }]} />
            </View>
            <Text style={g.small}>Closeness to target: {areaPct}% (100% = arrived → pat)</Text>
          </View>
        </View>

        {hazard && (
          <View style={[g.hazard, { borderColor: severityColor(hazard.severity), backgroundColor: severityColor(hazard.severity) + '18' }]}>
            <Text style={[g.hazardTitle, { color: severityColor(hazard.severity) }]}>
              {hazard.severity === 'emergency' ? '🚨 EMERGENCY' : hazard.severity === 'alert' ? '⚠️ ALERT' : 'ℹ️ INFO'} · {hazard.label} ({hazard.side})
            </Text>
            <Text style={g.hazardMsg}>{hazard.message}</Text>
          </View>
        )}

        {(state === 'decision' || decision) && (
          <View style={[g.hazard, { borderColor: '#B04BE0', backgroundColor: '#B04BE018' }]}>
            <Text style={[g.hazardTitle, { color: '#B04BE0' }]}>❓ Decision needed</Text>
            <Text style={g.hazardMsg}>{decision || 'Guider-We is asking the person to decide.'}</Text>
            <View style={g.row}>
              <Btn label="✔ YES / continue" color="#1F9D6B" onPress={() => onControl('decision', { answer: 'yes' })} flex />
              <Btn label="✋ NO / wait" color="#E5384F" onPress={() => onControl('decision', { answer: 'no' })} flex />
            </View>
            <Text style={g.small}>After “no”, Guider-We asks the person to say “turn right” or “turn left” (AirPods):</Text>
            <View style={g.row}>
              <Btn label="⬅ Turn left" color="#3B7BE0" onPress={() => onControl('decision', { answer: 'left' })} flex />
              <Btn label="Turn right ➡" color="#3B7BE0" onPress={() => onControl('decision', { answer: 'right' })} flex />
            </View>
          </View>
        )}

        <View style={[g.row, { marginTop: 8 }]}>
          <Text style={[g.small, { marginTop: 0, fontWeight: '700' }]}>Voice & face:</Text>
          <Btn label={`${persona === 'f' ? '✔ ' : ''}👩 Guider-We F`} color={persona === 'f' ? '#B04BE0' : '#A3A0BA'}
            onPress={() => onControl('persona', { persona: 'f' })} flex />
          <Btn label={`${persona === 'm' ? '✔ ' : ''}👨 Guider-We M`} color={persona === 'm' ? '#0E8BD8' : '#A3A0BA'}
            onPress={() => onControl('persona', { persona: 'm' })} flex />
        </View>

        <View style={g.rowWrap}>
          <Btn label="👀 What do you see?" color="#48446B" onPress={() => onControl('describe')} off={!isGuideRunning} />
          <Btn label="⏸ Pause" color="#7A7790" onPress={() => onControl('pause')} off={!isGuideRunning} />
          <Btn label="▶ Resume" color="#0E8BD8" onPress={() => onControl('resume')} off={!isGuideRunning} />
          <Btn label="🚨 HELP" color="#E5384F" onPress={() => onControl('help')} off={!isGuideRunning} />
        </View>

        {detections.length > 0 && (
          <View style={{ marginTop: 10 }}>
            <Text style={styles.inputLabel}>Camera sees ({detections.length})</Text>
            {detections.slice(0, 8).map((d: any, i: number) => (
              <Text key={i} style={g.det}>
                {d.source === 'aruco' ? '🔳' : '▫️'} {d.label} · {Math.round((d.confidence || 0) * 100)}% ·{' '}
                {d.offset < -0.35 ? 'left' : d.offset > 0.35 ? 'right' : 'ahead'} · size {(d.area * 100).toFixed(1)}%
              </Text>
            ))}
          </View>
        )}
      </View>

      {/* ---------------- Live camera ---------------- */}
      {onCamera && (
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#0E8BD8' }]} />
          <Text style={styles.cardSectionTitle}>📷 Live camera</Text>
          <Text style={g.small}>
            What the robot's camera sees, with the detected objects boxed (about 1 picture per second, small size to keep
            Bluetooth and the battery free). Works while guide mode is running.
          </Text>
          <View style={g.row}>
            {guideCameraOn ? (
              <Btn label="⏹ Hide camera" color="#48446B" onPress={() => onCamera(false)} />
            ) : (
              <Btn label="▶ Show camera" color="#0E8BD8" onPress={() => onCamera(true)} off={!isGuideRunning} />
            )}
          </View>
          {guideCameraOn && (
            guideFrame && guideFrame.jpeg ? (
              <View style={{ marginTop: 10, alignItems: 'center' }}>
                <Image
                  source={{ uri: `data:image/jpeg;base64,${guideFrame.jpeg}` }}
                  style={{ width: '100%', maxWidth: 480, aspectRatio: guideFrame.w / Math.max(1, guideFrame.h), borderRadius: 10, backgroundColor: '#000' } as any}
                  resizeMode="contain"
                  accessibilityLabel="Robot camera view"
                />
                <Text style={g.small}>Updated {new Date(guideFrame.t * 1000).toLocaleTimeString()}</Text>
              </View>
            ) : (
              <Text style={g.small}>Waiting for the first picture…</Text>
            )
          )}
        </View>
      )}

      {/* ---------------- Route after arrival ---------------- */}
      {guideRoute && (
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#1F9D6B' }]} />
          <Text style={styles.cardSectionTitle}>🗺️ Path to the {guideRoute.target || 'destination'}</Text>
          <Text style={g.small}>
            Took {Math.round(guideRoute.seconds || 0)} s · {Math.max(0, (guideRoute.steps || []).length - 1)} step(s). The sketch is
            approximate (built from the directions given, not measured).
          </Text>
          <RouteSketch points={guideRoute.points || []} />
          {(guideRoute.steps || []).map((st: any, i: number) => (
            <Text key={i} style={g.det}>
              {i + 1}. {st.phase === 'arrived' ? '🏁' : st.direction === 'left' || st.direction === 'slightly left' ? '⬅️' : st.direction === 'right' || st.direction === 'slightly right' ? '➡️' : st.phase === 'guiding' ? '⬆️' : '🔍'}{' '}
              {st.instruction}{st.seconds ? ` · ${st.seconds}s` : ''}
            </Text>
          ))}
        </View>
      )}

      {/* ---------------- Conversation ---------------- */}
      <View style={styles.card}>
        <View style={[styles.cardHeaderAccent, { backgroundColor: '#B04BE0' }]} />
        <Text style={styles.cardSectionTitle}>💬 Conversation (robot ↔ person)</Text>
        <Text style={g.small}>The person can talk to Guider-We out loud. You can also type what they say here (useful for testing or when it is noisy).</Text>
        {guideStatus?.hearing === false && (
          <Text style={[g.note, { color: '#F08C00', fontWeight: '700' }]}>
            🎤 No microphone connected – Guider-We can't hear. Type what the person says below.
          </Text>
        )}
        <View style={g.chat}>
          {guideTranscript.length === 0 ? (
            <Text style={g.small}>No conversation yet. Try: “take me to the door”, “what do you see?”, “stop”, “help”.</Text>
          ) : (
            guideTranscript.slice(-14).map((m, i) => (
              <View key={i} style={[g.bubble, m.who === 'robot' ? g.bubbleRobot : m.who === 'person' ? g.bubblePerson : g.bubbleSys]}>
                <Text style={[g.bubbleText, m.who === 'person' && { color: '#FFFFFF' }]}>
                  {m.who === 'robot' ? '🤖 ' : m.who === 'person' ? '🧑 ' : '• '}
                  {m.text}
                </Text>
              </View>
            ))
          )}
        </View>
        <View style={g.row}>
          <TextInput
            style={[styles.input, { flex: 1, marginBottom: 0 }]}
            value={talkText}
            onChangeText={setTalkText}
            placeholder="Say something to Guider-We as the person…"
            placeholderTextColor="#8A86A8"
            onSubmitEditing={() => { if (talkText.trim()) { onControl('text', { text: talkText.trim() }); setTalkText(''); } }}
          />
          <Btn label="Send" off={!isGuideRunning || !talkText.trim()} onPress={() => { onControl('text', { text: talkText.trim() }); setTalkText(''); }} />
        </View>
        <View style={g.row}>
          <TextInput
            style={[styles.input, { flex: 1, marginBottom: 0 }]}
            value={draft._say || ''}
            onChangeText={(v) => setDraft((p) => ({ ...p, _say: v }))}
            placeholder="Make Guider-We say… (operator)"
            placeholderTextColor="#8A86A8"
          />
          <Btn label="Speak" color="#48446B" off={!isGuideRunning || !(draft._say || '').trim()} onPress={() => { onControl('say', { text: draft._say }); setDraft((p) => ({ ...p, _say: '' })); }} />
        </View>
      </View>

      {/* ---------------- AirPods / Bluetooth headset ---------------- */}
      {onHeadsetScan && (
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#B04BE0' }]} />
          <Text style={styles.cardSectionTitle}>🎧 AirPods / Bluetooth headset</Text>
          <Text style={g.small}>
            Talk to the robot and hear it through AirPods. “Talk & hear” uses the AirPods microphone and speaker (phone-call
            quality); “Hear only” gives better sound and keeps the robot's own microphone.
          </Text>
          <View style={g.rowWrap}>
            <View style={[g.pill, { borderColor: headsetStatus?.installed ? '#1F9D6B' : '#F08C00' }]}>
              <Text style={[g.pillText, { color: headsetStatus?.installed ? '#1F9D6B' : '#F08C00' }]}>
                {headsetStatus?.installed ? (headsetStatus?.running ? '✅ Support installed' : '⚠️ Installed, not running') : '⬇️ Support not installed'}
              </Text>
            </View>
            {headsetStatus?.mac && (
              <View style={[g.pill, { borderColor: headsetStatus?.connected ? '#1F9D6B' : '#A3A0BA' }]}>
                <Text style={[g.pillText, { color: headsetStatus?.connected ? '#1F9D6B' : '#48446B' }]}>
                  🎧 {headsetStatus?.name || headsetStatus?.mac} · {headsetStatus?.connected ? 'connected' : 'not connected'}
                  {headsetStatus?.enabled ? ` · ${headsetStatus?.mode === 'listen' ? 'hear only' : 'talk & hear'}` : ' · off'}
                </Text>
              </View>
            )}
          </View>
          {!headsetStatus?.installed && onInstallHeadsetSupport && (
            <>
              <Text style={g.note}>
                Step 1 (once): install AirPods support. This computer downloads the packages and sends them to the robot over
                Bluetooth – the robot does not need Wi-Fi. Keep this computer online and run the website with “npm run web”.
              </Text>
              <View style={g.row}>
                <Btn label="⬇️ INSTALL AIRPODS SUPPORT" color="#B04BE0" onPress={onInstallHeadsetSupport}
                  off={!!robotUpdate?.running || isGuideRunning} flex />
              </View>
            </>
          )}
          {headsetStatus?.installed && !headsetStatus?.running && (
            <View style={{ marginTop: 10, padding: 12, borderRadius: 12, backgroundColor: '#FFF6EC', borderWidth: 1.5, borderColor: '#FFD8B3' }}>
              <Text style={[g.small, { color: '#B25E00', fontWeight: '700', marginTop: 0 }]}>
                AirPods support is installed but not running yet. Press “Repair / start”. If that still fails, run the full setup again.
              </Text>
              <View style={g.rowWrap}>
                {onHeadsetRepair && (
                  <Btn label={headsetBusy === 'repair' ? 'Starting…' : '🔧 Repair / start AirPods support'} color="#F08C00"
                    onPress={onHeadsetRepair} off={!!headsetBusy} />
                )}
                {onInstallHeadsetSupport && (
                  <Btn label="⬇️ Run AirPods setup again" color="#B04BE0" onPress={onInstallHeadsetSupport}
                    off={!!robotUpdate?.running || isGuideRunning} />
                )}
              </View>
            </View>
          )}
          <Text style={styles.inputLabel}>Use the headset for</Text>
          <Toggle value={headsetMode} onChange={(v) => setHeadsetMode(v)}
            labels={[['talk', '🎙️ Talk & hear (mic + speaker)'], ['listen', '🔊 Hear only (better sound)']]} />
          <Text style={styles.inputLabel}>Robot speaker</Text>
          <Toggle value={headsetMirror} onChange={(v) => setHeadsetMirror(v)}
            labels={[[true, 'Also play on robot speaker'], [false, 'AirPods only']]} />
          <Text style={g.note}>
            Step 2: put the AirPods in the case, open the lid, press and hold the button on the back until the light flashes
            white, then press Scan.
          </Text>
          <View style={g.rowWrap}>
            <Btn label={headsetBusy === 'scan' ? 'Scanning…' : '🔍 Scan for AirPods'} color="#48446B" onPress={onHeadsetScan}
              off={!!headsetBusy || !headsetStatus?.installed} />
            {headsetStatus?.mac && headsetStatus?.enabled && (
              <>
                <Btn label="💾 Apply mode" color="#5E43F3"
                  onPress={() => onHeadsetSet && onHeadsetSet({ mode: headsetMode, mirror: headsetMirror })} off={!!headsetBusy} />
                <Btn label="⏏ Disconnect" color="#E5384F" onPress={onHeadsetDisconnect} off={!!headsetBusy} />
              </>
            )}
            <Btn label="↻" color="#A3A0BA" onPress={onHeadsetRefresh} />
          </View>
          {headsetStatus?.installed && (
            <View style={{ marginTop: 12, padding: 12, borderRadius: 12, backgroundColor: '#FAF6FF', borderWidth: 1.5, borderColor: '#E9D8FA' }}>
              <Text style={styles.inputLabel}>🔊 Test sound & volume</Text>
              {!(headsetStatus?.mac && (headsetStatus?.connected || headsetStatus?.enabled)) && (
                <Text style={[g.small, { color: '#B25E00', fontWeight: '700' }]}>
                  Connect your AirPods first (Scan → Connect below); then these work.
                </Text>
              )}
              {headsetStatus?.mac && (
                <View style={[g.row, { justifyContent: 'space-between' }]}>
                  <Text style={[g.small, { flex: 1, marginTop: 0, fontWeight: '700', color: headsetStatus?.enabled ? '#1F9D6B' : '#B25E00' }]}>
                    {headsetStatus?.enabled
                      ? '🎧 Robot speech is playing on the AirPods.'
                      : '🎧 AirPods sound is OFF for robot speech – turn it on to hear the robot.'}
                  </Text>
                  <Btn label={headsetStatus?.enabled ? 'Turn off' : '▶ Turn on'} color={headsetStatus?.enabled ? '#7A7790' : '#1F9D6B'}
                    onPress={() => onHeadsetSet && onHeadsetSet({ enabled: !headsetStatus?.enabled })} off={!!headsetBusy} />
                </View>
              )}
              <VolumeBar value={headsetVolume} onChange={changeVolume}
                disabled={!!headsetBusy || !headsetStatus?.mac} />
              <View style={g.row}>
                <Btn label={headsetBusy === 'test' ? 'Playing…' : '🔊 Play test sound'} color="#B04BE0"
                  onPress={onHeadsetTest} off={!!headsetBusy || !onHeadsetTest || !(headsetStatus?.mac && (headsetStatus?.connected || headsetStatus?.enabled))} flex />
                <Btn label={headsetBusy === 'mic' ? 'Recording… speak now' : '🎤 Test microphone'} color="#1F9D6B"
                  onPress={onHeadsetMicTest} off={!!headsetBusy || !onHeadsetMicTest || !(headsetStatus?.mac && (headsetStatus?.connected || headsetStatus?.enabled))} flex />
              </View>
              <Text style={g.small}>
                🎤 Test microphone records 4 s from the AirPods (🎙️ Talk & hear mode) and plays it back to you.
                Plays a short chime on the AirPods only (not the robot speaker). If you hear nothing: check the AirPods are in
                your ears, press ↻, and if it shows “not connected” press Connect again.
              </Text>
            </View>
          )}
          {headsetDevices.map((d: any) => (
            <View key={d.mac} style={[g.row, { justifyContent: 'space-between' }]}>
              <Text style={[g.det, { flex: 1 }]}>🎧 {d.name} ({d.mac}){d.connected ? ' · connected' : d.paired ? ' · paired' : ''}</Text>
              <Btn label={headsetBusy === 'connect' ? 'Connecting…' : 'Connect'} color="#1F9D6B"
                onPress={() => onHeadsetConnect && onHeadsetConnect(d.mac, headsetMode, headsetMirror)} off={!!headsetBusy} />
            </View>
          ))}
          {!!headsetMessage && <Text style={g.small}>{headsetMessage}</Text>}
          <Text style={g.small}>
            Talk & hear: start Guide Mode after connecting so it listens through the AirPods microphone. Expect a short delay
            between the robot speaker and the AirPods.
          </Text>
        </View>
      )}

      {/* ---------------- Right-hand feedback ---------------- */}
      <View style={styles.card}>
        <View style={[styles.cardHeaderAccent, { backgroundColor: '#F08C00' }]} />
        <Text style={styles.cardSectionTitle}>✋ Right-hand feedback</Text>
        <Text style={g.small}>
          No extra motors: Guider-We uses its calibrated right arm. The left arm is kept for the hello wave.
          “Pat” and “Tap” work while guide mode runs or when the robot is idle; “Stop warning” needs guide mode running.
        </Text>
        <View style={g.rowWrap}>
          {HAND_ACTIONS.map((a) => (
            <Btn key={a.key} label={a.label} color={a.color} onPress={() => onControl(a.key)}
              off={isRobotCalibrated === false && a.key !== 'warn' || (a.key === 'warn' && !isGuideRunning)} />
          ))}
        </View>
        {HAND_ACTIONS.map((a) => (
          <Text key={a.key} style={g.small}>• <Text style={{ color: a.color, fontWeight: '700' }}>{a.key}</Text>: {a.meaning}</Text>
        ))}
      </View>

      {/* ---------------- Settings ---------------- */}
      <View style={styles.card}>
        <View style={[styles.cardHeaderAccent, { backgroundColor: '#48446B' }]} />
        <Text style={styles.cardSectionTitle}>⚙️ Guide settings</Text>
        <Text style={g.note}>
          ❄️ Cold start: every time guide mode starts, all parameters are reset to their defaults. Changes you save here apply to the
          running session only{isGuideRunning ? '' : ' – start guide mode to change them'}.
        </Text>
        <Text style={styles.inputLabel}>Camera points…</Text>
        <Toggle value={draft.camera_facing} onChange={(v) => setDraft((p) => ({ ...p, camera_facing: v }))}
          labels={[['forward', 'Forward (where the person walks)'], ['user', 'At the person (mirror)']]} />
        <Text style={styles.inputLabel}>Hazard warnings (stop signs, vehicles, stairs…)</Text>
        <Toggle value={draft.hazards_enabled} onChange={(v) => setDraft((p) => ({ ...p, hazards_enabled: v }))} labels={[[true, 'On'], [false, 'Off']]} />
        <Text style={styles.inputLabel}>Free-form chat with LLM (needs Ollama/OpenAI on robot)</Text>
        <Toggle value={draft.use_llm} onChange={(v) => setDraft((p) => ({ ...p, use_llm: v }))} labels={[[false, 'Off (offline)'], [true, 'On']]} />
        <View style={g.row}>
          <View style={{ flex: 1 }}>
            <Text style={styles.inputLabel}>Arrival size (0.05–0.5)</Text>
            <TextInput style={styles.input} value={draft.arrival_area} onChangeText={(v) => setDraft((p) => ({ ...p, arrival_area: v }))} keyboardType="decimal-pad" />
          </View>
          <View style={{ flex: 1 }}>
            <Text style={styles.inputLabel}>“Straight” tolerance</Text>
            <TextInput style={styles.input} value={draft.center_tolerance} onChangeText={(v) => setDraft((p) => ({ ...p, center_tolerance: v }))} keyboardType="decimal-pad" />
          </View>
          <View style={{ flex: 1 }}>
            <Text style={styles.inputLabel}>Repeat every (s)</Text>
            <TextInput style={styles.input} value={draft.speak_interval} onChangeText={(v) => setDraft((p) => ({ ...p, speak_interval: v }))} keyboardType="decimal-pad" />
          </View>
        </View>
        <Btn label="💾 APPLY TO THIS SESSION" onPress={saveSettings} off={!isGuideRunning} />
      </View>

      {/* ---------------- Event log ---------------- */}
      {recentEvents.length > 0 && (
        <View style={styles.card}>
          <View style={[styles.cardHeaderAccent, { backgroundColor: '#A3A0BA' }]} />
          <Text style={styles.cardSectionTitle}>🗒 Recent guide events</Text>
          {recentEvents.map((e, i) => (
            <Text key={i} style={g.det}>
              {new Date((e.t || 0) * 1000).toLocaleTimeString()} · {e.event}
              {e.state ? ` → ${e.state}` : ''}{e.label ? ` · ${e.label}` : ''}{e.severity ? ` (${e.severity})` : ''}
              {e.detail ? ` · ${e.detail}` : ''}{e.answer ? ` · answer: ${e.answer}` : ''}
            </Text>
          ))}
        </View>
      )}

      {/* ---------------- Features & requirements ---------------- */}
      <View style={styles.card}>
        <View style={[styles.cardHeaderAccent, { backgroundColor: '#1F9D6B' }]} />
        <TouchableOpacity onPress={() => setShowRequirements((v) => !v)}>
          <Text style={styles.cardSectionTitle}>📋 New features & requirements {showRequirements ? '▾' : '▸'}</Text>
        </TouchableOpacity>
        {showRequirements && (
          <View>
            <Text style={g.h}>What’s new</Text>
            <Text style={g.li}>• Camera guidance: Guider-We finds the destination in the camera and says “turn left / slightly right / straight ahead / almost there”.</Text>
            <Text style={g.li}>• Pat on arrival: when the target is centred and close for a few frames, Guider-We pats the person with its arm and says “You have reached the …”.</Text>
            <Text style={g.li}>• Indoor + outdoor vision: YOLO11 (COCO: stop sign, traffic light, car, bus, bicycle, person, chair, bench, toilet…) or the fine-tuned guide model (door, stairs, elevator, exit sign, crosswalk, curb, pole, trash can…). Runs on the RK3588 NPU when an .rknn model is installed.</Text>
            <Text style={g.li}>• Exact locations: printable ArUco markers mapped to place names (kitchen = marker 1, classroom = marker 2…).</Text>
            <Text style={g.li}>• Conversation: “take me to the door”, “where is the exit”, “what do you see”, “stop”, “continue”, “help”, “goodbye”. Optional LLM small talk.</Text>
            <Text style={g.li}>• Feedback with the right hand only: a pat on arrival. Alerts and emergencies (stop sign, bike, dog, vehicle or stairs in the path) use no arm: Guider-We says “Stop! Stop! Stop!” through the speaker (the servo current made the robot shut down). At stop signs, traffic lights and crosswalks Guider-We asks “yes or no?” (answer through the AirPods or here). For a couch or stairs it does not ask: it tells you where the free gap is, or – if there is none – to go left or right.</Text>

            <Text style={g.h}>Hardware requirements</Text>
            <Text style={g.li}>• Guider-We robot (Orange Pi 5 Pro) with calibrated arm servos (pat uses right_elbow + right_shoulder by default).</Text>
            <Text style={g.li}>• USB camera facing where the person walks (or set “At the person” above).</Text>
            <Text style={g.li}>• No extra motor is needed. The right arm (right_shoulder + right_elbow) does the pat/tap; the left shoulder greets (MIN → CENTER) at start-up.</Text>
            <Text style={g.li}>• Speaker + microphone (already on the robot) for the conversation.</Text>

            <Text style={g.h}>Software requirements</Text>
            <Text style={g.li}>• Updated robot code with gigi/guide and activities/guide_mode (Bluetooth settings unchanged).</Text>
            <Text style={g.li}>• Vision model in ~/Code/gigi/Resources: guide_vision.onnx (+ .labels.json) or yolo11n.onnx; optional guide_vision.rknn for the NPU. Build with tools/train_guide_vision.py.</Text>
            <Text style={g.li}>• OpenCV with the aruco module (opencv-python ≥ 4.8) and onnxruntime (recommended).</Text>

            <Text style={g.h}>Safety</Text>
            <Text style={g.li}>• Guide mode is an assistive prototype – always test with a sighted helper nearby. It does not replace a cane, guide dog or traffic judgement.</Text>
            <Text style={g.li}>• “Stop! Stop! Stop!” is spoken immediately for emergencies, even while Guider-We is listening.</Text>
          </View>
        )}
      </View>
    </ScrollView>
  );
};

const g = StyleSheet.create({
  row: { flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 10 } as any,
  rowWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 10 } as any,
  pill: { borderWidth: 1.5, borderRadius: 20, paddingHorizontal: 10, paddingVertical: 5, backgroundColor: '#FFFFFF' },
  pillText: { fontSize: 12, fontWeight: '700' },
  note: { fontSize: 13, color: '#48446B', marginTop: 10, lineHeight: 19 },
  btn: { paddingHorizontal: 14, paddingVertical: 11, borderRadius: 12, alignItems: 'center', justifyContent: 'center' },
  btnOff: { opacity: 0.4 },
  btnText: { color: '#FFFFFF', fontWeight: '800', fontSize: 13, letterSpacing: 0.3 },
  guideBox: { flexDirection: 'row', alignItems: 'center', gap: 14, backgroundColor: '#F3F1FF', borderRadius: 14, padding: 14 } as any,
  arrow: { fontSize: 54 },
  guideMsg: { fontSize: 17, fontWeight: '700', color: '#2A2738', lineHeight: 23 },
  small: { fontSize: 12, color: '#6B6788', marginTop: 4, lineHeight: 17 },
  barTrack: { height: 8, backgroundColor: '#E2DFF0', borderRadius: 4, marginTop: 8, overflow: 'hidden' },
  barFill: { height: 8, borderRadius: 4 },
  hazard: { borderWidth: 2, borderRadius: 12, padding: 12, marginTop: 12 },
  hazardTitle: { fontWeight: '800', fontSize: 14 },
  hazardMsg: { fontSize: 15, color: '#2A2738', marginTop: 4 },
  det: { fontSize: 12, color: '#48446B', marginTop: 3, fontFamily: 'monospace' },
  chat: { backgroundColor: '#F9F8FD', borderRadius: 12, padding: 10, marginTop: 8, minHeight: 80 },
  bubble: { borderRadius: 12, paddingHorizontal: 12, paddingVertical: 8, marginVertical: 3, maxWidth: '88%' },
  bubbleRobot: { backgroundColor: '#ECE8FF', alignSelf: 'flex-start' },
  bubblePerson: { backgroundColor: '#5E43F3', alignSelf: 'flex-end' },
  bubbleSys: { backgroundColor: 'transparent', alignSelf: 'center' },
  bubbleText: { fontSize: 14, color: '#2A2738' },
  toggleRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginBottom: 8 } as any,
  toggle: { borderWidth: 1.5, borderColor: '#D5D1EA', borderRadius: 10, paddingHorizontal: 10, paddingVertical: 7, backgroundColor: '#FFFFFF' },
  toggleOn: { borderColor: '#5E43F3', backgroundColor: '#ECE8FF' },
  toggleText: { fontSize: 12, color: '#48446B', fontWeight: '600' },
  toggleTextOn: { color: '#5E43F3', fontWeight: '800' },
  h: { fontSize: 15, fontWeight: '800', color: '#2A2738', marginTop: 12, marginBottom: 4 },
  li: { fontSize: 13, color: '#48446B', lineHeight: 19, marginTop: 3 },
});
