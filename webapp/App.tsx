import React, { useState, useEffect, useRef } from 'react';
import {
  Text,
  View,
  TouchableOpacity,
  Alert,
  Platform,
  Animated,
  NativeModules,
} from 'react-native';
import {
  SafeAreaProvider,
  SafeAreaView,
} from 'react-native-safe-area-context';
import TcpSocket from 'react-native-tcp-socket';
import { AZURE_OPENAI_CONFIG } from './config.local';
import {
  sha256,
  decrypt,
  encrypt,
  getAdminPasscode,
  getTokenSalt,
} from './src/utils/crypto';
import { styles } from './src/styles/theme';
import { GuideView, GuideTranscriptEntry } from './src/components/Guide/GuideView';
import {
  LogEntry,
  ScriptItem,
  TransportMode,
  ConnectionStatus,
  IssuedToken,
  WifiStatus,
  WifiNetwork,
  BtSshStatus,
  BtShellEntry,
  MotorJointName,
  MotorCalibrationMap,
  CalibrationStatusInfo,
  ChannelScanResult,
  TelemetryDashboardData,
  TelemetryEventType,
} from './src/types';
import {
  fetchTelemetryDashboard,
  formatGroupDisplayName,
  getConfiguredTelemetryEndpoint,
  getLocalTelemetryDashboard,
  normalizeGroupId,
  setLocalTelemetryEndpoint,
  trackGroupEvent,
} from './src/utils/telemetry';
import { STRATEGY_CATALOG_STR } from './src/constants/strategies';
import { getActivityMetadata } from './src/constants/activities';
// Modular View Components
import { LockScreen } from './src/components/Auth/LockScreen';
import { ConsoleView } from './src/components/Console/ConsoleView';
import { ActivitiesView } from './src/components/Activities/ActivitiesView';
import {
  MotorCalibrationView,
  DEFAULT_MOTOR_CALIBRATION_MAP,
} from './src/components/Calibration/MotorCalibrationView';
import { PlannerView } from './src/components/Planner/PlannerView';
import { InteractionView } from './src/components/Interaction/InteractionView';
import { ManagerView } from './src/components/Manager/ManagerView';

// Conditional import for Bluetooth Classic (Mobile native only)
let RNBluetoothClassic: any = null;
try {
  RNBluetoothClassic = require('react-native-bluetooth-classic').default;
} catch {
  // Bluetooth classic library not linked natively or running on web
}

const PermissionsAndroid = Platform.OS === 'android' ? require('react-native').PermissionsAndroid : null;

export default function App() {
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [passcode, setPasscode] = useState('');
  const [authError, setAuthError] = useState('');
  const [decryptedApiKey, setDecryptedApiKey] = useState('');
  const [userRole, setUserRole] = useState<'admin' | 'user' | null>(null);
  const [loggedInUser, setLoggedInUser] = useState('');
  const [loggedInGroupId, setLoggedInGroupId] = useState('');
  const loginTrackedRef = useRef<string | null>(null);

  const recordLoginOnce = (groupId: string, displayName: string, detail: string) => {
    if (loginTrackedRef.current === groupId) return;
    loginTrackedRef.current = groupId;
    void trackGroupEvent({
      groupId,
      displayName,
      event: 'login',
      detail,
      configEndpoint: (AZURE_OPENAI_CONFIG as any).telemetryEndpoint,
    });
  };

  const handleLogout = () => {
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.removeItem('gigi_passcode');
      }
    } catch {}
    loginTrackedRef.current = null;
    setIsAuthenticated(false);
    setPasscode('');
    setDecryptedApiKey('');
    setUserRole(null);
    setLoggedInUser('');
    setLoggedInGroupId('');
  };

  const authenticateWithKey = (key: string, authMethod: string = 'Passcode') => {
    setAuthError('');
    const trimmed = key.trim();
    const currentAdminPasscode = getAdminPasscode();
    const currentSalt = getTokenSalt();

    // 1. Admin login via master passcode
    if (trimmed === currentAdminPasscode) {
      let adminKey = '';
      try {
        if (typeof localStorage !== 'undefined') {
          adminKey = localStorage.getItem('gigi_admin_api_key') || '';
        }
      } catch {}
      if (!adminKey) {
        try {
          adminKey = decrypt((AZURE_OPENAI_CONFIG as any).encryptedApiKey, currentAdminPasscode);
        } catch {}
      }

      setDecryptedApiKey(adminKey);
      setUserRole('admin');
      setLoggedInUser('Admin');
      setLoggedInGroupId('admin');
      setIsAuthenticated(true);
      recordLoginOnce('admin', 'Admin', authMethod);
      try {
        if (typeof localStorage !== 'undefined') {
          localStorage.setItem('gigi_passcode', currentAdminPasscode);
        }
      } catch {}
      return;
    }

    // 2. Token-based login for users (encrypted hex or Mrs_Smith|2026-12-31|signature)
    let decryptedToken = trimmed;
    if (!trimmed.includes('|') && trimmed !== currentAdminPasscode) {
      try {
        decryptedToken = decrypt(trimmed, currentSalt);
      } catch {}
    }
    const parts = decryptedToken.split('|');

    // Get current blacklist
    let curBlacklist: string[] = [];
    try {
      if (typeof localStorage !== 'undefined') {
        const stored = localStorage.getItem('gigi_blacklist');
        if (stored) {
          curBlacklist = JSON.parse(stored);
        }
      }
    } catch {}

    if (parts.length === 4) {
      const [username, expiration, apiKey, signature] = parts;
      const expectedSig = sha256(username + '|' + expiration + '|' + apiKey + '|' + currentSalt).substring(0, 16);
      if (signature === expectedSig) {
        const expDate = new Date(expiration);
        const now = new Date();
        if (isNaN(expDate.getTime()) || expDate < now) {
          setAuthError('Access Denied: This token has expired.');
          return;
        }
        if (curBlacklist.includes(username.toLowerCase())) {
          setAuthError('Access Denied: This account has been revoked.');
          return;
        }
        const gid = normalizeGroupId(username);
        const dispName = formatGroupDisplayName(username);
        setDecryptedApiKey(apiKey);
        setUserRole('user');
        setLoggedInUser(dispName);
        setLoggedInGroupId(gid);
        setIsAuthenticated(true);
        recordLoginOnce(gid, dispName, authMethod);
        try {
          if (typeof localStorage !== 'undefined') {
            localStorage.setItem('gigi_passcode', trimmed);
          }
        } catch {}
        return;
      } else {
        setAuthError('Access Denied: Invalid Token Signature.');
        return;
      }
    } else if (parts.length === 3) {
      const [username, expiration, signature] = parts;
      const expectedSig = sha256(username + '|' + expiration + '|' + currentSalt);
      if (signature === expectedSig) {
        const expDate = new Date(expiration);
        const now = new Date();
        if (isNaN(expDate.getTime()) || expDate < now) {
          setAuthError('Access Denied: This token has expired.');
          return;
        }
        if (curBlacklist.includes(username.toLowerCase())) {
          setAuthError('Access Denied: This account has been revoked.');
          return;
        }
        try {
          const derivedKey = decrypt((AZURE_OPENAI_CONFIG as any).encryptedApiKey, currentAdminPasscode);
          const gid = normalizeGroupId(username);
          const dispName = formatGroupDisplayName(username);
          setDecryptedApiKey(derivedKey);
          setUserRole('user');
          setLoggedInUser(dispName);
          setLoggedInGroupId(gid);
          setIsAuthenticated(true);
          recordLoginOnce(gid, dispName, authMethod);
          try {
            if (typeof localStorage !== 'undefined') {
              localStorage.setItem('gigi_passcode', trimmed);
            }
          } catch {}
          return;
        } catch {
          setAuthError('System Error: Decryption failed.');
          return;
        }
      } else {
        setAuthError('Access Denied: Invalid Token Signature.');
        return;
      }
    }

    setAuthError('Access Denied: Invalid Passcode or Token.');
  };

  const handleAuthenticate = () => {
    authenticateWithKey(passcode, 'Code Unlock');
  };

  useEffect(() => {
    // Check if key query parameter is present in URL (Web)
    try {
      if (typeof window !== 'undefined') {
        const urlParams = new URLSearchParams(window.location.search);
        const keyParam = urlParams.get('key');
        if (keyParam) {
          const cleanUrl = window.location.origin + window.location.pathname;
          window.history.replaceState({}, document.title, cleanUrl);
          authenticateWithKey(keyParam, 'QR / Link Unlock');
          return;
        }
      }
    } catch {}

    // Auto-login from localStorage check:
    try {
      if (typeof localStorage !== 'undefined') {
        const savedPasscode = localStorage.getItem('gigi_passcode');
        if (savedPasscode) {
          const trimmed = savedPasscode.trim();
          const currentAdmin = getAdminPasscode();
          if (trimmed === currentAdmin) {
            let adminKey = localStorage.getItem('gigi_admin_api_key') || '';
            if (!adminKey) {
              try {
                adminKey = decrypt((AZURE_OPENAI_CONFIG as any).encryptedApiKey, currentAdmin);
              } catch {}
            }
            setDecryptedApiKey(adminKey);
            setUserRole('admin');
            setLoggedInUser('Admin');
            setLoggedInGroupId('admin');
            setIsAuthenticated(true);
            recordLoginOnce('admin', 'Admin', 'Saved Session');
          } else {
            authenticateWithKey(trimmed, 'Saved Session');
          }
        }
      }
    } catch {}
  }, []);

  if (!isAuthenticated) {
    return (
      <LockScreen
        passcode={passcode}
        setPasscode={setPasscode}
        authError={authError}
        handleAuthenticate={handleAuthenticate}
      />
    );
  }

  return (
    <SafeAreaProvider>
      <SafeAreaView style={styles.safeArea}>
        <AppContent
          decryptedApiKey={decryptedApiKey}
          setDecryptedApiKey={setDecryptedApiKey}
          isAuthenticated={isAuthenticated}
          userRole={userRole}
          loggedInUser={loggedInUser}
          loggedInGroupId={loggedInGroupId}
          handleLogout={handleLogout}
        />
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

interface AppContentProps {
  decryptedApiKey: string;
  setDecryptedApiKey: (key: string) => void;
  isAuthenticated: boolean;
  userRole: 'admin' | 'user' | null;
  loggedInUser: string;
  loggedInGroupId: string;
  handleLogout: () => void;
}

function AppContent({
  decryptedApiKey,
  setDecryptedApiKey,
  isAuthenticated,
  userRole,
  loggedInUser,
  loggedInGroupId,
  handleLogout,
}: AppContentProps) {
  // Tab Navigation State
  const [activeTab, setActiveTab] = useState<'console' | 'activities' | 'calibration' | 'planner' | 'interaction' | 'guide' | 'manager'>('console');
  const isMobileBrowser =
    Platform.OS === 'web' &&
    typeof navigator !== 'undefined' &&
    /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);

  // Manager Panel States
  const [newUserName, setNewUserName] = useState('');
  const [newUserExpiration, setNewUserExpiration] = useState('2026-12-31');
  const [generatedToken, setGeneratedToken] = useState('');
  const [blacklist, setBlacklist] = useState<string[]>([]);
  const [issuedTokens, setIssuedTokens] = useState<IssuedToken[]>([]);
  const [adminApiKey, setAdminApiKey] = useState('');
  const [activeQrUser, setActiveQrUser] = useState<string | null>(null);

  // Live Group Telemetry States
  const initialEndpointInfo = getConfiguredTelemetryEndpoint(
    (AZURE_OPENAI_CONFIG as any).telemetryEndpoint
  );
  const [telemetryEndpoint, setTelemetryEndpoint] = useState<string>(initialEndpointInfo.url);
  const [telemetryEndpointSource, setTelemetryEndpointSource] = useState<
    'local_override' | 'bundle_config' | 'env' | 'none'
  >(initialEndpointInfo.source);
  const [telemetryDashboard, setTelemetryDashboard] = useState<TelemetryDashboardData | null>(() =>
    getLocalTelemetryDashboard()
  );
  const [isSyncingTelemetry, setIsSyncingTelemetry] = useState(false);
  const [telemetryError, setTelemetryError] = useState<string | null>(null);
  const [isAutoRefreshTelemetry, setIsAutoRefreshTelemetry] = useState(true);
  const connectedBtNameRef = useRef<string | null>(null);

  const incrementLocalTokenGenerationCount = (groupId: string) => {
    const normalized = normalizeGroupId(groupId);
    setIssuedTokens((prev) => {
      let matched = false;
      const updated = prev.map((t) => {
        if (normalizeGroupId(t.username) === normalized) {
          matched = true;
          return { ...t, generationCount: (t.generationCount || 0) + 1 };
        }
        return t;
      });
      if (matched) {
        try {
          if (typeof localStorage !== 'undefined') {
            localStorage.setItem('gigi_issued_tokens', JSON.stringify(updated));
          }
        } catch {}
      }
      return matched ? updated : prev;
    });
  };

  const emitUsageEvent = (
    event: TelemetryEventType,
    detail: string,
    explicitRobot?: string | null
  ) => {
    const gid = loggedInGroupId || normalizeGroupId(loggedInUser || 'unknown_group');
    if (
      event === 'generate_plan' ||
      event === 'generate_image' ||
      event === 'generate_interaction'
    ) {
      incrementLocalTokenGenerationCount(gid);
    }
    void trackGroupEvent({
      groupId: gid,
      displayName: loggedInUser || formatGroupDisplayName(gid),
      event,
      detail,
      robot: explicitRobot ?? connectedBtNameRef.current,
      configEndpoint: (AZURE_OPENAI_CONFIG as any).telemetryEndpoint,
    }).then(() => {
      // If running in local-only mode, refresh in-memory dashboard snapshot immediately
      const epInfo = getConfiguredTelemetryEndpoint((AZURE_OPENAI_CONFIG as any).telemetryEndpoint);
      if (!epInfo.url) {
        setTelemetryDashboard(getLocalTelemetryDashboard());
      }
    });
  };

  const refreshTelemetry = async () => {
    const epInfo = getConfiguredTelemetryEndpoint((AZURE_OPENAI_CONFIG as any).telemetryEndpoint);
    setTelemetryEndpoint(epInfo.url);
    setTelemetryEndpointSource(epInfo.source);

    if (!epInfo.url) {
      setTelemetryError(null);
      setTelemetryDashboard(getLocalTelemetryDashboard());
      return;
    }

    setIsSyncingTelemetry(true);
    try {
      const dash = await fetchTelemetryDashboard({
        configEndpoint: (AZURE_OPENAI_CONFIG as any).telemetryEndpoint,
      });
      setTelemetryDashboard(dash);
      setTelemetryError(null);
    } catch (err: any) {
      setTelemetryError(err?.message || 'Unable to reach live telemetry endpoint.');
    } finally {
      setIsSyncingTelemetry(false);
    }
  };

  const handleSaveTelemetryEndpoint = (url: string) => {
    setLocalTelemetryEndpoint(url);
    const epInfo = getConfiguredTelemetryEndpoint((AZURE_OPENAI_CONFIG as any).telemetryEndpoint);
    setTelemetryEndpoint(epInfo.url);
    setTelemetryEndpointSource(epInfo.source);
    setTimeout(() => {
      void refreshTelemetry();
    }, 50);
  };

  useEffect(() => {
    if (userRole !== 'admin' || activeTab !== 'manager') {
      return;
    }
    let cancelled = false;
    const runSync = async () => {
      if (cancelled) return;
      await refreshTelemetry();
    };
    void runSync();

    if (!isAutoRefreshTelemetry) {
      return () => {
        cancelled = true;
      };
    }

    const intervalId = setInterval(() => {
      void runSync();
    }, 15000);

    return () => {
      cancelled = true;
      clearInterval(intervalId);
    };
  }, [userRole, activeTab, isAutoRefreshTelemetry]);

  const handleSaveAdminApiKey = (key: string) => {
    setAdminApiKey(key);
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('gigi_admin_api_key', key);
      }
    } catch {}
  };

  useEffect(() => {
    try {
      if (typeof localStorage !== 'undefined') {
        const storedBlacklist = localStorage.getItem('gigi_blacklist');
        if (storedBlacklist) {
          setBlacklist(JSON.parse(storedBlacklist));
        }
        const storedTokens = localStorage.getItem('gigi_issued_tokens');
        if (storedTokens) {
          setIssuedTokens(JSON.parse(storedTokens));
        }
        const savedKey = localStorage.getItem('gigi_admin_api_key');
        if (savedKey) {
          setAdminApiKey(savedKey);
        } else {
          try {
            const configKey = decrypt((AZURE_OPENAI_CONFIG as any).encryptedApiKey, getAdminPasscode());
            if (configKey) {
              setAdminApiKey(configKey);
              localStorage.setItem('gigi_admin_api_key', configKey);
            }
          } catch {}
        }
      }
    } catch {}
  }, []);

  const generateUserToken = () => {
    const name = newUserName.trim().toLowerCase().replace(/\s+/g, '_');
    if (!name) {
      Alert.alert('Error', 'Please enter a user name or identifier.');
      return;
    }

    let apiKeyToEmbed = adminApiKey;
    if (!apiKeyToEmbed) {
      try {
        if (typeof localStorage !== 'undefined') {
          apiKeyToEmbed = localStorage.getItem('gigi_admin_api_key') || '';
        }
      } catch {}
    }
    if (!apiKeyToEmbed) {
      try {
        apiKeyToEmbed = decrypt((AZURE_OPENAI_CONFIG as any).encryptedApiKey, getAdminPasscode());
      } catch {}
    }

    if (!apiKeyToEmbed) {
      Alert.alert('Error', 'Azure OpenAI API Key is missing. Please save the API Key in the settings below first.');
      return;
    }

    const currentSalt = getTokenSalt();
    const signature = sha256(name + '|' + newUserExpiration + '|' + apiKeyToEmbed + '|' + currentSalt).substring(0, 16);
    const rawToken = `${name}|${newUserExpiration}|${apiKeyToEmbed}|${signature}`;
    const token = encrypt(rawToken, currentSalt);
    setGeneratedToken(token);
    addLog(`Access token generated for ${name} (expires: ${newUserExpiration})`, 'success');
    try {
      if (typeof localStorage !== 'undefined') {
        const stored = localStorage.getItem('gigi_issued_tokens');
        let currentTokens: IssuedToken[] = [];
        if (stored) {
          currentTokens = JSON.parse(stored);
        }
        currentTokens = currentTokens.filter((t) => t.username !== name);
        const newObj: IssuedToken = {
          username: name,
          token: token,
          expiration: newUserExpiration,
          generationCount: 0,
          createdAt: new Date().toISOString().split('T')[0],
        };
        const updated = [newObj, ...currentTokens];
        localStorage.setItem('gigi_issued_tokens', JSON.stringify(updated));
        setIssuedTokens(updated);
      }
    } catch {}
  };

  const handleToggleBlacklist = (user: string) => {
    const lowerUser = user.toLowerCase();
    let updated: string[];
    if (blacklist.includes(lowerUser)) {
      updated = blacklist.filter((u) => u !== lowerUser);
      addLog(`Restored access for user: ${user}`, 'info');
    } else {
      updated = [...blacklist, lowerUser];
      addLog(`Revoked access for user: ${user}`, 'error');
    }
    setBlacklist(updated);
    try {
      localStorage.setItem('gigi_blacklist', JSON.stringify(updated));
    } catch {}
  };

  const copyToClipboard = (text: string, successMessage: string = 'Token copied to clipboard.') => {
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      navigator.clipboard
        .writeText(text)
        .then(() => {
          Alert.alert('Copied', successMessage);
        })
        .catch(() => {
          Alert.alert('Copy Failed', 'Please select and copy manually.');
        });
      return;
    }
    Alert.alert('Copied', successMessage);
  };

  const exportBackup = () => {
    try {
      const backupData = {
        issuedTokens,
        blacklist,
        adminApiKey,
        telemetryEndpoint,
        exportDate: new Date().toISOString(),
      };
      const jsonString = `data:text/json;charset=utf-8,${encodeURIComponent(
        JSON.stringify(backupData, null, 2)
      )}`;
      const downloadAnchor = document.createElement('a');
      downloadAnchor.setAttribute('href', jsonString);
      downloadAnchor.setAttribute('download', 'gigi_tokens_backup.json');
      document.body.appendChild(downloadAnchor);
      downloadAnchor.click();
      downloadAnchor.remove();
      addLog('Backup file downloaded successfully', 'success');
    } catch (e: any) {
      Alert.alert('Export Failed', e.message);
    }
  };

  const importBackup = () => {
    if (Platform.OS !== 'web') {
      Alert.alert('Not Supported', 'Backup import is only supported on the web manager panel.');
      return;
    }
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json';
    input.onchange = (e: any) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (event: any) => {
        try {
          const backupData = JSON.parse(event.target.result);
          if (backupData.issuedTokens && Array.isArray(backupData.issuedTokens)) {
            setIssuedTokens(backupData.issuedTokens);
            localStorage.setItem('gigi_issued_tokens', JSON.stringify(backupData.issuedTokens));
          }
          if (backupData.blacklist && Array.isArray(backupData.blacklist)) {
            setBlacklist(backupData.blacklist);
            localStorage.setItem('gigi_blacklist', JSON.stringify(backupData.blacklist));
          }
          if (backupData.adminApiKey) {
            setAdminApiKey(backupData.adminApiKey);
            localStorage.setItem('gigi_admin_api_key', backupData.adminApiKey);
          }
          if (typeof backupData.telemetryEndpoint === 'string' && backupData.telemetryEndpoint.trim()) {
            handleSaveTelemetryEndpoint(backupData.telemetryEndpoint.trim());
          }
          Alert.alert('Import Success', 'Tokens list and configurations restored successfully!');
          addLog('Tokens database restored from backup file', 'success');
        } catch (err: any) {
          Alert.alert('Import Failed', 'Invalid backup file format: ' + err.message);
        }
      };
      reader.readAsText(file);
    };
    input.click();
  };

  // Planner States
  const [activityPrompt, setActivityPrompt] = useState('');
  const [isGeneratingPlan, setIsGeneratingPlan] = useState(false);
  const [currentPlan, setCurrentPlan] = useState<any>(null);
  const [generatingImages, setGeneratingImages] = useState<{ [key: string]: boolean }>({});
  const [selectedImageSize, setSelectedImageSize] = useState<'1024x1024' | '512x512' | '256x256'>('1024x1024');
  const [isGeneratingAll, setIsGeneratingAll] = useState(false);
  const [isSavingPlan, setIsSavingPlan] = useState(false);
  const [plannedFolder, setPlannedFolder] = useState<string | null>(null);
  const imageBase64Cache = useRef<{ [filename: string]: string }>({});

  // Interaction Designer States
  const [interactionPrompt, setInteractionPrompt] = useState('');
  const [isGeneratingInteraction, setIsGeneratingInteraction] = useState(false);
  const [currentInteraction, setCurrentInteraction] = useState<any>(null);
  const [isSavingInteraction, setIsSavingInteraction] = useState(false);
  const [plannedInteractionFolder, setPlannedInteractionFolder] = useState<string | null>(null);

  // Connection & Robot States
  const [connectionMode] = useState<TransportMode>(Platform.OS === 'web' ? 'serial' : 'bluetooth');
  const [tcpHost] = useState('10.0.0.223');
  const [tcpPort] = useState('8888');
  const [wsPort] = useState('8889');
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('disconnected');
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [scripts, setScripts] = useState<ScriptItem[]>([]);
  const [selectedScript, setSelectedScript] = useState<string | null>(null);
  const [customScript] = useState('');
  const [isRunning, setIsRunning] = useState(false);
  const [runningScriptInfo, setRunningScriptInfo] = useState<any>(null);

  // Guide Mode (camera guidance) state
  const [guideStatus, setGuideStatus] = useState<any>(null);
  const [guideConfig, setGuideConfig] = useState<any>(null);
  const [guideModelInfo, setGuideModelInfo] = useState<{ model: string | null; present: boolean } | null>(null);
  const [guideTranscript, setGuideTranscript] = useState<GuideTranscriptEntry[]>([]);
  const [guideEvents, setGuideEvents] = useState<any[]>([]);
  // Destination chosen before guide mode was running; sent once it has (cold) started.
  const pendingGuideTargetRef = useRef<string | null>(null);
  // Robot code update over Bluetooth (uses the robot's existing bt_shell).
  const [robotUpdate, setRobotUpdate] = useState<{ running: boolean; pct: number; text: string } | null>(null);
  const [guideNeedsUpdate, setGuideNeedsUpdate] = useState(false);
  // Live camera view, route summary, and Bluetooth headset (AirPods).
  const [guideFrame, setGuideFrame] = useState<{ jpeg: string; w: number; h: number; t: number } | null>(null);
  const [guideCameraOn, setGuideCameraOn] = useState(false);
  const [guideRoute, setGuideRoute] = useState<any>(null);
  const [headsetStatus, setHeadsetStatus] = useState<any>(null);
  const [headsetDevices, setHeadsetDevices] = useState<any[]>([]);
  const [headsetBusy, setHeadsetBusy] = useState<string | null>(null);
  const [headsetMessage, setHeadsetMessage] = useState<string>('');
  const shellWaiterRef = useRef<{ cmd: string; resolve: (r: any) => void; timer: any } | null>(null);
  const [isLoadingScripts, setIsLoadingScripts] = useState(false);
  const [isRobotCalibrated, setIsRobotCalibrated] = useState<boolean | null>(null);
  const [selectedCategory, setSelectedCategory] = useState<'all' | 'core' | 'plan' | 'custom'>('all');
  const [subCategoryFilter, setSubCategoryFilter] = useState<string>('all');
  const [btDevices, setBtDevices] = useState<any[]>([]);
  const [selectedBtDevice, setSelectedBtDevice] = useState<any>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [logFilter, setLogFilter] = useState<'all' | 'info' | 'output' | 'error'>('all');
  const [wifiStatus, setWifiStatus] = useState<WifiStatus | null>(null);
  const [wifiNetworks, setWifiNetworks] = useState<WifiNetwork[]>([]);
  const [isScanningWifi, setIsScanningWifi] = useState(false);
  const [isConnectingWifi, setIsConnectingWifi] = useState(false);
  const [isAmbientAlive, setIsAmbientAlive] = useState(false);
  const [connectedBtName, setConnectedBtName] = useState<string | null>(null);
  const [btSshStatus, setBtSshStatus] = useState<BtSshStatus | null>(null);
  const [isTogglingHotspot, setIsTogglingHotspot] = useState(false);
  const [isTogglingBtSsh, setIsTogglingBtSsh] = useState(false);
  const [btShellEntries, setBtShellEntries] = useState<BtShellEntry[]>([]);
  const [btShellPrompt, setBtShellPrompt] = useState<string>('');
  const [isBtShellRunning, setIsBtShellRunning] = useState<boolean>(false);
  const [btReloadNeeded, setBtReloadNeeded] = useState<boolean>(false);
  const [isRestartingRobotBt, setIsRestartingRobotBt] = useState<boolean>(false);

  // Interactive Motor Calibration Studio States
  const [motorCalibration, setMotorCalibration] = useState<MotorCalibrationMap>(
    DEFAULT_MOTOR_CALIBRATION_MAP
  );
  const [calibrationStatusInfo, setCalibrationStatusInfo] =
    useState<CalibrationStatusInfo | null>(null);
  const [isSavingCalibration, setIsSavingCalibration] = useState<boolean>(false);
  const [isTestingGesture, setIsTestingGesture] = useState<boolean>(false);
  const [activeGestureName, setActiveGestureName] = useState<string | null>(null);
  const [isScanningChannels, setIsScanningChannels] = useState<boolean>(false);
  const [scanProgressChannel, setScanProgressChannel] = useState<number | null>(null);
  const [channelScanResult, setChannelScanResult] = useState<ChannelScanResult | null>(null);

  const activeConnection = useRef<{ send: (data: string) => Promise<void>; disconnect: () => void | Promise<void> } | null>(null);
  const pendingDisconnectRef = useRef<Promise<void> | null>(null);
  const connectionAttemptIdRef = useRef<number>(0);
  const dataBuffer = useRef<string>('');
  const handshakeTimeoutRef = useRef<any>(null);
  const fallbackQueryRef = useRef<any>(null);
  const btRepairPatchTimerRef = useRef<any>(null);
  const btRepairPatchTimeoutRef = useRef<any>(null);
  const btRepairPatchAttemptedRef = useRef<boolean>(false);
  const btRepairPatchInFlightRef = useRef<boolean>(false);
  const btRepairPatchActiveRef = useRef<boolean>(false);
  const btRepairPatchOutputRef = useRef<string>('');
  const btSshEnabledRef = useRef<boolean>(false);
  const userDesiredBtSshRef = useRef<boolean>(false);
  const btRepairNeedSshEnableRef = useRef<boolean>(false);
  const btRepairNeedSshRestoreOffRef = useRef<boolean>(false);
  const btReloadCommandInFlightRef = useRef<boolean>(false);
  const btSubscription = useRef<any>(null);
  const logsScrollViewRef = useRef<any>(null);
  const pulseAnim = useRef(new Animated.Value(0.4)).current;

  useEffect(() => {
    const releaseActiveLink = () => {
      if (activeConnection.current) {
        const conn = activeConnection.current;
        activeConnection.current = null;
        try {
          void conn.disconnect();
        } catch {}
      }
    };
    const win = (globalThis as any).window;
    if (win && typeof win.addEventListener === 'function') {
      win.addEventListener('pagehide', releaseActiveLink);
      win.addEventListener('beforeunload', releaseActiveLink);
    }
    return () => {
      if (win && typeof win.removeEventListener === 'function') {
        win.removeEventListener('pagehide', releaseActiveLink);
        win.removeEventListener('beforeunload', releaseActiveLink);
      }
      releaseActiveLink();
    };
  }, []);

  useEffect(() => {
    Animated.loop(
      Animated.sequence([
        Animated.timing(pulseAnim, {
          toValue: 1,
          duration: 1000,
          useNativeDriver: true,
        }),
        Animated.timing(pulseAnim, {
          toValue: 0.4,
          duration: 1000,
          useNativeDriver: true,
        }),
      ])
    ).start();
  }, [pulseAnim]);

  const addLog = (text: string, type: LogEntry['type'] = 'info') => {
    const newEntry: LogEntry = {
      id: Math.random().toString(),
      timestamp: new Date().toLocaleTimeString(),
      text,
      type,
    };
    setLogs((prev) => [...prev, newEntry]);
  };

  const handleClearLogs = () => {
    setLogs([]);
  };

  const filteredLogs = logs.filter((log) => {
    if (logFilter === 'all') return true;
    if (logFilter === 'info') return log.type === 'info' || log.type === 'success';
    if (logFilter === 'output') return log.type === 'raw' || log.type === 'output';
    if (logFilter === 'error') return log.type === 'error';
    return true;
  });

  const sortedBtDevices = [...btDevices].sort((a, b) => {
    const nameA = (a.name || '').toLowerCase();
    const nameB = (b.name || '').toLowerCase();
    const keywords = ['gigi', 'orangepi', 'opi', 'robot'];
    const matchesA = keywords.some((kw) => nameA.includes(kw));
    const matchesB = keywords.some((kw) => nameB.includes(kw));
    if (matchesA && !matchesB) return -1;
    if (!matchesA && matchesB) return 1;
    return nameA.localeCompare(nameB);
  });

  const sendSilentJsonCommand = async (obj: any) => {
    if (!activeConnection.current) return;
    try {
      await activeConnection.current.send(JSON.stringify(obj) + '\n');
    } catch {}
  };

  const dispatchBtRepairShellPatch = (scheduledAttemptId: number) => {
    if (!activeConnection.current || connectionAttemptIdRef.current !== scheduledAttemptId) return;
    const btRepairPyScript = [
      'from pathlib import Path',
      'import glob, os, re, subprocess, sys',
      'try:',
      '  ch = False',
      '  mic_ch = False',
      '  reload_marker = Path("/run/gigi_bt_jw_unreloaded")',
      '  ok = 0',
      '  h = Path("/home/orangepi/Code/gigi/Setup/start_bluetooth_hub.sh")',
      '  if h.exists():',
      '    s = h.read_text(encoding="utf-8")',
      '    if not re.search(r"^(?!\\s*#)[^\\n]*JustWorksRepairing\\s*=\\s*always\\b", s, re.M):',
      '      if re.search(r"^(?!\\s*#)([^\\n]*)JustWorksRepairing\\s*=\\s*\\w+", s, re.M):',
      '        s = re.sub(r"^(?!\\s*#)([^\\n]*)JustWorksRepairing\\s*=\\s*\\w+", r"\\1JustWorksRepairing = always", s, count=1, flags=re.M)',
      '      elif "Name = %s\\\\n[Policy]" in s:',
      '        s = s.replace("Name = %s\\\\n[Policy]", "Name = %s\\\\nJustWorksRepairing = always\\\\n[Policy]", 1)',
      '      elif "Name = %s\\n[Policy]" in s:',
      '        s = s.replace("Name = %s\\n[Policy]", "Name = %s\\nJustWorksRepairing = always\\n[Policy]", 1)',
      '      else:',
      '        raise RuntimeError("start_bluetooth_hub.sh main.conf template not found")',
      '      h.write_text(s, encoding="utf-8")',
      '      ch = True',
      '    if "USB_MIC_CARD" not in s:',
      '      mic_block = (',
      '        "\\n# Configure USB microphone capture gain (e.g., USB PnP Sound Device defaults to 0%)\\n"',
      '        "for USB_MIC_CARD in $(arecord -l 2>/dev/null | awk \'/^card [0-9]+:.*[Uu][Ss][Bb]/{gsub(\\\":\\\",\\\"\\\",$2); print $2}\' | sort -u); do\\n"',
      '        "  amixer -c \\"$USB_MIC_CARD\\" sset Mic 75% cap >/dev/null 2>&1 || amixer -c \\"$USB_MIC_CARD\\" sset Capture 75% cap >/dev/null 2>&1 || true\\n"',
      '        "  amixer -c \\"$USB_MIC_CARD\\" sset \'Auto Gain Control\' on >/dev/null 2>&1 || true\\n"',
      '        "done\\n"',
      '      )',
      '      anchor = "amixer -c 2 set \'Output 2\' 100% >/dev/null 2>&1 || true"',
      '      if anchor in s:',
      '        s = s.replace(anchor, anchor + "\\n" + mic_block, 1)',
      '      elif "DISPLAY_AUDIO_HW=" in s:',
      '        s = s.replace("DISPLAY_AUDIO_HW=", mic_block + "\\nDISPLAY_AUDIO_HW=", 1)',
      '      else:',
      '        s = s.rstrip() + "\\n" + mic_block',
      '      h.write_text(s, encoding="utf-8")',
      '      mic_ch = True',
      '      ch = True',
      '    ok += 1',
      '  m = Path("/etc/bluetooth/main.conf")',
      '  if m.exists():',
      '    c = m.read_text(encoding="utf-8")',
      '    if not re.search(r"^\\s*JustWorksRepairing\\s*=\\s*always\\b", c, re.M):',
      '      if re.search(r"^\\s*#?\\s*JustWorksRepairing\\s*=.*$", c, re.M):',
      '        c = re.sub(r"^\\s*#?\\s*JustWorksRepairing\\s*=.*$", "JustWorksRepairing = always", c, count=1, flags=re.M)',
      '      elif re.search(r"^\\s*\\[General\\]\\s*$", c, re.M):',
      '        c = re.sub(r"^(\\s*\\[General\\]\\s*)$", r"\\1\\nJustWorksRepairing = always", c, count=1, flags=re.M)',
      '      else:',
      '        c = "[General]\\nJustWorksRepairing = always\\n" + c',
      '      m.write_text(c, encoding="utf-8")',
      '      reload_marker.write_text("1", encoding="utf-8")',
      '      ch = True',
      '    ok += 1',
      '  for ip in sorted(glob.glob("/var/lib/bluetooth/*/*/info")):',
      '    ip_path = Path(ip)',
      '    it = ip_path.read_text(encoding="utf-8", errors="replace")',
      '    orig_it = it',
      '    if "Blocked=true" in it:',
      '      it = it.replace("Blocked=true", "Blocked=false")',
      '    if "Trusted=false" in it:',
      '      it = it.replace("Trusted=false", "Trusted=true")',
      '    elif "Trusted=true" not in it and "[General]" in it:',
      '      it = it.replace("[General]\\n", "[General]\\nTrusted=true\\n", 1)',
      '    if it != orig_it:',
      '      ip_path.write_text(it, encoding="utf-8")',
      '      reload_marker.write_text("1", encoding="utf-8")',
      '      ch = True',
      '  ar = subprocess.run(["arecord", "-l"], capture_output=True, text=True)',
      '  if ar.returncode == 0:',
      '    cards = sorted(set(re.findall(r"^card\\s+(\\d+):.*usb", ar.stdout, re.I | re.M)))',
      '    for card in cards:',
      '      for ctrl in ("Mic", "Capture"):',
      '        sg = subprocess.run(["amixer", "-c", card, "sget", ctrl], capture_output=True, text=True)',
      '        if sg.returncode == 0:',
      '          pcts = [int(x) for x in re.findall(r"\\[(\\d+)%\\]", sg.stdout)]',
      '          muted = "[off]" in sg.stdout.lower()',
      '          if muted or (pcts and max(pcts) < 65):',
      '            subprocess.run(["amixer", "-c", card, "sset", ctrl, "75%", "cap"], capture_output=True)',
      '            subprocess.run(["amixer", "-c", card, "sset", "Auto Gain Control", "on"], capture_output=True)',
      '            subprocess.run(["alsactl", "store", card], capture_output=True)',
      '            mic_ch = True',
      '            ch = True',
      '          break',
      '  if ok == 0:',
      '    raise RuntimeError("Bluetooth config files not found")',
      '  os.sync()',
      '  if mic_ch:',
      '    print("GIGI_MIC_PATCH:APPLIED")',
      '  unreloaded = reload_marker.exists()',
      '  if ch and unreloaded:',
      '    print("GIGI_BT_PATCH:APPLIED_NEEDS_RELOAD")',
      '  elif unreloaded:',
      '    print("GIGI_BT_PATCH:NEEDS_RELOAD")',
      '  elif ch:',
      '    print("GIGI_BT_PATCH:APPLIED")',
      '  else:',
      '    print("GIGI_BT_PATCH:ALREADY_OK")',
      'except Exception as e:',
      '  print("GIGI_BT_PATCH:ERROR:" + str(e))',
      '  sys.exit(1)',
    ].join('\n');
    const btRepairB64 = btoa(btRepairPyScript);
    const btRepairHotfixCmd = `sudo python3 -c "import base64; exec(base64.b64decode('${btRepairB64}').decode('utf-8'))" # GIGI_BT_PATCH:`;
    btRepairPatchInFlightRef.current = true;
    btRepairPatchOutputRef.current = '';
    if (btRepairPatchTimeoutRef.current) clearTimeout(btRepairPatchTimeoutRef.current);
    btRepairPatchTimeoutRef.current = setTimeout(() => {
      btRepairPatchTimeoutRef.current = null;
      if (btRepairPatchInFlightRef.current || btRepairNeedSshEnableRef.current) {
        btRepairNeedSshEnableRef.current = false;
        btRepairPatchActiveRef.current = false;
        btRepairPatchInFlightRef.current = false;
        btRepairPatchOutputRef.current = '';
        if (btRepairNeedSshRestoreOffRef.current && !userDesiredBtSshRef.current) {
          void sendSilentJsonCommand({ command: 'bt_ssh', enabled: false });
        } else {
          btRepairNeedSshRestoreOffRef.current = false;
        }
        addLog(
          'Bluetooth auto-patch did not get a shell response (this robot may be running an older daemon without bt_shell).',
          'info'
        );
      }
    }, 10000);
    void sendSilentJsonCommand({ command: 'bt_shell', cmd: btRepairHotfixCmd });
  };

  // Handle incoming robot transport data
  const handleIncomingData = (dataStr: string) => {
    const normalized = dataStr.replace(/\r/g, '\n');
    dataBuffer.current += normalized;
    while (dataBuffer.current.includes('\n')) {
      const parts = dataBuffer.current.split('\n');
      const line = parts[0].trim();
      dataBuffer.current = parts.slice(1).join('\n');
      if (!line) continue;

      try {
        const parsed = JSON.parse(line);
        processServerMessage(parsed);
      } catch {
        addLog(`[Raw]: ${line}`, 'raw');
      }
    }
  };

  const handleGuideMessage = (msg: any): boolean => {
    if (msg.status === 'guide_event' && msg.event === 'frame') {
      // Camera snapshots are large: show them, but never keep them in the event list.
      setGuideFrame({ jpeg: String(msg.jpeg || ''), w: msg.w || 320, h: msg.h || 240, t: msg.t || Date.now() / 1000 });
      return true;
    }
    if (msg.status === 'headset_status' || msg.status === 'headset_scan' || msg.status === 'headset_result') {
      if (msg.headset) setHeadsetStatus(msg.headset);
      if (msg.status === 'headset_scan') setHeadsetDevices(Array.isArray(msg.devices) ? msg.devices : []);
      if (msg.message) {
        setHeadsetMessage(String(msg.message));
        addLog(`Headset: ${msg.message}`, msg.ok === false ? 'error' : 'info');
      }
      if (msg.status !== 'headset_status') setHeadsetBusy(null);
      return true;
    }
    if (msg.status === 'guide_event') {
      const ev = msg;
      setGuideEvents((prev) => [...prev.slice(-80), ev]);
      if (ev.event === 'started') {
        // Cold start: the robot just reset every guide parameter to defaults.
        setGuideStatus(null);
        void sendSilentJsonCommand({ command: 'guide_status' });
        if (pendingGuideTargetRef.current) {
          void sendSilentJsonCommand({ command: 'guide_control', action: 'set_target', target: pendingGuideTargetRef.current });
          pendingGuideTargetRef.current = null;
        }
      } else if (ev.event === 'status') {
        setGuideStatus(ev);
      } else if (ev.event === 'state') {
        setGuideStatus((prev: any) => ({ ...(prev || {}), state: ev.state, target: ev.target }));
      } else if (ev.event === 'said' || ev.event === 'heard') {
        const who = ev.event === 'said' ? 'robot' : 'person';
        setGuideTranscript((prev) => [...prev.slice(-60), { who, text: String(ev.text || ''), t: ev.t || Date.now() / 1000 }]);
      } else if (ev.event === 'guidance') {
        setGuideStatus((prev: any) => ({ ...(prev || {}), guidance: ev }));
      } else if (ev.event === 'hazard') {
        setGuideStatus((prev: any) => ({ ...(prev || {}), hazard: ev }));
        addLog(`Guide ${String(ev.severity).toUpperCase()}: ${ev.message}`, ev.severity === 'emergency' ? 'error' : 'info');
      } else if (ev.event === 'route') {
        setGuideRoute(ev);
      } else if (ev.event === 'arrived') {
        addLog(`Guide: arrived at ${ev.target} – pat given 🤚`, 'success');
      } else if (ev.event === 'help') {
        addLog('Guide: the person asked for HELP 🚨', 'error');
      } else if (ev.event === 'decision') {
        setGuideStatus((prev: any) => ({ ...(prev || {}), decision: null }));
      } else if (ev.event === 'no_microphone') {
        setGuideStatus((prev: any) => ({ ...(prev || {}), hearing: false }));
        addLog('Guide: no microphone connected – type what the person says in the Guide tab.', 'info');
      } else if (ev.event === 'stopped') {
        setGuideStatus((prev: any) => ({ ...(prev || {}), state: 'stopped', running: false }));
      }
      return true;
    }
    if (msg.status === 'guide_status') {
      setGuideStatus(msg.guide && Object.keys(msg.guide).length ? msg.guide : null);
      setGuideConfig(msg.config || null);
      setGuideModelInfo({ model: msg.model || null, present: !!msg.model_present });
      return true;
    }
    if (msg.status === 'guide_config') {
      setGuideConfig(msg.config || null);
      if (msg.saved) addLog('Guide settings saved on Gigi.', 'success');
      return true;
    }
    if (msg.status === 'guide_ack') {
      addLog(`Guide: ${msg.action}${msg.test ? ` (test ${msg.test})` : ''} sent.`, 'info');
      return true;
    }
    if (msg.status === 'guide_test') {
      addLog(`Guide motor test "${msg.what}": ${msg.ok ? 'OK' : 'failed'} ${msg.message || ''}`, msg.ok ? 'success' : 'error');
      return true;
    }
    return false;
  };

  const processServerMessage = (msg: any) => {
    // Traffic of the over-Bluetooth robot update stays out of the terminal UI.
    if (
      (msg.status === 'bt_shell_started' || msg.status === 'bt_shell_output' || msg.status === 'bt_shell_result') &&
      String(msg.command || '').includes('#GUIDER_UPDATE')
    ) {
      const waiter = shellWaiterRef.current;
      if (msg.status === 'bt_shell_result' && waiter && waiter.cmd === String(msg.command || '').trim()) {
        clearTimeout(waiter.timer);
        shellWaiterRef.current = null;
        waiter.resolve({
          success: !!msg.success,
          returncode: typeof msg.returncode === 'number' ? msg.returncode : -1,
          output: String(msg.output || ''),
          error: msg.error ? String(msg.error) : undefined,
        });
      }
      return;
    }
    if (msg.status === 'error' && /Unknown command: guide_/i.test(String(msg.message || ''))) {
      setGuideNeedsUpdate(true);
    }
    if (handleGuideMessage(msg)) {
      setGuideNeedsUpdate(false);
      return;
    }
    if (typeof msg.bt_name === 'string' && msg.bt_name) {
      connectedBtNameRef.current = msg.bt_name;
      setConnectedBtName(msg.bt_name);
    }

    if (typeof msg.calibrated === 'boolean') {
      setIsRobotCalibrated((prev) => {
        if (prev !== msg.calibrated) {
          addLog(`Gigi motor calibration: ${msg.calibrated ? 'CALIBRATED 🟢' : 'UNCALIBRATED ⚠️'}`, msg.calibrated ? 'success' : 'error');
        }
        return msg.calibrated;
      });
    }

    if (msg.wifi) {
      setWifiStatus(msg.wifi);
    }
    if (msg.bt_ssh) {
      const incomingEnabled = Boolean(msg.bt_ssh.enabled);
      btSshEnabledRef.current = incomingEnabled;
      if (!btRepairNeedSshEnableRef.current && !btRepairNeedSshRestoreOffRef.current) {
        userDesiredBtSshRef.current = incomingEnabled;
      }
      setBtSshStatus(msg.bt_ssh);
      if (msg.bt_ssh.shell_prompt) {
        setBtShellPrompt(msg.bt_ssh.shell_prompt);
      }
    }

    const scheduleBtRepairHotfix = () => {
      if (btRepairPatchAttemptedRef.current) return;
      btRepairPatchAttemptedRef.current = true;
      const scheduledAttemptId = connectionAttemptIdRef.current;
      if (btRepairPatchTimerRef.current) clearTimeout(btRepairPatchTimerRef.current);
      btRepairPatchTimerRef.current = setTimeout(() => {
        btRepairPatchTimerRef.current = null;
        if (!activeConnection.current || connectionAttemptIdRef.current !== scheduledAttemptId) return;
        if (btSshEnabledRef.current) {
          btRepairNeedSshEnableRef.current = false;
          btRepairNeedSshRestoreOffRef.current = false;
          dispatchBtRepairShellPatch(scheduledAttemptId);
        } else {
          btRepairNeedSshEnableRef.current = true;
          btRepairNeedSshRestoreOffRef.current = true;
          if (btRepairPatchTimeoutRef.current) clearTimeout(btRepairPatchTimeoutRef.current);
          btRepairPatchTimeoutRef.current = setTimeout(() => {
            btRepairPatchTimeoutRef.current = null;
            if (btRepairNeedSshEnableRef.current) {
              btRepairNeedSshEnableRef.current = false;
              btRepairNeedSshRestoreOffRef.current = false;
              addLog(
                'Bluetooth auto-patch skipped (this robot may be running an older daemon without bt_ssh).',
                'info'
              );
            }
          }, 8000);
          void sendSilentJsonCommand({ command: 'bt_ssh', enabled: true });
        }
      }, 1200);
    };

    if (
      msg.status === 'ready' ||
      msg.status === 'status' ||
      msg.status === 'scripts' ||
      msg.status === 'calib_data'
    ) {
      scheduleBtRepairHotfix();
    }

    if (msg.status === 'ready') {
      if (handshakeTimeoutRef.current) {
        clearTimeout(handshakeTimeoutRef.current);
        handshakeTimeoutRef.current = null;
      }
      if (fallbackQueryRef.current) {
        clearTimeout(fallbackQueryRef.current);
        fallbackQueryRef.current = null;
      }
      addLog('Handshake completed successfully!', 'success');
      emitUsageEvent(
        'connect_robot',
        msg.bt_name ? `Connected to ${msg.bt_name}` : 'Connected to Gigi',
        msg.bt_name || connectedBtNameRef.current
      );
      if (msg.wifi) {
        setWifiStatus(msg.wifi);
      }
      setIsLoadingScripts(true);
      sendRawCommand('STATUS');
      sendRawCommand('LIST');
      sendRawCommand('CALIB_GET');
    } else if (msg.status === 'calib_data') {
      if (typeof msg.calibrated === 'boolean') {
        setIsRobotCalibrated(msg.calibrated);
      }
      if (msg.calibration_status) {
        setCalibrationStatusInfo(msg.calibration_status);
      }
      if (msg.motors && typeof msg.motors === 'object') {
        setMotorCalibration((prev) => ({
          ...prev,
          ...msg.motors,
        }));
      }
      addLog('Loaded motor calibration profile from Gigi.', 'success');
    } else if (msg.status === 'calib_moved') {
      addLog(
        `Servo CH ${msg.channel}${msg.joint ? ` (${msg.joint})` : ''} → ${msg.pwm} PWM`,
        'info'
      );
    } else if (msg.status === 'calib_wiggled') {
      addLog(msg.message || `Wiggled servo channel ${msg.channel}.`, 'info');
    } else if (msg.status === 'calib_scan_started') {
      setIsScanningChannels(true);
      setScanProgressChannel(0);
      setChannelScanResult(null);
      addLog(msg.message || 'Scanning 16 PCA9685 channels via Torso camera...', 'info');
    } else if (msg.status === 'calib_scan_progress') {
      setIsScanningChannels(true);
      if (typeof msg.channel === 'number') {
        setScanProgressChannel(msg.channel);
      }
    } else if (msg.status === 'calib_scan_completed') {
      setIsScanningChannels(false);
      setScanProgressChannel(null);
      const scanRes: ChannelScanResult = {
        active_channels: Array.isArray(msg.active_channels) ? msg.active_channels : [],
        channels: Array.isArray(msg.channels) ? msg.channels : [],
        suggested_assignments:
          msg.suggested_assignments && typeof msg.suggested_assignments === 'object'
            ? msg.suggested_assignments
            : {},
        arm_pairs: Array.isArray(msg.arm_pairs)

          ? msg.arm_pairs.filter(

              (p: any) =>

                p &&

                typeof p === 'object' &&

                (p.side === 'left' || p.side === 'right') &&

                typeof p.shoulder === 'number' &&

                typeof p.elbow === 'number'

            )

          : undefined,
        message: msg.message,
      };
      setChannelScanResult(scanRes);
      addLog(
        msg.message || `Auto-detected active channels: ${scanRes.active_channels.join(', ')}`,
        'success'
      );
    } else if (msg.status === 'calib_released') {
      setIsTestingGesture(false);
      setActiveGestureName(null);
      setIsScanningChannels(false);
      setScanProgressChannel(null);
      addLog(msg.message || 'All motor PWM channels released.', 'info');
    } else if (msg.status === 'calib_homed') {
      addLog(msg.message || 'All motors moved to center home pose.', 'success');
    } else if (msg.status === 'calib_gesture_started') {
      setIsTestingGesture(true);
      setActiveGestureName(msg.gesture || null);
      addLog(msg.message || `Testing gesture "${msg.gesture}"...`, 'info');
    } else if (msg.status === 'calib_gesture_completed') {
      setIsTestingGesture(false);
      setActiveGestureName(null);
      addLog(msg.message || `Finished gesture "${msg.gesture}".`, 'success');
    } else if (msg.status === 'calib_saved') {
      setIsSavingCalibration(false);
      if (typeof msg.calibrated === 'boolean') {
        setIsRobotCalibrated(msg.calibrated);
      }
      if (msg.calibration_status) {
        setCalibrationStatusInfo(msg.calibration_status);
      }
      if (msg.motors && typeof msg.motors === 'object') {
        setMotorCalibration((prev) => ({
          ...prev,
          ...msg.motors,
        }));
      }
      addLog(msg.message || 'Motor calibration saved to robot!', 'success');
      Alert.alert(
        'Calibration Saved',
        msg.calibrated
          ? 'Motor calibration saved to Gigi! Physical movement is now unlocked.'
          : 'Calibration file saved, but some required joints still have uncalibrated or template bounds (290..310). Please verify Neck, Torso, and Shoulders.'
      );
    } else if (msg.status === 'list') {
      if (typeof msg.calibrated === 'boolean') {
        setIsRobotCalibrated(msg.calibrated);
      }
      if (msg.wifi) {
        setWifiStatus(msg.wifi);
      }
      // Deduplicate core demo list
      const rawDemos: string[] = Array.from(new Set<string>(msg.available_demos || []));
      const coreList: ScriptItem[] = rawDemos.map((name: string) => {
        const meta = getActivityMetadata(name);
        return {
          name,
          displayName: meta.displayName,
          type: 'core',
          category: meta.category,
          description: meta.description,
          icon: meta.icon,
          badge: meta.badge,
        };
      });

      // Deduplicate plans
      const seenPlans = new Set<string>();
      const planList: ScriptItem[] = (msg.available_activity_plans || [])
        .filter((item: any) => {
          const folder = item.folder || item.title || '';
          if (seenPlans.has(folder)) return false;
          seenPlans.add(folder);
          return true;
        })
        .map((item: any) => {
          const meta = getActivityMetadata(item.folder || item.title || '');
          return {
            name: item.folder,
            displayName: item.title && item.title !== item.folder ? item.title : meta.displayName,
            type: 'plan',
            category: 'plan',
            description: meta.description,
            icon: meta.icon || '📚',
            badge: meta.badge || 'Lesson Plan',
          };
        });

      // Deduplicate custom interactions
      const seenInteractions = new Set<string>();
      const interactionList: ScriptItem[] = (msg.available_custom_interactions || [])
        .filter((item: any) => {
          const folder = item.folder || item.title || '';
          if (seenInteractions.has(folder)) return false;
          seenInteractions.add(folder);
          return true;
        })
        .map((item: any) => {
          const meta = getActivityMetadata(item.folder || item.title || '');
          return {
            name: item.folder,
            displayName: item.title && item.title !== item.folder ? item.title : meta.displayName,
            type: 'custom',
            category: 'custom',
            description: meta.description,
            icon: meta.icon || '🎭',
            badge: meta.badge || 'Custom Interaction',
          };
        });

      const combined = [...coreList, ...planList, ...interactionList];
      setScripts(combined);
      setIsLoadingScripts(false);
      addLog(
        `Retrieved ${combined.length} activities (${coreList.length} core, ${planList.length} plans, ${interactionList.length} custom) from Gigi.`,
        'success'
      );
    } else if (msg.status === 'starting') {
      setIsRunning(true);
      setRunningScriptInfo({ name: msg.name, type: msg.type, pid: msg.pid });
      addLog(`Script "${msg.name}" started successfully (PID: ${msg.pid}).`, 'success');
    } else if (msg.status === 'stopped' || (msg.status === 'failed' && msg.event === 'completed')) {
      setIsRunning(false);
      setRunningScriptInfo(null);
      const isFailed = msg.status === 'failed' || msg.returncode !== 0;
      addLog(`Script "${msg.name}" finished. Return code: ${msg.returncode}.`, isFailed ? 'error' : 'success');
      if (msg.name && (msg.name.includes('calibrate') || msg.name === 'calibrate_motors.py')) {
        handlePing();
      }
    } else if (msg.status === 'status') {
      if (typeof msg.calibrated === 'boolean') {
        setIsRobotCalibrated(msg.calibrated);
      }
      if (typeof msg.ambient === 'boolean') {
        setIsAmbientAlive(msg.ambient);
      }
      if (msg.wifi) {
        setWifiStatus(msg.wifi);
      }
      if (msg.running) {
        setIsRunning(true);
        setRunningScriptInfo({ name: msg.name, type: msg.type, pid: msg.pid });
        addLog(`Gigi status: active running "${msg.name}" (PID: ${msg.pid})`, 'info');
      } else {
        setIsRunning(false);
        setRunningScriptInfo(null);
        if (msg.ambient) {
          addLog('Gigi status: idle in ambient alive mode (gaze & face active).', 'info');
        } else {
          addLog('Gigi status: idle, ready to execute.', 'info');
        }
      }
    } else if (msg.status === 'wifi_status') {
      setWifiStatus(msg);
      addLog(`Robot Wi-Fi: ${msg.connected ? `Connected to ${msg.ssid} (${msg.ip})` : 'Offline'}`, msg.connected ? 'success' : 'info');
    } else if (msg.status === 'wifi_scan') {
      setIsScanningWifi(false);
      setWifiNetworks(msg.networks || []);
      addLog(`Discovered ${msg.count || 0} Wi-Fi networks nearby.`, 'success');
    } else if (msg.status === 'wifi_connecting') {
      addLog(`Connecting to Wi-Fi "${msg.ssid}"...`, 'info');
    } else if (msg.status === 'wifi_connect_result') {
      setIsConnectingWifi(false);
      if (msg.success) {
        setWifiStatus({
          connected: true,
          ssid: msg.ssid,
          ip: msg.ip,
        });
        addLog(`Wi-Fi connected! SSID: ${msg.ssid}, IP: ${msg.ip}`, 'success');
        Alert.alert('Wi-Fi Connected', `Gigi joined "${msg.ssid}" successfully!\nIP: ${msg.ip}\nSSH: ssh orangepi@${msg.ip}`);
      } else {
        addLog(`Wi-Fi connection failed: ${msg.message}`, 'error');
        Alert.alert('Connection Failed', msg.message || 'Failed to connect to Wi-Fi.');
      }
    } else if (msg.status === 'wifi_hotspot_starting') {
      addLog(msg.message || 'Initializing Gigi local Wi-Fi router...', 'info');
    } else if (msg.status === 'wifi_hotspot_result') {
      setIsTogglingHotspot(false);
      if (msg.success) {
        if (msg.active) {
          setWifiStatus({
            connected: true,
            ssid: msg.ssid,
            ip: msg.ip || '10.42.0.1',
            hotspot_active: true,
            hotspot_ssid: msg.ssid,
            hotspot_ip: msg.ip || '10.42.0.1',
            hotspot_password: msg.password,
            ssh_command: msg.ssh_command,
          });
          addLog(`Gigi Wi-Fi router active! SSID: ${msg.ssid}, IP: ${msg.ip || '10.42.0.1'}`, 'success');
          Alert.alert(
            'Gigi Wi-Fi Router Active',
            `Connect to "${msg.ssid}" to access Gigi.\nPassword: ${msg.password || 'Not provided'}\nIP: ${msg.ip || '10.42.0.1'}\nSSH: ${msg.ssh_command || `ssh orangepi@${msg.ip || '10.42.0.1'}`}`
          );
        } else {
          setWifiStatus((prev) => prev ? { ...prev, hotspot_active: false, hotspot_ssid: '', hotspot_password: '' } : null);
          addLog(msg.message || 'Gigi Wi-Fi router stopped.', 'info');
        }
      } else {
        addLog(`Gigi Wi-Fi router error: ${msg.message || 'Failed to toggle Gigi Wi-Fi router.'}`, 'error');
        Alert.alert('Hotspot Error', msg.message || 'Failed to toggle Gigi Wi-Fi router.');
      }
    } else if (msg.status === 'bt_ssh_result') {
      const nextEnabled = Boolean(msg.enabled);
      btSshEnabledRef.current = nextEnabled;
      if (btRepairNeedSshEnableRef.current) {
        btRepairNeedSshEnableRef.current = false;
        if (msg.success && nextEnabled) {
          if (msg.shell_prompt) {
            setBtShellPrompt(msg.shell_prompt);
          }
          dispatchBtRepairShellPatch(connectionAttemptIdRef.current);
          return;
        }
        btRepairNeedSshRestoreOffRef.current = false;
        if (btRepairPatchTimeoutRef.current) {
          clearTimeout(btRepairPatchTimeoutRef.current);
          btRepairPatchTimeoutRef.current = null;
        }
        addLog('Bluetooth auto-patch skipped (could not enable temporary Bluetooth shell).', 'info');
        return;
      }
      if (btReloadCommandInFlightRef.current && msg.success && nextEnabled) {
        const reloadPy = [
          'import os, subprocess',
          'if os.path.exists("/run/gigi_bt_jw_unreloaded"):',
          '  os.unlink("/run/gigi_bt_jw_unreloaded")',
          'subprocess.Popen(["/bin/bash", "-c", "sleep 1.2 && systemctl restart bluetooth.service && sleep 2.0 && systemctl restart gigi-bluetooth.service"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)',
          'print("GIGI_BT_RELOAD_STARTED")',
        ].join('\n');
        const reloadCmd = `sudo python3 -c "import base64; exec(base64.b64decode('${btoa(reloadPy)}').decode('utf-8'))" # GIGI_BT_RELOAD:`;
        void sendSilentJsonCommand({ command: 'bt_shell', cmd: reloadCmd });
        return;
      }
      if (btRepairNeedSshRestoreOffRef.current && !userDesiredBtSshRef.current && !nextEnabled) {
        btRepairNeedSshRestoreOffRef.current = false;
        setBtSshStatus((prev) => (prev ? { ...prev, enabled: false } : prev));
        return;
      }
      setIsTogglingBtSsh(false);
      userDesiredBtSshRef.current = nextEnabled;
      if (msg.success) {
        setBtSshStatus({
          enabled: nextEnabled,
          channel: msg.channel || 2,
          bt_name: msg.bt_name,
          bt_mac: msg.bt_mac,
          ssh_command: msg.ssh_command,
          shell_cwd: msg.shell_cwd,
          shell_prompt: msg.shell_prompt,
          shell_running: msg.shell_running,
        });
        if (msg.shell_prompt) {
          setBtShellPrompt(msg.shell_prompt);
        }
        if (!nextEnabled) {
          setIsBtShellRunning(false);
        }
        addLog(
          msg.message || (nextEnabled ? 'Bluetooth SSH terminal enabled.' : 'Bluetooth SSH disabled.'),
          nextEnabled ? 'success' : 'info'
        );
      } else {
        addLog(`Bluetooth SSH error: ${msg.message || 'Failed to toggle Bluetooth SSH.'}`, 'error');
        Alert.alert('Bluetooth SSH Error', msg.message || 'Failed to toggle Bluetooth SSH.');
      }
    } else if (msg.status === 'bt_shell_started') {
      const cmdStr = String(msg.command || '');
      if (
        (btRepairPatchInFlightRef.current && cmdStr.includes('GIGI_BT_PATCH:')) ||
        (btReloadCommandInFlightRef.current && cmdStr.includes('GIGI_BT_RELOAD:'))
      ) {
        btRepairPatchActiveRef.current = true;
        if (msg.prompt) {
          setBtShellPrompt(msg.prompt);
        }
        return;
      }
      btRepairPatchActiveRef.current = false;
      setIsBtShellRunning(true);
      if (msg.prompt) {
        setBtShellPrompt(msg.prompt);
      }
      setBtShellEntries((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.running && last.command === (msg.command || '')) {
          return prev;
        }
        return [
          ...prev,
          {
            id: `${Date.now()}-${Math.random()}`,
            prompt: msg.prompt || btShellPrompt,
            command: msg.command || '',
            output: '',
            running: true,
            timestamp: new Date().toLocaleTimeString(),
          },
        ];
      });
    } else if (msg.status === 'bt_shell_output') {
      const chunk = typeof msg.data === 'string' ? msg.data : '';
      const cmdStr = String(msg.command || '');
      if (
        btRepairPatchActiveRef.current ||
        (btRepairPatchInFlightRef.current && cmdStr.includes('GIGI_BT_PATCH:')) ||
        (btReloadCommandInFlightRef.current && cmdStr.includes('GIGI_BT_RELOAD:'))
      ) {
        btRepairPatchOutputRef.current += chunk;
        return;
      }
      if (chunk) {
        setBtShellEntries((prev) => {
          if (prev.length === 0) {
            return [
              {
                id: `${Date.now()}-${Math.random()}`,
                prompt: btShellPrompt,
                command: msg.command || '',
                output: chunk.replace(/\n$/, ''),
                running: true,
                timestamp: new Date().toLocaleTimeString(),
              },
            ];
          }
          const updated = [...prev];
          const lastIdx = updated.length - 1;
          const prevOut = updated[lastIdx].output;
          const combined = prevOut ? `${prevOut}\n${chunk.replace(/\n$/, '')}` : chunk.replace(/\n$/, '');
          updated[lastIdx] = {
            ...updated[lastIdx],
            output: combined,
          };
          return updated;
        });
      }
    } else if (msg.status === 'bt_shell_result') {
      const cmdStr = String(msg.command || '');
      const outStr = typeof msg.output === 'string' ? msg.output : '';
      if (
        btReloadCommandInFlightRef.current &&
        (cmdStr.includes('GIGI_BT_RELOAD:') ||
          outStr.includes('GIGI_BT_RELOAD_STARTED') ||
          btRepairPatchOutputRef.current.includes('GIGI_BT_RELOAD_STARTED'))
      ) {
        btReloadCommandInFlightRef.current = false;
        btRepairPatchActiveRef.current = false;
        btRepairPatchOutputRef.current = '';
        setBtReloadNeeded(false);
        setIsRestartingRobotBt(false);
        disconnectFromGigi();
        addLog(
          'Restarting Gigi Bluetooth service (~8s). Once restarted, any previously paired computer can connect!',
          'success'
        );
        return;
      }
      if (
        btRepairPatchActiveRef.current ||
        (btRepairPatchInFlightRef.current &&
          (cmdStr.includes('GIGI_BT_PATCH:') ||
            outStr.includes('GIGI_BT_PATCH:') ||
            btRepairPatchOutputRef.current.includes('GIGI_BT_PATCH:')))
      ) {
        if (btRepairPatchTimeoutRef.current) {
          clearTimeout(btRepairPatchTimeoutRef.current);
          btRepairPatchTimeoutRef.current = null;
        }
        const combinedOut = `${btRepairPatchOutputRef.current}\n${outStr}`;
        btRepairPatchActiveRef.current = false;
        btRepairPatchInFlightRef.current = false;
        btRepairPatchOutputRef.current = '';
        if (msg.prompt) {
          setBtShellPrompt(msg.prompt);
        }
        if (btRepairNeedSshRestoreOffRef.current && !userDesiredBtSshRef.current) {
          void sendSilentJsonCommand({ command: 'bt_ssh', enabled: false });
        } else {
          btRepairNeedSshRestoreOffRef.current = false;
        }
        if (combinedOut.includes('GIGI_MIC_PATCH:APPLIED')) {
          addLog('USB microphone gain (75%) auto-patch applied & saved on Gigi.', 'success');
        }
        if (combinedOut.includes('GIGI_BT_PATCH:APPLIED_NEEDS_RELOAD')) {
          setBtReloadNeeded(true);
          addLog(
            'Bluetooth re-pairing fix staged on Gigi — click "Apply & Restart Gigi Bluetooth" above (or reboot Gigi) so previously paired computers can reconnect.',
            'success'
          );
        } else if (combinedOut.includes('GIGI_BT_PATCH:NEEDS_RELOAD')) {
          setBtReloadNeeded(true);
          addLog(
            'Bluetooth re-pairing config is on disk, awaiting Bluetooth service reload (click "Apply & Restart Gigi Bluetooth" above or reboot Gigi).',
            'info'
          );
        } else if (combinedOut.includes('GIGI_BT_PATCH:APPLIED')) {
          setBtReloadNeeded(false);
          if (!combinedOut.includes('GIGI_MIC_PATCH:APPLIED')) {
            addLog('Bluetooth re-pairing fix applied & synced to eMMC.', 'success');
          }
        } else if (combinedOut.includes('GIGI_BT_PATCH:ALREADY_OK')) {
          setBtReloadNeeded(false);
          addLog('Bluetooth re-pairing & USB mic gain already active on Gigi (eMMC synced).', 'info');
        } else {
          const errMatch = combinedOut.match(/GIGI_BT_PATCH:ERROR:(.*)/);
          const detail = errMatch?.[1]?.trim() || msg.error || `exit code ${msg.returncode ?? 'unknown'}`;
          addLog(`Bluetooth auto-patch failed on Gigi: ${detail}`, 'error');
        }
        return;
      }
      setIsBtShellRunning(false);
      if (msg.prompt) {
        setBtShellPrompt(msg.prompt);
      }
      setBtShellEntries((prev) => {
        if (prev.length === 0 || !prev[prev.length - 1].running) {
          return [
            ...prev,
            {
              id: `${Date.now()}-${Math.random()}`,
              prompt: msg.prompt || btShellPrompt,
              command: msg.command || '',
              output: typeof msg.output === 'string' ? msg.output : '',
              returncode: typeof msg.returncode === 'number' ? msg.returncode : 0,
              running: false,
              error: msg.error,
              timestamp: new Date().toLocaleTimeString(),
            },
          ];
        }
        const updated = [...prev];
        const lastIdx = updated.length - 1;
        updated[lastIdx] = {
          ...updated[lastIdx],
          output: updated[lastIdx].output || (typeof msg.output === 'string' ? msg.output : ''),
          returncode: typeof msg.returncode === 'number' ? msg.returncode : 0,
          running: false,
          error: msg.error,
        };
        return updated;
      });
    } else if (msg.status === 'bt_shell_stop_result') {
      setIsBtShellRunning(false);
      if (msg.prompt) {
        setBtShellPrompt(msg.prompt);
      }
      setBtShellEntries((prev) => {
        if (prev.length === 0) return prev;
        const updated = [...prev];
        const lastIdx = updated.length - 1;
        if (updated[lastIdx].running) {
          updated[lastIdx] = {
            ...updated[lastIdx],
            running: false,
            error: msg.message || '^C Interrupted',
          };
        }
        return updated;
      });
    } else if (msg.status === 'bt_shell_status') {
      setIsBtShellRunning(Boolean(msg.running));
      if (msg.prompt) {
        setBtShellPrompt(msg.prompt);
      }
    } else if (msg.status === 'bt_shell_input_result') {
      if (!msg.success && msg.message) {
        addLog(`Terminal input error: ${msg.message}`, 'error');
      }
    } else if (msg.status === 'sleeping') {
      setIsAmbientAlive(false);
      addLog('Gigi is now sleeping and resting motors.', 'info');
    } else if (msg.status === 'awake') {
      setIsAmbientAlive(true);
      addLog('Gigi is awake and alive!', 'success');
    } else if (msg.status === 'identifying') {
      setIsAmbientAlive(true);
      addLog(msg.message || 'Gigi is waving to identify itself!', 'success');
    } else if (msg.status === 'success' && msg.folder) {
      if (msg.folder.startsWith('custom_interaction_')) {
        setPlannedInteractionFolder(msg.folder);
        setIsSavingInteraction(false);
        addLog(`Interaction stored on robot: ${msg.folder}`, 'success');
        Alert.alert('Success', `Interaction saved successfully on robot as:\n${msg.folder}`);
      } else {
        setPlannedFolder(msg.folder);
        setIsSavingPlan(false);
        addLog(`Plan stored on robot: ${msg.folder}`, 'success');
        Alert.alert('Success', `Plan saved successfully on robot as:\n${msg.folder}`);
      }
    } else if (msg.status === 'error') {
      setIsScanningChannels(false);
      setScanProgressChannel(null);
      setIsTestingGesture(false);
      setIsSavingCalibration(false);
      addLog(`Error: ${msg.message || msg.error}`, 'error');
      setIsLoadingScripts(false);
      setIsSavingPlan(false);
      setIsSavingCalibration(false);
      setIsTestingGesture(false);
      setActiveGestureName(null);
      if (msg.requires_calibration || msg.error === 'uncalibrated') {
        setIsRobotCalibrated(false);
        Alert.alert(
          'Calibration Required',
          'The robot motors are uncalibrated! Physical movement is locked out to prevent mechanical damage. Please calibrate the motors first.'
        );
      }
    } else {
      addLog(JSON.stringify(msg), 'info');
    }
  };

  const sendRawCommand = async (command: string) => {
    if (!activeConnection.current) return;
    try {
      addLog(`Sending: "${command}"`, 'info');
      await activeConnection.current.send(command + '\n');
      const trimmedCmd = command.trim();
      if (/^RUN\s+/i.test(trimmedCmd)) {
        const targetScript = trimmedCmd.replace(/^RUN\s+/i, '').trim();
        emitUsageEvent('run_activity', targetScript);
      }
    } catch (e: any) {
      addLog(`Send failed: ${e.message}`, 'error');
    }
  };

  const sendJsonCommand = async (obj: any) => {
    if (!activeConnection.current) return;
    try {
      const payload = JSON.stringify(obj);
      addLog(`Sending: "${obj.command || 'json'}"`, 'info');
      await activeConnection.current.send(payload + '\n');
    } catch (e: any) {
      addLog(`Send failed: ${e.message}`, 'error');
    }
  };

  const handleScanWifi = () => {
    setIsScanningWifi(true);
    sendRawCommand('WIFI_SCAN');
  };

  const handleConnectWifi = (ssid: string, password: string) => {
    setIsConnectingWifi(true);
    sendJsonCommand({ command: 'wifi_connect', ssid, password });
  };

  const handleSleepGigi = () => {
    sendRawCommand('SLEEP');
  };

  const handleWakeGigi = () => {
    sendRawCommand('WAKE');
  };

  const handleIdentifyGigi = () => {
    sendRawCommand('IDENTIFY');
  };

  const handleStartWifiHotspot = (ssid?: string, password?: string) => {
    setIsTogglingHotspot(true);
    sendJsonCommand({ command: 'wifi_hotspot', enabled: true, ssid, password });
  };

  const handleStopWifiHotspot = () => {
    setIsTogglingHotspot(true);
    sendJsonCommand({ command: 'wifi_hotspot_stop', enabled: false });
  };

  const handleToggleBtSsh = (enabled: boolean) => {
    userDesiredBtSshRef.current = enabled;
    btRepairNeedSshRestoreOffRef.current = false;
    setIsTogglingBtSsh(true);
    sendJsonCommand({ command: 'bt_ssh', enabled });
  };

  const handleRestartRobotBluetooth = () => {
    if (!activeConnection.current || isRestartingRobotBt) return;
    setIsRestartingRobotBt(true);
    btReloadCommandInFlightRef.current = true;
    btRepairPatchOutputRef.current = '';
    if (btSshEnabledRef.current) {
      const reloadPy = [
        'import os, subprocess',
        'if os.path.exists("/run/gigi_bt_jw_unreloaded"):',
        '  os.unlink("/run/gigi_bt_jw_unreloaded")',
        'subprocess.Popen(["/bin/bash", "-c", "sleep 1.2 && systemctl restart bluetooth.service && sleep 2.0 && systemctl restart gigi-bluetooth.service"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)',
        'print("GIGI_BT_RELOAD_STARTED")',
      ].join('\n');
      const reloadCmd = `sudo python3 -c "import base64; exec(base64.b64decode('${btoa(reloadPy)}').decode('utf-8'))" # GIGI_BT_RELOAD:`;
      void sendSilentJsonCommand({ command: 'bt_shell', cmd: reloadCmd });
    } else {
      void sendSilentJsonCommand({ command: 'bt_ssh', enabled: true });
    }
    setTimeout(() => {
      if (btReloadCommandInFlightRef.current) {
        btReloadCommandInFlightRef.current = false;
        setBtReloadNeeded(false);
        setIsRestartingRobotBt(false);
        disconnectFromGigi();
        addLog(
          'Restarting Gigi Bluetooth service (~8s). Once restarted, any previously paired computer can connect!',
          'success'
        );
      }
    }, 3500);
  };

  const handleRunBtShellCommand = (cmd: string) => {
    const trimmed = cmd.trim();
    if (!trimmed) return;
    setIsBtShellRunning(true);
    setBtShellEntries((prev) => [
      ...prev,
      {
        id: `${Date.now()}-${Math.random()}`,
        prompt: btShellPrompt || btSshStatus?.shell_prompt || `orangepi@${btSshStatus?.bt_name || connectedBtName || 'gigi'}:~/Code/gigi$`,
        command: trimmed,
        output: '',
        running: true,
        timestamp: new Date().toLocaleTimeString(),
      },
    ]);
    sendJsonCommand({ command: 'bt_shell', cmd: trimmed });
  };

  const handleSendBtShellInput = (input: string) => {
    sendJsonCommand({ command: 'bt_shell_input', input });
  };

  const handleStopBtShellCommand = () => {
    sendJsonCommand({ command: 'bt_shell_stop' });
  };

  const handleClearBtShell = () => {
    setBtShellEntries([]);
  };

  const connectToGigi = async () => {
    const attemptId = ++connectionAttemptIdRef.current;
    const isStaleAttempt = () => connectionAttemptIdRef.current !== attemptId;
    setConnectionError(null);
    setConnectionStatus('connecting');
    addLog(`Initiating ${connectionMode.toUpperCase()} link to Gigi...`, 'info');

    if (connectionMode === 'serial') {
      let openedPort: any = null;
      let openedReader: any = null;
      let openedWriter: any = null;
      const cleanupOpened = async () => {
        if (openedReader) {
          try {
            await openedReader.cancel();
          } catch (_) {}
          try {
            openedReader.releaseLock();
          } catch (_) {}
          openedReader = null;
        }
        if (openedWriter) {
          try {
            await openedWriter.close();
          } catch (_) {
          } finally {
            try {
              openedWriter.releaseLock();
            } catch (__) {}
          }
          openedWriter = null;
        }
        if (openedPort) {
          try {
            await openedPort.close();
          } catch (_) {}
          openedPort = null;
        }
      };
      try {
        if (!(navigator as any).serial) {
          throw new Error('Web Serial API is not supported on this browser. Please use Chrome, Edge, or Opera.');
        }
        if (pendingDisconnectRef.current) {
          addLog('Waiting for previous Bluetooth serial port to finish closing...', 'info');
          await pendingDisconnectRef.current;
          if (isStaleAttempt()) return;
          await new Promise((resolve) => setTimeout(resolve, 400));
          if (isStaleAttempt()) return;
        }
        addLog('Requesting Web Serial port access...', 'info');
        const port = await (navigator as any).serial.requestPort({
          allowedBluetoothServiceClassIds: ['00001101-0000-1000-8000-00805f9b34fb'],
        });
        openedPort = port;
        if (isStaleAttempt()) {
          await cleanupOpened();
          return;
        }
        if (port.readable || port.writable) {
          try {
            await port.close();
            if (isStaleAttempt()) return;
            await new Promise((resolve) => setTimeout(resolve, 300));
            if (isStaleAttempt()) return;
          } catch (closeErr) {
            console.warn('Pre-open port close skipped:', closeErr);
          }
        }

        const openOptions = {
          baudRate: 115200,
          dataBits: 8,
          stopBits: 1,
          parity: 'none',
          flowControl: 'none',
        };
        const maxOpenAttempts = 3;
        let lastOpenError: any = null;
        for (let attempt = 1; attempt <= maxOpenAttempts; attempt++) {
          if (isStaleAttempt()) {
            await cleanupOpened();
            return;
          }
          try {
            addLog(
              attempt === 1
                ? 'Opening Serial port at 115200 baud...'
                : `Retrying Serial port open (attempt ${attempt}/${maxOpenAttempts})...`,
              'info'
            );
            await port.open(openOptions);
            lastOpenError = null;
            break;
          } catch (openErr: any) {
            lastOpenError = openErr;
            const openMsg = String(openErr?.message || '');
            const isRetryable =
              openErr?.name === 'NetworkError' ||
              openErr?.name === 'InvalidStateError' ||
              /failed to open serial port|already open/i.test(openMsg);
            if (!isRetryable || attempt === maxOpenAttempts) {
              throw openErr;
            }
            if (port.readable || port.writable) {
              try {
                await port.close();
              } catch (_) {}
            }
            await new Promise((resolve) => setTimeout(resolve, 700));
          }
        }
        if (lastOpenError) {
          throw lastOpenError;
        }
        if (isStaleAttempt()) {
          await cleanupOpened();
          return;
        }

        const isMac = typeof navigator !== 'undefined' && /Macintosh|Mac OS X/i.test(navigator.userAgent);
        if (!isMac) {
          try {
            await port.setSignals({ dataTerminalReady: true, requestToSend: true });
          } catch (sigErr) {
            console.warn('Failed to set serial control signals:', sigErr);
          }
          if (isStaleAttempt()) {
            await cleanupOpened();
            return;
          }
        }

        const reader = port.readable.getReader();
        openedReader = reader;
        const decoder = new TextDecoder();
        const writer = port.writable.getWriter();
        openedWriter = writer;
        const encoder = new TextEncoder();
        let writeQueue: Promise<void> = Promise.resolve();
        let isDisconnecting = false;
        let readLoopPromise: Promise<void> = Promise.resolve();

        activeConnection.current = {
          send: async (data: string) => {
            const nextWrite = writeQueue.then(async () => {
              await writer.write(encoder.encode(data));
            });
            writeQueue = nextWrite.catch(() => {});
            await nextWrite;
          },
          disconnect: async () => {
            if (isDisconnecting) return;
            isDisconnecting = true;
            if (handshakeTimeoutRef.current) {
              clearTimeout(handshakeTimeoutRef.current);
              handshakeTimeoutRef.current = null;
            }
            if (fallbackQueryRef.current) {
              clearTimeout(fallbackQueryRef.current);
              fallbackQueryRef.current = null;
            }
            try {
              await reader.cancel();
            } catch (e) {}
            try {
              await readLoopPromise;
            } catch (e) {}
            try {
              reader.releaseLock();
            } catch (e) {}
            try {
              await writer.close();
            } catch (e) {
            } finally {
              try {
                writer.releaseLock();
              } catch (err) {}
            }
            try {
              await port.close();
            } catch (e) {
              console.log('Error closing serial port', e);
            }
            setConnectionStatus('disconnected');
          },
        };
        // Ownership transferred to activeConnection.current
        openedPort = null;
        openedReader = null;
        openedWriter = null;

        setConnectionStatus('connected');
        addLog('Web Serial connection established successfully!', 'success');
        setIsLoadingScripts(true);

        if (handshakeTimeoutRef.current) clearTimeout(handshakeTimeoutRef.current);
        handshakeTimeoutRef.current = setTimeout(() => {
          addLog('Handshake timeout: No response from Gigi. Disconnecting...', 'error');
          setConnectionError('Handshake timeout. Verify robot is on, bt_listener.py is running, and Bluetooth is connected.');
          disconnectFromGigi();
        }, isMac ? 9000 : 6000);

        if (fallbackQueryRef.current) clearTimeout(fallbackQueryRef.current);
        fallbackQueryRef.current = setTimeout(() => {
          sendRawCommand('STATUS');
          sendRawCommand('LIST');
          sendRawCommand('CALIB_GET');
        }, isMac ? 2200 : 800);

        readLoopPromise = (async () => {
          let unexpectedEof = false;
          try {
            while (true) {
              const { value, done } = await reader.read();
              if (done) {
                if (!isDisconnecting) {
                  unexpectedEof = true;
                }
                break;
              }
              if (value) {
                const chunk = decoder.decode(value);
                handleIncomingData(chunk);
              }
            }
          } catch (e: any) {
            if (!isDisconnecting) {
              addLog(`Serial read error: ${e.message}`, 'error');
              disconnectFromGigi();
            }
          } finally {
            try {
              reader.releaseLock();
            } catch (err) {}
            if (unexpectedEof && !isDisconnecting) {
              addLog('Bluetooth serial connection closed by Gigi.', 'info');
              disconnectFromGigi();
            }
          }
        })();
      } catch (e: any) {
        await cleanupOpened();
        if (isStaleAttempt()) return;
        setConnectionStatus('disconnected');
        const errMsg = String(e?.message || '');
        const isCancelled = e?.name === 'NotFoundError' || errMsg.includes('No port selected');
        const isOpenFailed =
          e?.name === 'NetworkError' || /failed to open serial port/i.test(errMsg);
        const friendlyError = isCancelled
          ? 'Connection cancelled: No device was selected.'
          : isOpenFailed && typeof navigator !== 'undefined' && /Macintosh|Mac OS X/i.test(navigator.userAgent)
            ? 'Failed to open the Bluetooth serial port on this Mac. Close other tabs/apps using the robot, then in System Settings → Bluetooth click ⓘ next to the robot → Forget This Device, turn Bluetooth off/on, pair again and pick the robot (not "Bluetooth-Incoming-Port"). If the robot is on Wi-Fi you can also use "Connect over Wi-Fi" below.'
          : isOpenFailed
            ? 'Failed to open Bluetooth serial port. On Windows, try selecting the other "Standard Serial over Bluetooth link" COM port (Outgoing, not Incoming). If this computer connected to this Gigi previously, remove/forget the robot in your OS Bluetooth settings and pair it again; otherwise verify Gigi is on and not connected to another tab or computer.'
            : errMsg || 'Failed to connect via Web Serial.';
        setConnectionError(friendlyError);
        addLog(`Web Serial link failed: ${friendlyError}`, 'error');
      }
    } else {
      if (!RNBluetoothClassic) {
        setConnectionStatus('disconnected');
        Alert.alert('Error', 'Bluetooth module is not configured.');
        return;
      }
      if (!selectedBtDevice) {
        setConnectionStatus('disconnected');
        Alert.alert('Error', 'Please select a Bluetooth device first.');
        return;
      }

      try {
        addLog(`Pairing with Bluetooth device: ${selectedBtDevice.name}...`, 'info');
        const isConnected = await RNBluetoothClassic.connectToDevice(selectedBtDevice.address);

        if (isConnected) {
          setConnectionStatus('connected');
          addLog('Bluetooth linked successfully!', 'success');

          const subscription = isConnected.onDataReceived((event: any) => {
            handleIncomingData(event.data + '\n');
          });

          btSubscription.current = subscription;
          activeConnection.current = {
            send: async (data: string) => {
              await RNBluetoothClassic.writeToDevice(selectedBtDevice.address, data);
            },
            disconnect: () => {
              if (btSubscription.current) {
                btSubscription.current.remove();
                btSubscription.current = null;
              }
              RNBluetoothClassic.disconnectFromDevice(selectedBtDevice.address);
            },
          };

          setIsLoadingScripts(true);
          setTimeout(() => {
            sendRawCommand('STATUS');
            sendRawCommand('LIST');
            sendRawCommand('CALIB_GET');
          }, 800);
        } else {
          setConnectionStatus('disconnected');
          setConnectionError('Connection refused by Gigi.');
          addLog('Bluetooth link failed.', 'error');
        }
      } catch (e: any) {
        setConnectionStatus('disconnected');
        setConnectionError(e.message);
        addLog(`Bluetooth link error: ${e.message}`, 'error');
      }
    }
  };

  // --- Wi-Fi (WebSocket) link -------------------------------------------------
  // Alternative to Bluetooth: talks to the robot daemon's existing WebSocket
  // listener (port 5007) with the same newline-delimited JSON protocol.
  const connectToGigiWifi = async (rawHost: string) => {
    const host = (rawHost || '').trim().replace(/^wss?:\/\//i, '').replace(/\/.*$/, '');
    if (!host) {
      setConnectionError('Enter the robot\'s IP address (shown in the Wi-Fi panel or your router).');
      return;
    }
    try {
      if (typeof localStorage !== 'undefined') localStorage.setItem('guider_robot_host', host);
    } catch {}
    const attemptId = ++connectionAttemptIdRef.current;
    const isStaleAttempt = () => connectionAttemptIdRef.current !== attemptId;
    const url = `ws://${/:\d+$/.test(host) ? host : `${host}:5007`}`;
    setConnectionError(null);
    setConnectionStatus('connecting');
    addLog(`Initiating WI-FI link to ${url}...`, 'info');

    let ws: any;
    try {
      ws = new (globalThis as any).WebSocket(url);
    } catch (e: any) {
      setConnectionStatus('disconnected');
      setConnectionError(`Invalid robot address: ${e?.message || url}`);
      return;
    }
    let opened = false;
    let isDisconnecting = false;
    const openTimer = setTimeout(() => {
      if (!opened) {
        try { ws.close(); } catch {}
      }
    }, 6000);

    ws.onopen = () => {
      clearTimeout(openTimer);
      if (isStaleAttempt()) {
        try { ws.close(); } catch {}
        return;
      }
      opened = true;
      activeConnection.current = {
        send: async (data: string) => {
          if (ws.readyState !== 1) throw new Error('Wi-Fi link is not open');
          ws.send(data);
        },
        disconnect: async () => {
          if (isDisconnecting) return;
          isDisconnecting = true;
          if (handshakeTimeoutRef.current) {
            clearTimeout(handshakeTimeoutRef.current);
            handshakeTimeoutRef.current = null;
          }
          if (fallbackQueryRef.current) {
            clearTimeout(fallbackQueryRef.current);
            fallbackQueryRef.current = null;
          }
          try { ws.close(); } catch {}
          setConnectionStatus('disconnected');
        },
      };
      setConnectionStatus('connected');
      addLog('Wi-Fi connection established successfully!', 'success');
      setIsLoadingScripts(true);
      if (handshakeTimeoutRef.current) clearTimeout(handshakeTimeoutRef.current);
      handshakeTimeoutRef.current = setTimeout(() => {
        addLog('Handshake timeout: No response from the robot over Wi-Fi. Disconnecting...', 'error');
        setConnectionError('Handshake timeout over Wi-Fi. Check that gigi-bluetooth.service is running on the robot.');
        disconnectFromGigi();
      }, 6000);
      if (fallbackQueryRef.current) clearTimeout(fallbackQueryRef.current);
      fallbackQueryRef.current = setTimeout(() => {
        sendRawCommand('STATUS');
        sendRawCommand('LIST');
        sendRawCommand('CALIB_GET');
      }, 500);
    };
    ws.onmessage = (event: any) => {
      if (isStaleAttempt()) return;
      handleIncomingData(typeof event.data === 'string' ? event.data : String(event.data));
    };
    ws.onclose = () => {
      clearTimeout(openTimer);
      if (isStaleAttempt()) return;
      if (!opened) {
        setConnectionStatus('disconnected');
        const msg = `Could not reach the robot at ${url}. Make sure the robot and this computer are on the same Wi-Fi network and the IP address is correct.`;
        setConnectionError(msg);
        addLog(`Wi-Fi link failed: ${msg}`, 'error');
      } else if (!isDisconnecting) {
        addLog('Wi-Fi connection closed by the robot.', 'info');
        disconnectFromGigi();
      }
    };
    ws.onerror = () => {
      // onclose follows with the user-facing message.
    };
  };

  const disconnectFromGigi = () => {
    connectionAttemptIdRef.current += 1;
    if (handshakeTimeoutRef.current) {
      clearTimeout(handshakeTimeoutRef.current);
      handshakeTimeoutRef.current = null;
    }
    if (fallbackQueryRef.current) {
      clearTimeout(fallbackQueryRef.current);
      fallbackQueryRef.current = null;
    }
    if (btRepairPatchTimerRef.current) {
      clearTimeout(btRepairPatchTimerRef.current);
      btRepairPatchTimerRef.current = null;
    }
    if (btRepairPatchTimeoutRef.current) {
      clearTimeout(btRepairPatchTimeoutRef.current);
      btRepairPatchTimeoutRef.current = null;
    }
    btRepairPatchAttemptedRef.current = false;
    btRepairPatchInFlightRef.current = false;
    btRepairPatchActiveRef.current = false;
    btRepairPatchOutputRef.current = '';
    btSshEnabledRef.current = false;
    userDesiredBtSshRef.current = false;
    btRepairNeedSshEnableRef.current = false;
    btRepairNeedSshRestoreOffRef.current = false;
    btReloadCommandInFlightRef.current = false;
    setBtReloadNeeded(false);
    setIsRestartingRobotBt(false);
    if (activeConnection.current) {
      const conn = activeConnection.current;
      activeConnection.current = null;
      const closePromise = Promise.resolve(conn.disconnect())
        .catch(() => {})
        .finally(() => {
          if (pendingDisconnectRef.current === closePromise) {
            pendingDisconnectRef.current = null;
          }
        });
      pendingDisconnectRef.current = closePromise;
    }
    setConnectionStatus('disconnected');
    connectedBtNameRef.current = null;
    setConnectedBtName(null);
    setScripts([]);
    setSelectedScript(null);
    setIsRunning(false);
    setRunningScriptInfo(null);
    setIsLoadingScripts(false);
    setIsRobotCalibrated(null);
    setMotorCalibration(null);
    setCalibrationStatusInfo(null);
    setIsSavingCalibration(false);
    setIsTestingGesture(false);
    setActiveGestureName(null);
    setBtSshStatus(null);
    setIsTogglingHotspot(false);
    setIsTogglingBtSsh(false);
    addLog('Disconnected from Gigi.', 'info');
  };

  const handlePing = () => {
    setIsLoadingScripts(true);
    sendRawCommand('STATUS');
    sendRawCommand('LIST');
    sendRawCommand('CALIB_GET');
  };

  const handleFetchCalibration = () => {
    sendJsonCommand({ command: 'calib_get' });
  };

  const handleMoveChannelPwm = (channel: number, pwm: number, joint?: MotorJointName) => {
    sendJsonCommand({ command: 'calib_move', channel, pwm, joint });
  };

  const handleWiggleChannel = (channel: number, basePwm: number = 300) => {
    sendJsonCommand({ command: 'calib_wiggle', channel, pwm: basePwm, delta: 20 });
  };

  const handleScanChannels = () => {
    setIsScanningChannels(true);
    setScanProgressChannel(0);
    setChannelScanResult(null);
    sendJsonCommand({ command: 'calib_scan' });
  };

  const handleHomeMotors = (customMotors?: MotorCalibrationMap) => {
    sendJsonCommand({ command: 'calib_home', motors: customMotors });
  };

  const handleReleaseMotors = () => {
    sendJsonCommand({ command: 'calib_release' });
  };

  const handleTestGesture = (gestureName: string, customMotors?: MotorCalibrationMap) => {
    setIsTestingGesture(true);
    setActiveGestureName(gestureName);
    sendJsonCommand({ command: 'calib_test_gesture', gesture: gestureName, motors: customMotors });
  };

  const handleSaveCalibration = (motors: MotorCalibrationMap) => {
    setIsSavingCalibration(true);
    sendJsonCommand({ command: 'calib_save', motors });
  };

  const handleRunVoiceCalibrationWizard = () => {
    Alert.alert(
      'Voice Calibration Wizard',
      'Run the voice-guided motor calibration script on Gigi? Gigi will speak instructions and listen through the microphone. Please ensure the robot has physical clearance.',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Start Voice Wizard',
          onPress: () => {
            addLog('Requesting voice motor calibration wizard...', 'info');
            sendRawCommand('CALIBRATE');
          },
        },
      ]
    );
  };

  const handleCalibrateMotors = () => {
    setActiveTab('calibration');
    if (connectionStatus === 'connected') {
      handleFetchCalibration();
    }
  };

  const handleRunScript = () => {
    const scriptToRun = customScript.trim() || selectedScript;
    if (!scriptToRun) {
      Alert.alert('Error', 'Please select a script or write a name manually.');
      return;
    }
    if (isRobotCalibrated === false && scriptToRun !== 'calibrate_motors.py' && scriptToRun !== 'calibrate') {
      Alert.alert(
        'Calibration Required',
        'Robot motors are NOT calibrated! For safety and to prevent mechanical damage to servos, motor movements are locked out until calibration is performed.\n\nWould you like to run calibration now?',
        [
          { text: 'Cancel', style: 'cancel' },
          { text: 'Calibrate Now', onPress: handleCalibrateMotors },
        ]
      );
      return;
    }
    sendRawCommand(`RUN ${scriptToRun}`);
  };

  const handleStopScript = () => {
    sendRawCommand('STOP');
  };

  // Guide Mode handlers
  const isGuideRunning =
    isRunning && !!runningScriptInfo && String(runningScriptInfo.name || '').replace('.py', '') === 'guide_mode';

  const handleGuideRefresh = () => {
    sendJsonCommand({ command: 'guide_status' });
  };

  const handleStartGuide = (target?: string) => {
    if (isRobotCalibrated === false) {
      Alert.alert(
        'Calibration Required',
        'Guide mode uses the arm servos for the pat. Please calibrate the motors first.',
        [
          { text: 'Cancel', style: 'cancel' },
          { text: 'Calibrate Now', onPress: handleCalibrateMotors },
        ]
      );
      return;
    }
    pendingGuideTargetRef.current = target && target.trim() ? target.trim() : null;
    setGuideFrame(null);
    setGuideCameraOn(false);
    setGuideTranscript([]);
    setGuideStatus(null);
    setGuideEvents([]);
    sendJsonCommand({ command: 'run', name: 'guide_mode' });
    setTimeout(() => sendSilentJsonCommand({ command: 'guide_status' }), 4000);
  };

  const handleGuideControl = (action: string, extra: Record<string, any> = {}) => {
    sendJsonCommand({ command: 'guide_control', action, ...extra });
    if (action === 'text' && extra.text && !isGuideRunning) {
      addLog('Start guide mode first to talk to Gigi.', 'error');
    }
  };

  // --- Install the Guide Mode update on the robot over Bluetooth -------------
  const runRobotShell = (cmd: string, timeoutMs = 60000): Promise<any> => {
    const once = () =>
      new Promise<any>((resolve) => {
        if (!activeConnection.current) {
          resolve({ success: false, returncode: -1, output: '', error: 'Not connected to the robot.' });
          return;
        }
        const trimmed = cmd.trim();
        const timer = setTimeout(() => {
          if (shellWaiterRef.current?.cmd === trimmed) shellWaiterRef.current = null;
          resolve({ success: false, returncode: -1, output: '', error: 'Timed out waiting for the robot.' });
        }, timeoutMs);
        shellWaiterRef.current = { cmd: trimmed, resolve, timer };
        void sendSilentJsonCommand({ command: 'bt_shell', cmd: trimmed });
      });
    return (async () => {
      for (let attempt = 0; attempt < 15; attempt++) {
        const res = await once();
        if (!res.success && /Another command is still running/i.test(res.error || '')) {
          await new Promise((r) => setTimeout(r, 2000));
          continue;
        }
        return res;
      }
      return { success: false, returncode: -1, output: '', error: 'The robot terminal stayed busy.' };
    })();
  };

  const ensureRobotShell = async (): Promise<boolean> => {
    if (btSshEnabledRef.current) return true;
    userDesiredBtSshRef.current = true;
    void sendSilentJsonCommand({ command: 'bt_ssh', enabled: true });
    for (let i = 0; i < 60; i++) {
      await new Promise((r) => setTimeout(r, 250));
      if (btSshEnabledRef.current) return true;
    }
    return btSshEnabledRef.current;
  };

  const handleInstallRobotUpdate = async () => {
    if (!activeConnection.current || robotUpdate?.running) return;
    setRobotUpdate({ running: true, pct: 0, text: 'Starting…' });
    addLog('Installing the Guide Mode update on the robot over Bluetooth…', 'info');
    try {
      const mod = await import('./src/update/robotUpdate');
      const ok = await mod.runRobotUpdate({
        runShell: runRobotShell,
        ensureShell: ensureRobotShell,
        progress: (pct: number, text: string) =>
          setRobotUpdate({ running: pct >= 0 && pct < 100, pct: Math.max(0, pct), text }),
        log: (text: string, type: any = 'info') => addLog(text, type),
      });
      if (ok) {
        addLog('Guide Mode update installed. The robot service is restarting – reconnect in ~30 s.', 'success');
        setGuideNeedsUpdate(false);
      }
    } catch (e: any) {
      setRobotUpdate({ running: false, pct: 0, text: `Update failed: ${e?.message || e}` });
      addLog(`Robot update failed: ${e?.message || e}`, 'error');
    }
  };

  const handleInstallVisionModel = async () => {
    if (!activeConnection.current || robotUpdate?.running) return;
    setRobotUpdate({ running: true, pct: 0, text: 'Starting…' });
    addLog('Installing the Guide vision model on the robot over Bluetooth (about 10 MB)…', 'info');
    try {
      const mod = await import('./src/update/robotUpdate');
      await mod.runModelInstall({
        runShell: runRobotShell,
        ensureShell: ensureRobotShell,
        progress: (pct: number, text: string) =>
          setRobotUpdate({ running: pct >= 0 && pct < 100, pct: Math.max(0, pct), text }),
        log: (text: string, type: any = 'info') => addLog(text, type),
      });
      void sendSilentJsonCommand({ command: 'guide_status' });
    } catch (e: any) {
      setRobotUpdate({ running: false, pct: 0, text: `Update failed: ${e?.message || e}` });
      addLog(`Model install failed: ${e?.message || e}`, 'error');
    }
  };

  const handleGuideCamera = (enabled: boolean) => {
    setGuideCameraOn(enabled);
    if (!enabled) setGuideFrame(null);
    sendJsonCommand({ command: 'guide_control', action: 'camera', enabled, interval: 1.0 });
  };

  const handleHeadsetRefresh = () => {
    void sendSilentJsonCommand({ command: 'headset_status' });
  };
  const handleHeadsetScan = () => {
    setHeadsetBusy('scan');
    setHeadsetMessage('Scanning for about 12 seconds… (AirPods: lid open, hold the case button until the light flashes white)');
    sendJsonCommand({ command: 'headset_scan', seconds: 12 });
  };
  const handleHeadsetConnect = (mac: string, mode: 'talk' | 'listen', mirror: boolean) => {
    setHeadsetBusy('connect');
    setHeadsetMessage('Pairing and connecting…');
    sendJsonCommand({ command: 'headset_connect', mac, mode, mirror });
  };
  const handleHeadsetSet = (patch: Record<string, any>) => {
    sendJsonCommand({ command: 'headset_set', ...patch });
  };
  const handleHeadsetRepair = () => {
    setHeadsetBusy('repair');
    setHeadsetMessage('Starting AirPods support on the robot…');
    sendJsonCommand({ command: 'headset_repair' });
  };
  const handleHeadsetTest = () => {
    setHeadsetBusy('test');
    setHeadsetMessage('Playing a test sound on the AirPods…');
    sendJsonCommand({ command: 'headset_test' });
  };
  const handleHeadsetMicTest = () => {
    setHeadsetBusy('mic');
    setHeadsetMessage('Recording 4 seconds from the AirPods microphone – say something now…');
    sendJsonCommand({ command: 'headset_mic_test' });
  };
  const handleHeadsetDisconnect = () => {
    setHeadsetBusy('disconnect');
    sendJsonCommand({ command: 'headset_disconnect' });
  };
  const handleInstallHeadsetSupport = async () => {
    if (!activeConnection.current || robotUpdate?.running) return;
    setRobotUpdate({ running: true, pct: 0, text: 'Starting…' });
    addLog('Installing AirPods / headset support on the robot over Bluetooth…', 'info');
    try {
      const mod = await import('./src/update/robotUpdate');
      await mod.runHeadsetSupportInstall({
        runShell: runRobotShell,
        ensureShell: ensureRobotShell,
        progress: (pct: number, text: string) =>
          setRobotUpdate({ running: pct >= 0 && pct < 100, pct: Math.max(0, pct), text }),
        log: (text: string, type: any = 'info') => addLog(text, type),
      });
      handleHeadsetRefresh();
    } catch (e: any) {
      setRobotUpdate({ running: false, pct: 0, text: `Update failed: ${e?.message || e}` });
    }
  };

  const handleSaveGuideConfig = (config: Record<string, any>) => {
    sendJsonCommand({ command: 'guide_config', config });
  };

  // Planner Methods
  const handleUpdateMeta = (key: string, value: string) => {
    setCurrentPlan((prev: any) => ({
      ...prev,
      [key]: value,
    }));
  };

  const handleUpdateStep = (index: number, key: string, value: any) => {
    setCurrentPlan((prev: any) => {
      const newSteps = [...prev.steps];
      if (key === 'suggested_topics') {
        newSteps[index] = {
          ...newSteps[index],
          [key]: typeof value === 'string' ? value.split(',').map((t: string) => t.trim()) : value,
        };
      } else {
        newSteps[index] = {
          ...newSteps[index],
          [key]: value,
        };
      }
      return { ...prev, steps: newSteps };
    });
  };

  const handleAddStep = () => {
    setCurrentPlan((prev: any) => ({
      ...prev,
      steps: [
        ...prev.steps,
        {
          step_type: 'canned',
          sub_steps: [
            {
              text: 'Hello class!',
              facial: '[smile]',
              movement: '[wave]',
              image_filename: '',
              image_prompt: '',
              image_url: '',
            },
          ],
        },
      ],
    }));
  };

  const handleRemoveStep = (index: number) => {
    setCurrentPlan((prev: any) => ({
      ...prev,
      steps: prev.steps.filter((_: any, i: number) => i !== index),
    }));
  };

  const handleChangeStepType = (index: number, type: 'canned' | 'open') => {
    setCurrentPlan((prev: any) => {
      const newSteps = [...prev.steps];
      if (type === 'canned') {
        newSteps[index] = {
          step_type: 'canned',
          sub_steps: [
            {
              text: 'Let us begin!',
              facial: '[smile]',
              movement: '[nod]',
              image_filename: '',
              image_prompt: '',
              image_url: '',
            },
          ],
        };
      } else {
        newSteps[index] = {
          step_type: 'open',
          goal: 'Interactive discussion with students',
          suggested_topics: ['Topic 1', 'Topic 2'],
          closing_condition: 'After 2-3 students share their ideas',
          robot_script: 'Who would like to share their thoughts?',
          image_filename: '',
          image_prompt: '',
          image_url: '',
        };
      }
      return { ...prev, steps: newSteps };
    });
  };

  const handleAddSubStep = (stepIndex: number) => {
    setCurrentPlan((prev: any) => {
      const newSteps = [...prev.steps];
      newSteps[stepIndex] = {
        ...newSteps[stepIndex],
        sub_steps: [
          ...(newSteps[stepIndex].sub_steps || []),
          {
            text: 'Continuing our activity...',
            facial: '[neutral]',
            movement: '[home]',
            image_filename: '',
            image_prompt: '',
            image_url: '',
          },
        ],
      };
      return { ...prev, steps: newSteps };
    });
  };

  const handleUpdateSubStep = (stepIndex: number, subIndex: number, key: string, value: any) => {
    setCurrentPlan((prev: any) => {
      const newSteps = [...prev.steps];
      const newSubSteps = [...newSteps[stepIndex].sub_steps];
      newSubSteps[subIndex] = {
        ...newSubSteps[subIndex],
        [key]: value,
      };
      newSteps[stepIndex] = {
        ...newSteps[stepIndex],
        sub_steps: newSubSteps,
      };
      return { ...prev, steps: newSteps };
    });
  };

  const handleRemoveSubStep = (stepIndex: number, subIndex: number) => {
    setCurrentPlan((prev: any) => {
      const newSteps = [...prev.steps];
      newSteps[stepIndex] = {
        ...newSteps[stepIndex],
        sub_steps: newSteps[stepIndex].sub_steps.filter((_: any, i: number) => i !== subIndex),
      };
      return { ...prev, steps: newSteps };
    });
  };

  const getPlanImages = () => {
    if (!currentPlan) return [];
    const images: any[] = [];
    (currentPlan.steps || []).forEach((step: any, stepIndex: number) => {
      if (step.step_type === 'canned') {
        (step.sub_steps || []).forEach((subStep: any, subStepIndex: number) => {
          const facial = subStep.facial || '';
          if (facial.includes('[image:') || subStep.image_filename || subStep.image_prompt) {
            let filename = subStep.image_filename || '';
            if (!filename && facial.includes('[image:')) {
              const match = facial.match(/\[image:(.+?)\]/);
              if (match) filename = match[1];
            }
            if (filename || subStep.image_prompt) {
              images.push({
                stepIndex,
                subStepIndex,
                filename: filename || 'image.png',
                prompt: subStep.image_prompt || '',
                url: subStep.image_url || '',
                key: `step-${stepIndex}-sub-${subStepIndex}`,
              });
            }
          }
        });
      } else if (step.step_type === 'open') {
        if (step.image_filename || step.image_prompt) {
          images.push({
            stepIndex,
            filename: step.image_filename || 'image.png',
            prompt: step.image_prompt || '',
            url: step.image_url || '',
            key: `step-${stepIndex}`,
          });
        }
      }
    });
    return images;
  };

  const generateImageFor = async (imageKey: { stepIndex: number; subStepIndex?: number; prompt: string; filename: string }) => {
    const { stepIndex, subStepIndex, prompt, filename } = imageKey;
    const uniqueKey = subStepIndex !== undefined ? `step-${stepIndex}-sub-${subStepIndex}` : `step-${stepIndex}`;
    if (generatingImages[uniqueKey]) return;

    setGeneratingImages((prev) => ({ ...prev, [uniqueKey]: true }));
    addLog(`DALL-E request queued for image: "${filename}" (${selectedImageSize})`, 'info');

    try {
      const isGptImage = AZURE_OPENAI_CONFIG.dalleDeploymentName.includes('gpt-image');
      const apiVersion = isGptImage
        ? AZURE_OPENAI_CONFIG.apiVersion || '2025-04-01-preview'
        : '2024-02-01';
      const imageSize = isGptImage && selectedImageSize !== '1024x1024'
        ? '1024x1024'
        : selectedImageSize;
      const endpoint = `${AZURE_OPENAI_CONFIG.endpoint}/openai/deployments/${AZURE_OPENAI_CONFIG.dalleDeploymentName}/images/generations?api-version=${apiVersion}`;
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'api-key': decryptedApiKey || (AZURE_OPENAI_CONFIG as any).apiKey || '',
        },
        body: JSON.stringify({
          prompt: prompt,
          n: 1,
          size: imageSize,
          ...(!isGptImage ? { response_format: 'b64_json' } : {}),
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`DALL-E HTTP ${response.status}: ${errorText}`);
      }

      const resData = await response.json();
      const b64 = resData.data[0].b64_json;
      const dataUri = `data:image/png;base64,${b64}`;

      imageBase64Cache.current[filename] = b64;

      setCurrentPlan((prev: any) => {
        const newSteps = [...prev.steps];
        if (subStepIndex !== undefined) {
          const subSteps = [...newSteps[stepIndex].sub_steps];
          subSteps[subStepIndex] = {
            ...subSteps[subStepIndex],
            image_url: dataUri,
          };
          newSteps[stepIndex] = { ...newSteps[stepIndex], sub_steps: subSteps };
        } else {
          newSteps[stepIndex] = {
            ...newSteps[stepIndex],
            image_url: dataUri,
          };
        }
        return { ...prev, steps: newSteps };
      });
      addLog(`Image generated successfully: "${filename}"`, 'success');
      emitUsageEvent('generate_image', `${filename} (${selectedImageSize})`);
    } catch (err: any) {
      addLog(`Image generation failed: ${err.message}`, 'error');
      Alert.alert('Image Error', err.message);
    } finally {
      setGeneratingImages((prev) => ({ ...prev, [uniqueKey]: false }));
    }
  };

  const generateAllImages = async () => {
    const images = getPlanImages().filter((img) => !img.url);
    if (images.length === 0) {
      Alert.alert('Done', 'All images have already been generated!');
      return;
    }
    setIsGeneratingAll(true);
    for (const img of images) {
      await generateImageFor(img);
    }
    setIsGeneratingAll(false);
  };

  const generateActivityPlan = async () => {
    if (!activityPrompt.trim()) {
      Alert.alert('Empty Description', 'Please provide a description of the classroom activity.');
      return;
    }
    setIsGeneratingPlan(true);
    addLog(`Synthesizing classroom activity: "${activityPrompt.substring(0, 40)}..."`, 'info');

    try {
      const systemPrompt = `You are an expert pedagogy and robotics activity designer for "Gigi", a social educational robot.
Generate a structured classroom activity plan based on the teacher's request.
Return strictly valid JSON conforming to this structure:
{
  "activity_title": "String",
  "topic": "String",
  "grade_level": "String",
  "target_audience": "String",
  "learning_goals": ["Goal 1", "Goal 2"],
  "approximate_duration": "String",
  "number_of_students": "String",
  "steps": [
    {
      "step_type": "canned",
      "sub_steps": [
        {
          "text": "Exact words Gigi should speak.",
          "facial": "[smile]",
          "movement": "[wave]",
          "image_filename": "",
          "image_prompt": "",
          "image_url": ""
        }
      ]
    },
    {
      "step_type": "open",
      "goal": "Interactive goal description",
      "suggested_topics": ["Topic 1", "Topic 2"],
      "closing_condition": "Explicit condition to advance",
      "robot_script": "Initial words Gigi speaks.",
      "image_filename": "",
      "image_prompt": "",
      "image_url": ""
    }
  ]
}`;

      const response = await fetch(
        `${AZURE_OPENAI_CONFIG.endpoint}/openai/deployments/${AZURE_OPENAI_CONFIG.deploymentName}/chat/completions?api-version=${AZURE_OPENAI_CONFIG.apiVersion}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'api-key': decryptedApiKey || (AZURE_OPENAI_CONFIG as any).apiKey || '',
          },
          body: JSON.stringify({
            messages: [
              { role: 'system', content: systemPrompt },
              { role: 'user', content: `Activity Description: ${activityPrompt}` },
            ],
            temperature: 0.7,
            response_format: { type: 'json_object' },
            user: loggedInGroupId || 'anonymous',
          }),
        }
      );

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`HTTP ${response.status}: ${errorText}`);
      }

      const responseData = await response.json();
      const parsedPlan = JSON.parse(responseData.choices[0].message.content);
      parsedPlan.target_audience = parsedPlan.target_audience || parsedPlan.grade_level || '';
      imageBase64Cache.current = {};
      setCurrentPlan(parsedPlan);
      setPlannedFolder(null);
      addLog(`Plan generated successfully: "${parsedPlan.activity_title}"`, 'success');
      emitUsageEvent('generate_plan', parsedPlan.activity_title || activityPrompt.substring(0, 60));
    } catch (err: any) {
      addLog(`LLM Synthesis failed: ${err.message}`, 'error');
      Alert.alert('Synthesis Error', err.message);
    } finally {
      setIsGeneratingPlan(false);
    }
  };

  const savePlanToRobot = async () => {
    if (!currentPlan) {
      Alert.alert('No Plan', 'Please generate or load an activity plan first.');
      return;
    }
    if (connectionStatus !== 'connected' || !activeConnection.current) {
      Alert.alert('Disconnected', 'Please connect to Gigi before saving the plan.');
      return;
    }

    setIsSavingPlan(true);
    addLog(`Deploying plan: "${currentPlan.activity_title}" to Gigi...`, 'info');

    try {
      const timestamp = new Date().toISOString().replace(/[-:T.]/g, '').substring(0, 14);
      const sanitizedTitle = currentPlan.activity_title
        .toLowerCase()
        .replace(/[^a-z0-9]/g, '_')
        .replace(/_{2,}/g, '_')
        .substring(0, 30);
      const folderName = `activity_plan_${timestamp}_${sanitizedTitle}`;

      const cleanedPlanSteps = (currentPlan.steps || []).map((step: any) => {
        const stepCopy = { ...step };
        if (stepCopy.step_type === 'canned') {
          stepCopy.sub_steps = (stepCopy.sub_steps || []).map((subStep: any) => {
            const subStepCopy = { ...subStep };
            delete subStepCopy.image_base64;
            return subStepCopy;
          });
        } else if (stepCopy.step_type === 'open') {
          delete stepCopy.image_base64;
        }
        return stepCopy;
      });

      const cleanedPlan = { ...currentPlan, steps: cleanedPlanSteps };
      const imagesDict = imageBase64Cache.current;

      const saveCommandObj = {
        command: 'save_plan',
        name: folderName,
        plan: cleanedPlan,
        images: imagesDict,
      };

      const payload = JSON.stringify(saveCommandObj);
      await activeConnection.current.send(payload + '\n');
      addLog(`Plan payload dispatched (${Math.round(payload.length / 1024)} KB). Waiting for confirmation...`, 'info');
      emitUsageEvent('save_plan', currentPlan.activity_title || folderName);
    } catch (e: any) {
      setIsSavingPlan(false);
      addLog(`Deployment failed: ${e.message}`, 'error');
      Alert.alert('Error', `Failed to send plan: ${e.message}`);
    }
  };

  const runActivityPlan = () => {
    if (!plannedFolder) {
      Alert.alert('Save Required', 'Please save the plan to Gigi before running.');
      return;
    }
    if (isRobotCalibrated === false) {
      Alert.alert(
        'Calibration Required',
        'Robot motors are NOT calibrated! For safety and to prevent servo damage, motor movements are locked until calibration is completed.\n\nWould you like to run calibration now?',
        [
          { text: 'Cancel', style: 'cancel' },
          { text: 'Calibrate Now', onPress: handleCalibrateMotors },
        ]
      );
      return;
    }
    sendRawCommand(`RUN ${plannedFolder}`);
  };

  // Interaction Designer Methods
  const generateCustomInteraction = async () => {
    if (!interactionPrompt.trim()) {
      Alert.alert('Empty Input', 'Please describe the interaction or game logic.');
      return;
    }
    setIsGeneratingInteraction(true);
    addLog(`Synthesizing custom interaction: "${interactionPrompt.substring(0, 40)}..."`, 'info');

    try {
      const systemPrompt = `You are an expert conversational interaction designer for the Gigi humanoid robot.
Conform strictly to JSON state machine specification:
{
  "interaction_title": "String",
  "description": "String",
  "initial_state": "String",
  "variables": { "key": "value" },
  "states": {
    "state_name": {
      "actions": [
        { "type": "say", "text": "Speech", "movement": "nod", "facial": "smile" },
        { "type": "listen", "variable": "var_name" }
      ],
      "transitions": [
        { "condition": "Python condition", "target": "next_state" },
        { "target": "fallback_state" }
      ]
    }
  }
}`;

      const response = await fetch(
        `${AZURE_OPENAI_CONFIG.endpoint}/openai/deployments/${AZURE_OPENAI_CONFIG.deploymentName}/chat/completions?api-version=${AZURE_OPENAI_CONFIG.apiVersion}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'api-key': decryptedApiKey || (AZURE_OPENAI_CONFIG as any).apiKey || '',
          },
          body: JSON.stringify({
            messages: [
              { role: 'system', content: systemPrompt },
              { role: 'user', content: interactionPrompt },
            ],
            temperature: 0.2,
            response_format: { type: 'json_object' },
            user: loggedInGroupId || 'anonymous',
          }),
        }
      );

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`LLM HTTP ${response.status}: ${errorText}`);
      }

      const result = await response.json();
      const parsedJson = JSON.parse(result.choices[0].message.content);
      setCurrentInteraction(parsedJson);
      setPlannedInteractionFolder(null);
      addLog(`Synthesized dynamic interaction: "${parsedJson.interaction_title}" successfully!`, 'success');
      emitUsageEvent(
        'generate_interaction',
        parsedJson.interaction_title || interactionPrompt.substring(0, 60)
      );
    } catch (err: any) {
      addLog(`Synthesis failed: ${err.message}`, 'error');
      Alert.alert('Synthesis Error', err.message);
    } finally {
      setIsGeneratingInteraction(false);
    }
  };

  const saveInteractionToRobot = async () => {
    if (!currentInteraction) {
      Alert.alert('No Interaction', 'Please generate or load an interaction first.');
      return;
    }
    if (connectionStatus !== 'connected' || !activeConnection.current) {
      Alert.alert('Disconnected', 'Please connect to Gigi before saving.');
      return;
    }

    setIsSavingInteraction(true);
    addLog(`Saving interaction: "${currentInteraction.interaction_title || 'Untitled'}" to Gigi...`, 'info');

    try {
      const timestamp = new Date().toISOString().replace(/[-:T.]/g, '').substring(0, 14);
      const sanitizedTitle = (currentInteraction.interaction_title || 'interaction')
        .toLowerCase()
        .replace(/[^a-z0-9]/g, '_')
        .replace(/_{2,}/g, '_')
        .substring(0, 30);
      const folderName = `custom_interaction_${timestamp}_${sanitizedTitle}`;

      const payload = JSON.stringify({
        command: 'save_custom_interaction',
        name: folderName,
        interaction: currentInteraction,
      });

      await activeConnection.current.send(payload + '\n');
      addLog(`Interaction dispatched to robot as "${folderName}".`, 'info');
      emitUsageEvent(
        'save_interaction',
        currentInteraction.interaction_title || folderName
      );
    } catch (e: any) {
      setIsSavingInteraction(false);
      addLog(`Save failed: ${e.message}`, 'error');
      Alert.alert('Error', `Failed to save interaction: ${e.message}`);
    }
  };

  return (
    <View style={styles.container}>
      {/* HUD Bar */}
      <View style={styles.hudBar}>
        <View style={styles.hudTitleContainer}>
          <Text style={styles.hudTitle}>🤖 Guider-We</Text>
          <View style={{ flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginTop: 4 }}>
            <Text style={[styles.hudSubTitle, { marginTop: 0 }]}>Your Interactive Learning Portal</Text>
            {isAuthenticated ? (
              <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
                {loggedInUser ? (
                  <Text
                    style={{
                      fontSize: 12,
                      color: '#5E43F3',
                      fontWeight: '700',
                      backgroundColor: '#F3F0FC',
                      paddingHorizontal: 8,
                      paddingVertical: 2,
                      borderRadius: 8,
                      borderWidth: 1,
                      borderColor: '#D1CCE6',
                    }}
                  >
                    👤 {loggedInUser}
                  </Text>
                ) : null}
                <TouchableOpacity
                  onPress={handleLogout}
                  style={{
                    backgroundColor: '#FFEBEF',
                    paddingHorizontal: 8,
                    paddingVertical: 4,
                    borderRadius: 6,
                    borderWidth: 1,
                    borderColor: '#FFCCD6',
                  }}
                  accessibilityRole="button"
                  focusable={true}
                  accessibilityLabel="Log out and clear saved credentials"
                >
                  <Text style={{ color: '#DE350B', fontSize: 11, fontWeight: '700' }}>🚪 Log Out</Text>
                </TouchableOpacity>
              </View>
            ) : null}
          </View>
        </View>

        {/* Glowing Status Dot & Calibration Indicator */}
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
          <View
            style={[
              styles.statusBadge,
              connectionStatus === 'connected'
                ? styles.statusBadgeConnected
                : connectionStatus === 'connecting'
                ? styles.statusBadgeConnecting
                : styles.statusBadgeDisconnected,
            ]}
          >
            <Animated.View
              style={[
                styles.statusDot,
                connectionStatus === 'connected'
                  ? styles.statusDotConnected
                  : connectionStatus === 'connecting'
                  ? styles.statusDotConnecting
                  : styles.statusDotDisconnected,
                { opacity: pulseAnim },
              ]}
            />
            <Text
              style={[
                styles.statusLabel,
                connectionStatus === 'connected'
                  ? styles.statusLabelConnected
                  : connectionStatus === 'connecting'
                  ? styles.statusLabelConnecting
                  : styles.statusLabelDisconnected,
              ]}
            >
              {connectionStatus === 'connected' ? 'ONLINE' : connectionStatus === 'connecting' ? 'LINKING' : 'OFFLINE'}
            </Text>
          </View>

          {connectionStatus === 'connected' && (
            <TouchableOpacity
              style={[
                styles.statusBadge,
                isRobotCalibrated === true ? styles.statusBadgeCalibrated : styles.statusBadgeUncalibrated,
              ]}
              onPress={handleCalibrateMotors}
              activeOpacity={0.7}
              accessibilityRole="button"
              accessibilityLabel={
                isRobotCalibrated === true
                  ? 'Motors calibrated. Tap to open Motor Calibration Studio.'
                  : 'Motors uncalibrated. Tap to open Motor Calibration Studio.'
              }
            >
              <Text
                style={[
                  styles.statusLabel,
                  isRobotCalibrated === true ? styles.statusLabelCalibrated : styles.statusLabelUncalibrated,
                ]}
              >
                {isRobotCalibrated === true ? '🟢 CALIBRATED' : isRobotCalibrated === false ? '⚠️ UNCALIBRATED' : '⚪ CHECKING'}
              </Text>
            </TouchableOpacity>
          )}
        </View>
      </View>

      {connectionStatus === 'connected' && btReloadNeeded && (
        <View
          style={{
            backgroundColor: '#1E293B',
            borderBottomWidth: 1,
            borderBottomColor: '#F59E0B',
            paddingHorizontal: 16,
            paddingVertical: 10,
            flexDirection: 'row',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 8,
          }}
        >
          <Text style={{ color: '#FDE68A', fontSize: 13, flex: 1, minWidth: 220 }}>
            Bluetooth re-pairing fix staged on Gigi. Restart Gigi Bluetooth now (no power-off needed) so previously paired computers can reconnect.
          </Text>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
            <TouchableOpacity
              onPress={handleRestartRobotBluetooth}
              disabled={isRestartingRobotBt}
              style={{
                backgroundColor: '#F59E0B',
                paddingHorizontal: 12,
                paddingVertical: 6,
                borderRadius: 6,
                opacity: isRestartingRobotBt ? 0.6 : 1,
              }}
              accessibilityRole="button"
              accessibilityLabel="Apply and restart Gigi Bluetooth"
            >
              <Text style={{ color: '#0F172A', fontWeight: '700', fontSize: 12 }}>
                {isRestartingRobotBt ? 'Restarting...' : 'Apply & Restart Gigi Bluetooth'}
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              onPress={() => setBtReloadNeeded(false)}
              style={{
                paddingHorizontal: 8,
                paddingVertical: 6,
              }}
              accessibilityRole="button"
              accessibilityLabel="Dismiss Bluetooth restart banner"
            >
              <Text style={{ color: '#94A3B8', fontSize: 12 }}>Later</Text>
            </TouchableOpacity>
          </View>
        </View>
      )}

      {/* Tab Navigation */}
      <View style={styles.tabContainer}>
        <TouchableOpacity
          style={[styles.tabButton, activeTab === 'console' && styles.tabButtonActive]}
          onPress={() => setActiveTab('console')}
          activeOpacity={0.8}
          accessibilityRole="tab"
          focusable={true}
          accessibilityLabel="Console view tab"
          accessibilityState={{ selected: activeTab === 'console' }}
        >
          <Text style={[styles.tabButtonText, activeTab === 'console' && styles.tabButtonTextActive]}>
            Chat & Manual Control
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabButton, activeTab === 'activities' && styles.tabButtonActive]}
          onPress={() => setActiveTab('activities')}
          activeOpacity={0.8}
          accessibilityRole="tab"
          focusable={true}
          accessibilityLabel="Robot Activities tab"
          accessibilityState={{ selected: activeTab === 'activities' }}
        >
          <Text style={[styles.tabButtonText, activeTab === 'activities' && styles.tabButtonTextActive]}>
            Robot Activities
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabButton, activeTab === 'calibration' && styles.tabButtonActive]}
          onPress={() => {
            setActiveTab('calibration');
            if (connectionStatus === 'connected' && !motorCalibration) {
              handleFetchCalibration();
            }
          }}
          activeOpacity={0.8}
          accessibilityRole="tab"
          focusable={true}
          accessibilityLabel="Motor Calibration Studio tab"
          accessibilityState={{ selected: activeTab === 'calibration' }}
        >
          <Text style={[styles.tabButtonText, activeTab === 'calibration' && styles.tabButtonTextActive]}>
            {isRobotCalibrated === false ? '⚠️ Motor Calibration' : '🦾 Motor Calibration'}
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabButton, activeTab === 'planner' && styles.tabButtonActive]}
          onPress={() => setActiveTab('planner')}
          activeOpacity={0.8}
          accessibilityRole="tab"
          focusable={true}
          accessibilityLabel="Lesson Planner tab"
          accessibilityState={{ selected: activeTab === 'planner' }}
        >
          <Text style={[styles.tabButtonText, activeTab === 'planner' && styles.tabButtonTextActive]}>
            Lesson Planner
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabButton, activeTab === 'interaction' && styles.tabButtonActive]}
          onPress={() => setActiveTab('interaction')}
          activeOpacity={0.8}
          accessibilityRole="tab"
          focusable={true}
          accessibilityLabel="Interaction Designer tab"
          accessibilityState={{ selected: activeTab === 'interaction' }}
        >
          <Text style={[styles.tabButtonText, activeTab === 'interaction' && styles.tabButtonTextActive]}>
            Interaction Designer
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabButton, activeTab === 'guide' && styles.tabButtonActive]}
          onPress={() => {
            setActiveTab('guide');
            if (connectionStatus === 'connected') {
              handleGuideRefresh();
              handleHeadsetRefresh();
            }
          }}
          activeOpacity={0.8}
          accessibilityRole="tab"
          focusable={true}
          accessibilityLabel="Guide Mode tab"
          accessibilityState={{ selected: activeTab === 'guide' }}
        >
          <Text style={[styles.tabButtonText, activeTab === 'guide' && styles.tabButtonTextActive]}>
            🧭 Guide Mode
          </Text>
        </TouchableOpacity>
        {userRole === 'admin' && (
          <TouchableOpacity
            style={[styles.tabButton, activeTab === 'manager' && styles.tabButtonActive]}
            onPress={() => setActiveTab('manager')}
            activeOpacity={0.8}
            accessibilityRole="tab"
            focusable={true}
            accessibilityLabel="User access management tab"
            accessibilityState={{ selected: activeTab === 'manager' }}
          >
            <Text style={[styles.tabButtonText, activeTab === 'manager' && styles.tabButtonTextActive]}>
              Manager Panel
            </Text>
          </TouchableOpacity>
        )}
      </View>

      {/* Tab Views */}
      {activeTab === 'console' ? (
        <ConsoleView
          connectionMode={connectionMode}
          isMobileBrowser={isMobileBrowser}
          connectionStatus={connectionStatus}
          connectionError={connectionError}
          selectedBtDevice={selectedBtDevice}
          setSelectedBtDevice={setSelectedBtDevice}
          sortedBtDevices={sortedBtDevices}
          connectToGigi={connectToGigi}
          connectToGigiWifi={connectToGigiWifi}
          disconnectFromGigi={disconnectFromGigi}
          logFilter={logFilter}
          setLogFilter={setLogFilter}
          handleClearLogs={handleClearLogs}
          filteredLogs={filteredLogs}
          logsScrollViewRef={logsScrollViewRef}
          wifiStatus={wifiStatus}
          wifiNetworks={wifiNetworks}
          isScanningWifi={isScanningWifi}
          isConnectingWifi={isConnectingWifi}
          btSshStatus={btSshStatus}
          isTogglingHotspot={isTogglingHotspot}
          isTogglingBtSsh={isTogglingBtSsh}
          onScanWifi={handleScanWifi}
          onConnectWifi={handleConnectWifi}
          onStartWifiHotspot={handleStartWifiHotspot}
          onStopWifiHotspot={handleStopWifiHotspot}
          onToggleBtSsh={handleToggleBtSsh}
          btShellEntries={btShellEntries}
          btShellPrompt={btShellPrompt}
          isBtShellRunning={isBtShellRunning}
          onRunBtShellCommand={handleRunBtShellCommand}
          onSendBtShellInput={handleSendBtShellInput}
          onStopBtShellCommand={handleStopBtShellCommand}
          onClearBtShell={handleClearBtShell}
          onSleepGigi={handleSleepGigi}
          onWakeGigi={handleWakeGigi}
          onIdentifyGigi={handleIdentifyGigi}
          connectedBtName={connectedBtName}
          isAmbientAlive={isAmbientAlive}
        />
      ) : activeTab === 'activities' ? (
        <ActivitiesView
          connectionStatus={connectionStatus}
          handlePing={handlePing}
          isLoadingScripts={isLoadingScripts}
          isRobotCalibrated={isRobotCalibrated}
          handleCalibrateMotors={handleCalibrateMotors}
          scripts={scripts}
          selectedCategory={selectedCategory}
          setSelectedCategory={setSelectedCategory}
          subCategoryFilter={subCategoryFilter}
          setSubCategoryFilter={setSubCategoryFilter}
          selectedScript={selectedScript}
          setSelectedScript={setSelectedScript}
          isRunning={isRunning}
          runningScriptInfo={runningScriptInfo}
          handleRunScript={handleRunScript}
          handleStopScript={handleStopScript}
        />
      ) : activeTab === 'calibration' ? (
        <MotorCalibrationView
          connectionStatus={connectionStatus}
          isRobotCalibrated={isRobotCalibrated}
          calibrationStatusInfo={calibrationStatusInfo}
          motorCalibration={motorCalibration}
          isSavingCalibration={isSavingCalibration}
          isTestingGesture={isTestingGesture}
          activeGestureName={activeGestureName}
          isScanningChannels={isScanningChannels}
          scanProgressChannel={scanProgressChannel}
          channelScanResult={channelScanResult}
          onFetchCalibration={handleFetchCalibration}
          onMoveChannelPwm={handleMoveChannelPwm}
          onWiggleChannel={handleWiggleChannel}
          onScanChannels={handleScanChannels}
          onHomeMotors={handleHomeMotors}
          onReleaseMotors={handleReleaseMotors}
          onTestGesture={handleTestGesture}
          onSaveCalibration={handleSaveCalibration}
          onRunVoiceCalibrationWizard={handleRunVoiceCalibrationWizard}
        />
      ) : activeTab === 'planner' ? (
        <PlannerView
          activityPrompt={activityPrompt}
          setActivityPrompt={setActivityPrompt}
          isGeneratingPlan={isGeneratingPlan}
          generateActivityPlan={generateActivityPlan}
          currentPlan={currentPlan}
          handleUpdateMeta={handleUpdateMeta}
          handleChangeStepType={handleChangeStepType}
          handleRemoveSubStep={handleRemoveSubStep}
          handleUpdateSubStep={handleUpdateSubStep}
          handleAddSubStep={handleAddSubStep}
          handleUpdateStep={handleUpdateStep}
          handleRemoveStep={handleRemoveStep}
          handleAddStep={handleAddStep}
          getPlanImages={getPlanImages}
          selectedImageSize={selectedImageSize}
          setSelectedImageSize={setSelectedImageSize}
          generatingImages={generatingImages}
          generateImageFor={generateImageFor}
          isGeneratingAll={isGeneratingAll}
          generateAllImages={generateAllImages}
          isSavingPlan={isSavingPlan}
          savePlanToRobot={savePlanToRobot}
          plannedFolder={plannedFolder}
          runActivityPlan={runActivityPlan}
        />
      ) : activeTab === 'interaction' ? (
        <InteractionView
          interactionPrompt={interactionPrompt}
          setInteractionPrompt={setInteractionPrompt}
          isGeneratingInteraction={isGeneratingInteraction}
          generateCustomInteraction={generateCustomInteraction}
          currentInteraction={currentInteraction}
          setCurrentInteraction={setCurrentInteraction}
          isSavingInteraction={isSavingInteraction}
          saveInteractionToRobot={saveInteractionToRobot}
          plannedInteractionFolder={plannedInteractionFolder}
          connectionStatus={connectionStatus}
          isRobotCalibrated={isRobotCalibrated}
          handleCalibrateMotors={handleCalibrateMotors}
          sendRawCommand={sendRawCommand}
        />
      ) : activeTab === 'guide' ? (
        <GuideView
          connectionStatus={connectionStatus}
          isRobotCalibrated={isRobotCalibrated}
          isGuideRunning={isGuideRunning}
          guideStatus={guideStatus}
          guideConfig={guideConfig}
          guideModelInfo={guideModelInfo}
          guideTranscript={guideTranscript}
          guideEvents={guideEvents}
          onStartGuide={handleStartGuide}
          onStopGuide={handleStopScript}
          onRefresh={handleGuideRefresh}
          onControl={handleGuideControl}
          onSaveConfig={handleSaveGuideConfig}
          onCalibrate={handleCalibrateMotors}
          robotUpdate={robotUpdate}
          guideNeedsUpdate={guideNeedsUpdate}
          onInstallUpdate={handleInstallRobotUpdate}
          onInstallModel={handleInstallVisionModel}
          guideFrame={guideFrame}
          guideCameraOn={guideCameraOn}
          onCamera={handleGuideCamera}
          guideRoute={guideRoute}
          headsetStatus={headsetStatus}
          headsetDevices={headsetDevices}
          headsetBusy={headsetBusy}
          headsetMessage={headsetMessage}
          onInstallHeadsetSupport={handleInstallHeadsetSupport}
          onHeadsetScan={handleHeadsetScan}
          onHeadsetConnect={handleHeadsetConnect}
          onHeadsetSet={handleHeadsetSet}
          onHeadsetDisconnect={handleHeadsetDisconnect}
          onHeadsetTest={handleHeadsetTest}
          onHeadsetMicTest={handleHeadsetMicTest}
          onHeadsetRepair={handleHeadsetRepair}
          onHeadsetRefresh={handleHeadsetRefresh}
        />
      ) : (
        <ManagerView
          adminApiKey={adminApiKey}
          handleSaveAdminApiKey={handleSaveAdminApiKey}
          setDecryptedApiKey={setDecryptedApiKey}
          newUserName={newUserName}
          setNewUserName={setNewUserName}
          newUserExpiration={newUserExpiration}
          setNewUserExpiration={setNewUserExpiration}
          generatedToken={generatedToken}
          generateUserToken={generateUserToken}
          issuedTokens={issuedTokens}
          blacklist={blacklist}
          handleToggleBlacklist={handleToggleBlacklist}
          copyToClipboard={copyToClipboard}
          activeQrUser={activeQrUser}
          setActiveQrUser={setActiveQrUser}
          exportBackup={exportBackup}
          importBackup={importBackup}
          telemetryDashboard={telemetryDashboard}
          isSyncingTelemetry={isSyncingTelemetry}
          telemetryError={telemetryError}
          telemetryEndpoint={telemetryEndpoint}
          telemetryEndpointSource={telemetryEndpointSource}
          onSaveTelemetryEndpoint={handleSaveTelemetryEndpoint}
          onRefreshTelemetry={refreshTelemetry}
          isAutoRefreshTelemetry={isAutoRefreshTelemetry}
          onToggleAutoRefreshTelemetry={() =>
            setIsAutoRefreshTelemetry((prev) => !prev)
          }
        />
      )}
    </View>
  );
}
