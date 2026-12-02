export type ActivityType = 'core' | 'plan' | 'custom' | 'demo' | 'script' | 'zhennan';

export type ActivityCategory =
  | 'all'
  | 'core'
  | 'learning'
  | 'social'
  | 'scripted'
  | 'autonomous'
  | 'plan'
  | 'custom'
  | 'utility';

export interface ScriptItem {
  name: string;
  type: ActivityType;
  category?: ActivityCategory;
  displayName: string;
  description?: string;
  icon?: string;
  badge?: string;
  module?: string;
}

export interface LogEntry {
  id: string;
  timestamp: string;
  text: string;
  type: 'info' | 'success' | 'error' | 'output' | 'raw';
}

export interface IssuedToken {
  username: string;
  token: string;
  expiration: string;
  generationCount: number;
  createdAt: string;
}

export type TelemetryEventType =
  | 'login'
  | 'connect_robot'
  | 'generate_plan'
  | 'generate_image'
  | 'generate_interaction'
  | 'save_plan'
  | 'save_interaction'
  | 'run_activity';

export interface TelemetryEventRecord {
  id?: string;
  timestamp: string;
  groupId: string;
  displayName: string;
  event: TelemetryEventType;
  detail: string;
  robot?: string;
  verified?: boolean;
}

export interface GroupUsageSummary {
  groupId: string;
  displayName: string;
  totalEvents: number;
  loginCount: number;
  planGenerations: number;
  imageGenerations: number;
  interactionGenerations: number;
  savedAssets: number;
  robotRuns: number;
  totalGenerations: number;
  lastActiveAt: string | null;
  lastEvent: TelemetryEventType | null;
  lastDetail: string | null;
  lastRobot: string | null;
}

export interface TelemetryDashboardData {
  groups: Record<string, GroupUsageSummary>;
  recentEvents: TelemetryEventRecord[];
  fetchedAt: string;
  source: 'cloud' | 'local';
}

export type UserRole = 'admin' | 'user' | null;

export type ActiveTab = 'console' | 'activities' | 'calibration' | 'planner' | 'interaction' | 'manager';

export type MotorJointName =
  | 'neck'
  | 'torso'
  | 'left_shoulder'
  | 'right_shoulder'
  | 'left_elbow'
  | 'right_elbow';

export interface MotorJointConfig {
  channel: number;
  min: number;
  max: number;
  center: number;
  calibrated: boolean;
  direction?: string;
}

export type MotorCalibrationMap = Record<MotorJointName, MotorJointConfig>;

export interface CalibrationStatusInfo {
  calibrated: boolean;
  reason?: string;
  local_file_exists?: boolean;
  active_path?: string | null;
  calibrated_at?: string | null;
}

export interface ChannelScanRecord {
  channel: number;
  active: boolean;
  max_diff: number;
  mean_diff: number;
  dx: number;
  dy: number;
  score: number;
  suggested_joint?: MotorJointName | null;
}

export interface ArmPairInfo {
  side: 'left' | 'right';
  shoulder: number;
  elbow: number;
  side_source?: string;
}

export interface ChannelScanResult {
  active_channels: number[];
  channels: ChannelScanRecord[];
  suggested_assignments: Partial<Record<MotorJointName, number>>;
  arm_pairs?: ArmPairInfo[];
  message?: string;
}

export type TransportMode = 'serial' | 'bluetooth' | 'websocket';

export type ConnectionStatus = 'disconnected' | 'connecting' | 'connected' | 'error';

export interface PlanSubStep {
  facial?: string;
  text?: string;
  image_filename?: string;
  image_path?: string;
  image_url?: string;
  movement?: string;
}

export interface PlanStep {
  title?: string;
  text?: string;
  question?: string;
  options?: string[];
  image_prompt?: string;
  image_filename?: string;
  image_path?: string;
  image_url?: string;
  sub_steps?: PlanSubStep[];
}

export interface ActivityPlan {
  activity_title: string;
  target_audience: string;
  approximate_duration: string;
  number_of_students: string;
  steps: PlanStep[];
}

export interface CustomInteraction {
  interaction_title: string;
  target_audience?: string;
  description?: string;
  scenes: any[];
}

export interface WifiStatus {
  connected: boolean;
  ssid: string;
  ip: string;
  hostname?: string;
  hotspot_active?: boolean;
  hotspot_ssid?: string;
  hotspot_ip?: string;
  hotspot_password?: string;
  ssh_command?: string;
}

export interface WifiNetwork {
  ssid: string;
  signal: number;
  security: string;
}

export interface BtSshStatus {
  enabled: boolean;
  channel?: number;
  active_sessions?: number;
  bt_name?: string;
  bt_mac?: string;
  ssh_command?: string;
  shell_cwd?: string;
  shell_prompt?: string;
  shell_running?: boolean;
}

export interface BtShellEntry {
  id: string;
  prompt: string;
  command: string;
  output: string;
  returncode?: number | null;
  running?: boolean;
  error?: string;
  timestamp: string;
}
