/**
 * Install the Guide Mode update on the robot over the existing Bluetooth link.
 *
 * Works with robots that still run the OLD code: it only uses the robot's
 * existing "Bluetooth Linux terminal" (bt_shell). Each file is gzipped and
 * base64-encoded in the browser, sent in small chunks, checked with SHA-256 on
 * the robot, and only then copied into ~/Code/gigi (after a backup). Nothing
 * in the robot's Bluetooth setup (Setup/, bluetoothd, pairing) is touched.
 */
import { ROBOT_UPDATE_FILES } from './robotFiles';

export const UPDATE_MARKER = '#GUIDER_UPDATE';
const ROBOT_ROOT = '/home/orangepi/Code/gigi';
const STAGE = '/tmp/guider_update';
const CHUNK = 6000;

export interface ShellResult {
  success: boolean;
  returncode: number;
  output: string;
  error?: string;
}

export interface RobotUpdateDeps {
  /** Run one robot shell command and resolve with its result. */
  runShell: (cmd: string, timeoutMs?: number) => Promise<ShellResult>;
  /** Make sure the robot's Bluetooth terminal (SSH over Bluetooth) is enabled. */
  ensureShell: () => Promise<boolean>;
  progress: (pct: number, text: string) => void;
  log: (text: string, type?: 'info' | 'success' | 'error') => void;
}

const toBase64 = (bytes: Uint8Array): string => {
  let bin = '';
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode.apply(null, Array.from(bytes.subarray(i, i + step)));
  }
  return btoa(bin);
};

const gzip = async (text: string | Uint8Array): Promise<Uint8Array> => {
  const stream = new Blob([text as any]).stream().pipeThrough(new (globalThis as any).CompressionStream('gzip'));
  return new Uint8Array(await new Response(stream as any).arrayBuffer());
};

const sha256Hex = async (text: string | Uint8Array): Promise<string> => {
  const bytes = typeof text === 'string' ? new TextEncoder().encode(text) : text;
  const digest = await (globalThis as any).crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
};

const sh = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;

export async function runRobotUpdate(deps: RobotUpdateDeps, restartAfter = true): Promise<boolean> {
  const { runShell, ensureShell, progress, log } = deps;
  const must = async (cmd: string, what: string, timeoutMs?: number) => {
    const res = await runShell(`${cmd} ${UPDATE_MARKER}`, timeoutMs);
    if (!res.success) {
      throw new Error(`${what} failed: ${(res.error || res.output || `exit ${res.returncode}`).slice(-400)}`);
    }
    return res;
  };

  try {
    if (typeof (globalThis as any).CompressionStream === 'undefined') {
      throw new Error('This browser cannot compress files. Use Chrome or Edge.');
    }
    progress(2, 'Opening the robot terminal over Bluetooth…');
    if (!(await ensureShell())) {
      throw new Error('Could not enable "SSH over Bluetooth" on the robot. Enable it in Chat & Manual Control and try again.');
    }

    progress(5, 'Preparing files…');
    const prepared: { path: string; b64: string; sha: string; idx: number; chunk: number }[] = [];
    for (let i = 0; i < ROBOT_UPDATE_FILES.length; i++) {
      const f = ROBOT_UPDATE_FILES[i];
      let data: string | Uint8Array;
      if (f.url) {
        const resp = await fetch(f.url);
        if (!resp.ok) throw new Error(`Could not read ${f.path} (${resp.status})`);
        data = new Uint8Array(await resp.arrayBuffer());
      } else {
        data = f.content ?? '';
      }
      // Images go in big pieces (like the model install); code in small ones.
      const chunk = f.url ? 60000 : CHUNK;
      prepared.push({ path: f.path, b64: toBase64(await gzip(data)), sha: await sha256Hex(data), idx: i, chunk });
    }
    const totalChunks = prepared.reduce((n, f) => n + Math.ceil(f.b64.length / f.chunk), 0);

    await must(`test -d ${ROBOT_ROOT}/src/gigi && rm -rf ${STAGE} && mkdir -p ${STAGE} && echo READY`,
      `Checking ${ROBOT_ROOT}`);

    let sent = 0;
    for (const f of prepared) {
      for (let off = 0; off < f.b64.length; off += f.chunk) {
        const part = f.b64.slice(off, off + f.chunk);
        await must(`printf '%s' '${part}' >> ${STAGE}/${f.idx}.b64`, `Sending ${f.path}`, f.chunk > CHUNK ? 120000 : undefined);
        sent += 1;
        progress(8 + Math.round((sent / totalChunks) * 72), `Sending ${f.path} (${sent}/${totalChunks})`);
      }
    }

    progress(82, 'Verifying files on the robot…');
    const verify = prepared
      .map((f) => `base64 -d ${STAGE}/${f.idx}.b64 | gunzip > ${STAGE}/${f.idx}.out && echo "${f.sha}  ${STAGE}/${f.idx}.out" | sha256sum -c --quiet - || { echo "BAD ${f.path}"; exit 1; }`)
      .join('; ');
    await must(`set -o pipefail; ${verify}; echo VERIFIED`, 'Verification');

    progress(88, 'Backing up and installing…');
    const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 12);
    const existing = prepared.map((f) => sh(f.path)).join(' ');
    const install = prepared
      // Some robot files can belong to root (made by the root service): retry those with sudo.
      .map((f) => `{ mkdir -p "$(dirname ${sh(f.path)})" 2>/dev/null || sudo -n mkdir -p "$(dirname ${sh(f.path)})"; } && ` +
        `{ cp ${STAGE}/${f.idx}.out ${sh(f.path)} 2>/dev/null || sudo -n cp ${STAGE}/${f.idx}.out ${sh(f.path)}; }`)
      .join(' && ');
    await must(
      `cd ${ROBOT_ROOT} && (tar czf /home/orangepi/gigi_backup_${stamp}.tgz --ignore-failed-read ${existing} 2>/dev/null || true) && ${install} && echo INSTALLED`,
      'Install'
    );
    log(`Robot backup saved to /home/orangepi/gigi_backup_${stamp}.tgz`, 'info');

    progress(93, 'Checking the robot service can start with the new code…');
    // Import the daemon exactly as the robot service does (Setup/bt_listener.py
    // imports gigi.core.daemon). If it cannot start with the robot's other
    // files, roll back right away so the robot keeps answering over Bluetooth.
    const check = await runShell(
      `cd ${ROBOT_ROOT} && P=python3; [ -x venv/bin/python ] && P=venv/bin/python; [ -x .venv/bin/python ] && P=.venv/bin/python; ` +
        `PYTHONPATH=src timeout 150 $P -c "import gigi.core.daemon as d; d.scan_files(); import gigi.guide.session, gigi.guide.feedback; print('GUIDE' + '_LOADS_' + 'FINE')" 2>&1 | tail -n 15 ${UPDATE_MARKER}`,
      180000
    );
    // The token is built at runtime so it never matches the echoed command text.
    if (!check.output.includes('GUIDE_LOADS_FINE')) {
      log(`Code check on robot reported: ${(check.error || check.output).slice(-600)}`, 'error');
      await runShell(
        `cd ${ROBOT_ROOT} && { tar xzf /home/orangepi/gigi_backup_${stamp}.tgz 2>/dev/null || sudo -n tar xzf /home/orangepi/gigi_backup_${stamp}.tgz; } && echo ROLLED_BACK ${UPDATE_MARKER}`,
        60000
      ).catch(() => undefined);
      throw new Error(
        'The robot service would not start with the new code, so the previous version was restored (nothing restarted). ' +
          'Copy the error from the log to Claude.'
      );
    }

    await runShell(`rm -rf ${STAGE} ${UPDATE_MARKER}`).catch(() => undefined);
    progress(97, 'Update installed.');

    if (restartAfter) {
      progress(99, 'Restarting the robot service – Bluetooth will disconnect, reconnect in ~30 s.');
      await runShell(`sudo systemd-run --on-active=3 systemctl restart gigi-bluetooth.service ${UPDATE_MARKER}`, 20000).catch(
        () => undefined
      );
    }
    progress(100, restartAfter
      ? 'Done! Reconnect in about 30 seconds to use Guide Mode.'
      : 'Done! Restart the robot (or its service) to use Guide Mode.');
    return true;
  } catch (e: any) {
    log(`Robot update failed: ${e?.message || e}`, 'error');
    progress(-1, `Update failed: ${e?.message || e}`);
    return false;
  }
}

export const ROBOT_UPDATE_FILE_COUNT = ROBOT_UPDATE_FILES.length;

/**
 * Install the trained indoor + outdoor vision model (Resources/guide_vision.onnx
 * + labels) on the robot over Bluetooth. ~10 MB, so it is sent in larger
 * chunks; expect a few minutes. Verified with SHA-256 before it replaces
 * anything; the robot service is not restarted (Guide Mode loads the model
 * each time it starts).
 */
export async function runModelInstall(deps: RobotUpdateDeps): Promise<boolean> {
  const { runShell, ensureShell, progress, log } = deps;
  const BIG_CHUNK = 60000; // stays under Linux's 128 KB single-argument limit
  const MODEL_STAGE = '/tmp/guider_model';
  const must = async (cmd: string, what: string, timeoutMs?: number) => {
    const res = await runShell(`${cmd} ${UPDATE_MARKER}`, timeoutMs);
    if (!res.success) {
      throw new Error(`${what} failed: ${(res.error || res.output || `exit ${res.returncode}`).slice(-400)}`);
    }
    return res;
  };
  try {
    if (typeof (globalThis as any).CompressionStream === 'undefined') {
      throw new Error('This browser cannot compress files. Use Chrome or Edge.');
    }
    progress(1, 'Loading the model from this computer…');
    const { MODEL_FILES } = await import('./modelFiles');
    const files: { path: string; bytes: Uint8Array }[] = [];
    for (const f of MODEL_FILES) {
      const resp = await fetch(f.url);
      if (!resp.ok) throw new Error(`Could not read ${f.path} (${resp.status})`);
      files.push({ path: f.path, bytes: new Uint8Array(await resp.arrayBuffer()) });
    }
    progress(3, 'Opening the robot terminal over Bluetooth…');
    if (!(await ensureShell())) {
      throw new Error('Could not enable "SSH over Bluetooth" on the robot.');
    }
    const prepared = [];
    for (let i = 0; i < files.length; i++) {
      prepared.push({ path: files[i].path, idx: i, sha: await sha256Hex(files[i].bytes), b64: toBase64(await gzip(files[i].bytes)) });
    }
    const total = prepared.reduce((n, f) => n + Math.ceil(f.b64.length / BIG_CHUNK), 0);
    await must(`test -d ${ROBOT_ROOT}/Resources && rm -rf ${MODEL_STAGE} && mkdir -p ${MODEL_STAGE} && echo READY`, 'Preparing');
    let sent = 0;
    for (const f of prepared) {
      for (let off = 0; off < f.b64.length; off += BIG_CHUNK) {
        await must(`printf '%s' '${f.b64.slice(off, off + BIG_CHUNK)}' >> ${MODEL_STAGE}/${f.idx}.b64`, `Sending ${f.path}`, 120000);
        sent += 1;
        progress(5 + Math.round((sent / total) * 85), `Sending vision model (${sent}/${total})`);
      }
    }
    progress(92, 'Verifying the model on the robot…');
    const verify = prepared
      .map((f) => `base64 -d ${MODEL_STAGE}/${f.idx}.b64 | gunzip > ${MODEL_STAGE}/${f.idx}.out && echo "${f.sha}  ${MODEL_STAGE}/${f.idx}.out" | sha256sum -c --quiet - || { echo "BAD ${f.path}"; exit 1; }`)
      .join('; ');
    await must(`set -o pipefail; ${verify}; echo VERIFIED`, 'Verification', 120000);
    const install = prepared.map((f) => `{ cp ${MODEL_STAGE}/${f.idx}.out ${ROBOT_ROOT}/${sh(f.path)} 2>/dev/null || sudo -n cp ${MODEL_STAGE}/${f.idx}.out ${ROBOT_ROOT}/${sh(f.path)}; }`).join(' && ');
    await must(`${install} && rm -rf ${MODEL_STAGE} && echo INSTALLED`, 'Install');
    progress(100, 'Vision model installed. Start Guide Mode to use it.');
    log('Guide vision model installed on the robot (Resources/guide_vision.onnx).', 'success');
    return true;
  } catch (e: any) {
    log(`Model install failed: ${e?.message || e}`, 'error');
    progress(-1, `Update failed: ${e?.message || e}`);
    return false;
  }
}

/** One package the robot's apt says it needs: URL, file name, size, checksum. */
export interface AptPackage {
  url: string;
  file: string;
  size: number;
  hashType: string; // MD5Sum | SHA1 | SHA256 | SHA512
  hash: string;
}

/** Parse `apt-get install --print-uris -qq` output lines. */
export function parseAptUris(output: string): AptPackage[] {
  const out: AptPackage[] = [];
  for (const line of output.split('\n')) {
    const m = line.trim().match(/^'([^']+)'\s+(\S+)\s+(\d+)\s+(\w+):([0-9a-fA-F]+)/);
    if (m && /\.deb$/i.test(m[2])) {
      out.push({ url: m[1], file: m[2], size: Number(m[3]), hashType: m[4], hash: m[5].toLowerCase() });
    }
  }
  return out;
}

const HASH_TOOLS: Record<string, string> = { MD5Sum: 'md5sum', SHA1: 'sha1sum', SHA256: 'sha256sum', SHA512: 'sha512sum' };
export const HEADSET_PACKAGES = ['bluez-alsa-utils', 'libasound2-plugin-bluez'];

/**
 * Install AirPods / Bluetooth headset support (BlueALSA) on a robot that may
 * have no internet: the robot's apt lists the exact packages it needs, this
 * computer downloads them (local `/__guider_fetch` helper), and they are sent
 * over Bluetooth, checksum-verified on the robot, and installed with dpkg.
 * BlueALSA is then started with the headset ("talk", HFP/HSP) and A2DP
 * profiles. The robot's own Bluetooth settings are not changed.
 */
export async function runHeadsetSupportInstall(deps: RobotUpdateDeps): Promise<boolean> {
  const { runShell, ensureShell, progress, log } = deps;
  const STAGE_DIR = '/tmp/guider_debs';
  const BIG = 60000;
  const must = async (cmd: string, what: string, timeoutMs?: number) => {
    const res = await runShell(`${cmd} ${UPDATE_MARKER}`, timeoutMs);
    if (!res.success) {
      throw new Error(`${what} failed: ${(res.error || res.output || `exit ${res.returncode}`).slice(-500)}`);
    }
    return res;
  };
  try {
    progress(2, 'Opening the robot terminal over Bluetooth…');
    if (!(await ensureShell())) throw new Error('Could not enable "SSH over Bluetooth" on the robot.');

    progress(5, 'Asking the robot which packages it needs…');
    const pkgs = HEADSET_PACKAGES.join(' ');
    const uris = await runShell(`apt-get install --print-uris -y -qq ${pkgs} 2>&1 ${UPDATE_MARKER}`, 120000);
    const text = `${uris.output || ''}\n${uris.error || ''}`;
    if (/Unable to locate package/i.test(text)) {
      throw new Error(
        "The robot's package lists don't include BlueALSA. Connect the robot to Wi-Fi once and run " +
          "'sudo apt-get update' in the Bluetooth terminal, then try again."
      );
    }
    const list = parseAptUris(text);
    if (list.length) {
      const total = list.reduce((n, p) => n + p.size, 0);
      log(`Robot needs ${list.length} package(s), ${(total / 1024).toFixed(0)} KB: ${list.map((p) => p.file).join(', ')}`, 'info');
      await must(`rm -rf ${STAGE_DIR} && mkdir -p ${STAGE_DIR} && echo READY`, 'Preparing');
      let done = 0;
      for (const p of list) {
        progress(8 + Math.round((done / list.length) * 70), `Downloading ${p.file} on this computer…`);
        const resp = await fetch(`/__guider_fetch?url=${encodeURIComponent(p.url)}`);
        if (!resp.ok) {
          throw new Error(
            `Could not download ${p.file} (${resp.status}). Run the website locally with "npm run web" and keep this computer online.`
          );
        }
        const bytes = new Uint8Array(await resp.arrayBuffer());
        const b64 = toBase64(bytes);
        const chunks = Math.ceil(b64.length / BIG);
        for (let i = 0; i < chunks; i++) {
          progress(8 + Math.round(((done + (i + 1) / chunks) / list.length) * 70), `Sending ${p.file} (${i + 1}/${chunks})`);
          await must(`printf '%s' '${b64.slice(i * BIG, (i + 1) * BIG)}' >> ${STAGE_DIR}/${p.file}.b64`, `Sending ${p.file}`, 120000);
        }
        const tool = HASH_TOOLS[p.hashType] || 'sha256sum';
        await must(
          `base64 -d ${STAGE_DIR}/${p.file}.b64 > ${STAGE_DIR}/${p.file} && rm ${STAGE_DIR}/${p.file}.b64 && ` +
            `echo "${p.hash}  ${STAGE_DIR}/${p.file}" | ${tool} -c --quiet - && echo OK`,
          `Checking ${p.file}`
        );
        done += 1;
      }
      progress(82, 'Installing on the robot…');
      await must(`sudo dpkg -i ${STAGE_DIR}/*.deb && echo INSTALLED`, 'Install', 300000);
    } else {
      log('BlueALSA packages are already installed on the robot.', 'info');
    }

    progress(92, 'Turning on headset (microphone) support…');
    // Sent base64-encoded to avoid quoting problems; see BLUEALSA_SERVICE_SCRIPT.
    await must(`echo ${btoa(BLUEALSA_SERVICE_SCRIPT)} | base64 -d | sudo bash`, 'Starting BlueALSA', 90000);
    await runShell(`rm -rf ${STAGE_DIR} ${UPDATE_MARKER}`).catch(() => undefined);
    progress(100, 'AirPods support installed. Now scan and connect your AirPods below.');
    log('AirPods / headset support (BlueALSA) installed on the robot.', 'success');
    return true;
  } catch (e: any) {
    log(`AirPods support install failed: ${e?.message || e}`, 'error');
    progress(-1, `Update failed: ${e?.message || e}`);
    return false;
  }
}

/**
 * Make BlueALSA run as a service with the headset profiles
 * (A2DP for good sound, HFP/HSP for the headset microphone).
 *
 * Older Ubuntu releases (e.g. 22.04, common on Orange Pi images) ship BlueALSA
 * WITHOUT a systemd unit, so "bluealsa.service not found". In that case a
 * full unit is written; otherwise only a drop-in that sets the profiles.
 * ${GUIDER_ROOT} is empty on the robot (only used by tests).
 */
export const BLUEALSA_SERVICE_SCRIPT = `set -e
R="\${GUIDER_ROOT:-}"
B="$(command -v bluealsa || true)"
[ -n "$B" ] || { echo "bluealsa is not installed"; exit 1; }
ARGS="-p a2dp-source -p hfp-ag -p hsp-ag"
if [ -f "$R/lib/systemd/system/bluealsa.service" ] || [ -f "$R/usr/lib/systemd/system/bluealsa.service" ]; then
  mkdir -p "$R/etc/systemd/system/bluealsa.service.d"
  printf '[Service]\\nExecStart=\\nExecStart=%s %s\\n' "$B" "$ARGS" > "$R/etc/systemd/system/bluealsa.service.d/guider-headset.conf"
  echo "Using the packaged bluealsa.service with headset profiles"
else
  rm -rf "$R/etc/systemd/system/bluealsa.service.d"
  mkdir -p "$R/etc/systemd/system"
  printf '%s\\n' "[Unit]" "Description=BlueALSA Bluetooth audio (Guider-We headset)" \\
    "Requires=bluetooth.service" "After=bluetooth.service" "" \\
    "[Service]" "Type=simple" "ExecStart=$B $ARGS" "Restart=on-failure" "RestartSec=3" "" \\
    "[Install]" "WantedBy=bluetooth.target" > "$R/etc/systemd/system/bluealsa.service"
  echo "Created bluealsa.service (this BlueALSA version has none)"
  # Our unit runs BlueALSA as root: allow root to own the org.bluealsa D-Bus name.
  mkdir -p "$R/etc/dbus-1/system.d"
  printf '%s\n' '<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-BUS Bus Configuration 1.0//EN"' \
    ' "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">' '<busconfig>' \
    '  <policy user="root"><allow own_prefix="org.bluealsa"/><allow send_destination="org.bluealsa"/></policy>' \
    '  <policy group="audio"><allow send_destination="org.bluealsa"/></policy>' '</busconfig>' \
    > "$R/etc/dbus-1/system.d/guider-bluealsa.conf"
fi
# "Couldn't acquire D-Bus name: org.bluealsa" = another BlueALSA copy holds the
# name, or D-Bus has not loaded BlueALSA's permission file yet. Stop every copy
# and reload (not restart) D-Bus, so Bluetooth stays connected.
systemctl stop bluealsa >/dev/null 2>&1 || true
pkill -x bluealsa >/dev/null 2>&1 || true
sleep 1
systemctl reload dbus >/dev/null 2>&1 || dbus-send --system --type=method_call --dest=org.freedesktop.DBus / org.freedesktop.DBus.ReloadConfig >/dev/null 2>&1 || true
systemctl daemon-reload
systemctl enable bluealsa >/dev/null 2>&1 || true
systemctl reset-failed bluealsa >/dev/null 2>&1 || true
systemctl start bluealsa
sleep 2
if systemctl is-active --quiet bluealsa; then
  echo "BlueALSA is running"
else
  echo "BlueALSA did not start:"; journalctl -u bluealsa -n 20 --no-pager 2>/dev/null || true
  echo "Other BlueALSA processes:"; pgrep -a bluealsa || echo "(none)"
  echo "Who owns org.bluealsa:"; busctl --system status org.bluealsa 2>/dev/null | head -4 || echo "(nobody)"
  exit 1
fi
`;
