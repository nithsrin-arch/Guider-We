import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';

/**
 * Local download helper for "Install AirPods support" (Guide Mode tab).
 *
 * The robot may have no internet, and browsers cannot download Ubuntu/Debian
 * packages directly (no CORS). When the website runs locally (`npm run web`
 * or `vite preview`), `GET /__guider_fetch?url=<http(s) .deb URL>` downloads
 * the package on this computer and returns it to the page, which then sends
 * it to the robot over Bluetooth. Only `.deb` files, GET only, max 80 MB.
 */
function guiderPackageFetch(): Plugin {
  const handler = async (req: any, res: any, next: any) => {
    const urlPath = (req.url || '').replace(/^\/gigi-app/, '');
    if (!urlPath.startsWith('/__guider_fetch')) return next();
    try {
      const target = new URL(urlPath, 'http://localhost').searchParams.get('url') || '';
      const u = new URL(target);
      if (!/^https?:$/.test(u.protocol) || !/\.deb$/i.test(decodeURIComponent(u.pathname))) {
        res.statusCode = 400;
        res.end('Only http(s) .deb package URLs are allowed.');
        return;
      }
      let dispatcher: any;
      const proxy = process.env.HTTPS_PROXY || process.env.https_proxy || process.env.HTTP_PROXY || process.env.http_proxy;
      if (proxy) {
        try {
          const undiciModule = 'undici'; // optional; only needed behind an HTTP proxy
          const undici: any = await import(/* @vite-ignore */ undiciModule);
          dispatcher = new undici.ProxyAgent(proxy);
        } catch {
          dispatcher = undefined;
        }
      }
      const resp: any = await fetch(u.toString(), dispatcher ? ({ dispatcher } as any) : undefined);
      if (!resp.ok) {
        res.statusCode = resp.status;
        res.end(`Download failed: HTTP ${resp.status}`);
        return;
      }
      const buf = Buffer.from(await resp.arrayBuffer());
      if (buf.length > 80 * 1024 * 1024) {
        res.statusCode = 413;
        res.end('Package too large.');
        return;
      }
      res.setHeader('Content-Type', 'application/vnd.debian.binary-package');
      res.setHeader('Content-Length', String(buf.length));
      res.end(buf);
    } catch (e: any) {
      res.statusCode = 502;
      res.end(`Download failed: ${e?.message || e}`);
    }
  };
  return {
    name: 'guider-package-fetch',
    configureServer(server) {
      server.middlewares.use(handler);
    },
    configurePreviewServer(server) {
      server.middlewares.use(handler);
    },
  };
}

// https://vitejs.dev/config/
export default defineConfig({
  base: '/gigi-app/',
  plugins: [react(), guiderPackageFetch()],
  resolve: {
    alias: {
      'react-native': 'react-native-web',
      'react-native-bluetooth-classic': path.resolve(__dirname, './web/mocks/react-native-bluetooth-classic.js'),
      'react-native-tcp-socket': path.resolve(__dirname, './web/mocks/react-native-tcp-socket.js'),
      'react-native-safe-area-context': path.resolve(__dirname, './web/mocks/react-native-safe-area-context.tsx'),
    },
    extensions: [
      '.web.tsx',
      '.web.ts',
      '.web.jsx',
      '.web.js',
      '.tsx',
      '.ts',
      '.jsx',
      '.js',
    ],
  },
  define: {
    // React Native relies on global variables like __DEV__
    __DEV__: JSON.stringify(true),
    global: 'window',
  },
  server: {
    port: 3000,
    // The Guide Mode updater bundles robot files from the repository root.
    fs: { allow: ['..'] },
  },
});
