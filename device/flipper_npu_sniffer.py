#!/usr/bin/env python3
import argparse
import json
import math
import os
import socket
import struct
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

NPU_BACKEND = "NONE"
try:
    from rknnlite.api import RKNNLite
    NPU_BACKEND = "RK3576_NPU"
except ImportError:
    try:
        import onnxruntime as ort
        NPU_BACKEND = "ONNX_CPU"
    except ImportError:
        pass

CLASSES = ["NORMAL", "PORT_SCAN", "C2_BEACON", "SYN_FLOOD", "DNS_EXFIL"]
WINDOW_SEC = 1.0
MAX_RING_PACKETS = 50_000


class NPUInferenceEngine:
    def __init__(self, rknn_path: str, onnx_path: str):
        self.backend = NPU_BACKEND
        self.rknn = None
        self.ort_session = None

        if self.backend == "RK3576_NPU" and os.path.exists(rknn_path):
            self.rknn = RKNNLite()
            if self.rknn.load_rknn(rknn_path) != 0:
                raise RuntimeError(f"Failed to load RKNN model: {rknn_path}")
            if self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
                raise RuntimeError("Failed to initialize RK3576 NPU runtime")
        elif os.path.exists(onnx_path):
            import onnxruntime as ort
            self.backend = "ONNX_CPU"
            self.ort_session = ort.InferenceSession(
                onnx_path, providers=["CPUExecutionProvider"]
            )
        else:
            raise FileNotFoundError("Neither .rknn nor .onnx model found.")

    def predict(self, features: np.ndarray) -> tuple[str, float, list[float]]:
        inp = features.reshape(1, 16).astype(np.float32)
        if self.backend == "RK3576_NPU":
            logits = self.rknn.inference(inputs=[inp])[0][0]
        else:
            logits = self.ort_session.run(None, {"flow_features": inp})[0][0]

        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        idx = int(np.argmax(probs))
        return CLASSES[idx], float(probs[idx]), probs.tolist()


def shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 1:
        return 0.0
    ent = -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
    return min(ent / 8.0, 1.0)


def byte_entropy(payload: bytes) -> float:
    if not payload:
        return 0.0
    return shannon_entropy(Counter(payload))


class FlowWindowAnalyzer:
    def __init__(self, iface: str, engine: NPUInferenceEngine):
        self.iface = iface
        self.engine = engine
        self.lock = threading.Lock()
        self.running = True

        self.packet_ring = deque(maxlen=MAX_RING_PACKETS)
        self.alerts = deque(maxlen=100)
        self.stats = {
            "iface": iface,
            "backend": engine.backend,
            "pps": 0,
            "kbps": 0.0,
            "current_label": "INIT",
            "confidence": 0.0,
            "top_talker": "0.0.0.0",
            "total_alerts": 0,
        }

    def _parse_ipv4(self, frame: bytes):
        if len(frame) < 34:
            return None
        eth_proto = struct.unpack("!H", frame[12:14])[0]
        if eth_proto != 0x0800:
            return None

        ip_header = frame[14:34]
        ihl = (ip_header[0] & 0x0F) * 4
        proto = ip_header[9]
        src_ip = socket.inet_ntoa(ip_header[12:16])
        dst_ip = socket.inet_ntoa(ip_header[16:20])
        offset = 14 + ihl

        src_port = dst_port = tcp_flags = 0
        payload = b""

        if proto == 6 and len(frame) >= offset + 20:
            src_port, dst_port, _, _, doff_flags = struct.unpack(
                "!HHIIH", frame[offset : offset + 14]
            )
            tcp_hdr_len = ((doff_flags >> 12) & 0xF) * 4
            tcp_flags = doff_flags & 0x3F
            payload = frame[offset + tcp_hdr_len : offset + tcp_hdr_len + 64]
        elif proto == 17 and len(frame) >= offset + 8:
            src_port, dst_port = struct.unpack("!HH", frame[offset : offset + 4])
            payload = frame[offset + 8 : offset + 72]

        return {
            "ts": time.monotonic(),
            "len": len(frame),
            "proto": proto,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "flags": tcp_flags,
            "payload": payload,
        }

    def capture_loop(self):
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
        sock.bind((self.iface, 0))
        sock.settimeout(0.5)

        while self.running:
            try:
                raw_frame, _ = sock.recvfrom(65535)
            except TimeoutError:
                continue
            parsed = self._parse_ipv4(raw_frame)
            if parsed:
                with self.lock:
                    self.packet_ring.append(parsed)

    def inference_loop(self):
        while self.running:
            time.sleep(WINDOW_SEC)
            now = time.monotonic()
            cutoff = now - WINDOW_SEC

            with self.lock:
                window = [p for p in self.packet_ring if p["ts"] >= cutoff]

            if not window:
                with self.lock:
                    self.stats.update({"pps": 0, "kbps": 0.0, "current_label": "IDLE", "confidence": 1.0})
                continue

            n = len(window)
            lengths = np.array([p["len"] for p in window], dtype=np.float32)
            iats = np.diff([p["ts"] for p in window]) if n > 1 else np.array([1.0], dtype=np.float32)

            syn = sum(1 for p in window if p["proto"] == 6 and (p["flags"] & 0x02))
            ack = sum(1 for p in window if p["proto"] == 6 and (p["flags"] & 0x10))
            rst = sum(1 for p in window if p["proto"] == 6 and (p["flags"] & 0x04))
            fin = sum(1 for p in window if p["proto"] == 6 and (p["flags"] & 0x01))
            udp = sum(1 for p in window if p["proto"] == 17)
            icmp = sum(1 for p in window if p["proto"] == 1)

            dst_ports = Counter(p["dst_port"] for p in window if p["dst_port"])
            src_ports = Counter(p["src_port"] for p in window if p["src_port"])
            talkers = Counter(p["src_ip"] for p in window)
            top_ip, top_count = talkers.most_common(1)[0]

            sample_payload = b"".join(p["payload"] for p in window[:32])

            features = np.array([
                min(n / 5000.0, 1.0),
                min(float(np.sum(lengths)) / 5e6, 1.0),
                min(float(np.mean(lengths)) / 1500.0, 1.0),
                min(float(np.std(lengths)) / 750.0, 1.0),
                syn / n,
                ack / n,
                rst / n,
                fin / n,
                udp / n,
                icmp / n,
                shannon_entropy(dst_ports),
                shannon_entropy(src_ports),
                min(float(np.mean(iats)), 1.0),
                min(float(np.std(iats)), 1.0),
                byte_entropy(sample_payload),
                top_count / n,
            ], dtype=np.float32)

            label, conf, _ = self.engine.predict(features)
            kbps = (float(np.sum(lengths)) * 8.0) / 1000.0

            with self.lock:
                self.stats.update({
                    "pps": n,
                    "kbps": round(kbps, 1),
                    "current_label": label,
                    "confidence": round(conf * 100, 1),
                    "top_talker": top_ip,
                })
                if label != "NORMAL" and conf >= 0.70:
                    self.stats["total_alerts"] += 1
                    alert = {
                        "time": time.strftime("%H:%M:%S"),
                        "type": label,
                        "conf": round(conf * 100, 1),
                        "src": top_ip,
                        "pps": n,
                    }
                    self.alerts.appendleft(alert)
                    print(f"[ALERT {alert['time']}] {label} ({alert['conf']}%) src={top_ip} pps={n}")


FLIPCTL_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: 256px; height: 144px; overflow: hidden;
    background: #000; color: #fff;
    font-family: monospace; font-size: 10px;
    display: flex; flex-direction: column; justify-content: space-between;
    padding: 4px; border: 1px solid #555;
  }
  .bar { display: flex; justify-content: space-between; border-bottom: 1px solid #666; padding-bottom: 2px; }
  .status { font-size: 14px; font-weight: bold; padding: 4px; text-align: center; background: #222; }
  .alert { background: #fff; color: #000; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 2px; font-size: 9px; }
  .log { height: 46px; overflow: hidden; border-top: 1px solid #666; padding-top: 2px; font-size: 9px; }
</style>
</head>
<body>
  <div class="bar"><span id="iface">eth0</span><span id="backend">NPU</span></div>
  <div id="state" class="status">SCANNING...</div>
  <div class="grid">
    <div>PPS: <b id="pps">0</b></div>
    <div>KBPS: <b id="kbps">0</b></div>
    <div>SRC: <b id="src">-</b></div>
    <div>ALERTS: <b id="acnt">0</b></div>
  </div>
  <div class="log" id="log">Waiting for traffic...</div>
<script>
async function poll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('iface').textContent = d.stats.iface;
    document.getElementById('backend').textContent = d.stats.backend;
    document.getElementById('pps').textContent = d.stats.pps;
    document.getElementById('kbps').textContent = d.stats.kbps;
    document.getElementById('src').textContent = d.stats.top_talker;
    document.getElementById('acnt').textContent = d.stats.total_alerts;
    const st = document.getElementById('state');
    st.textContent = `${d.stats.current_label} (${d.stats.confidence}%)`;
    st.className = (d.stats.current_label !== 'NORMAL' && d.stats.current_label !== 'IDLE')
      ? 'status alert' : 'status';
    if (d.alerts.length) {
      document.getElementById('log').innerHTML = d.alerts.slice(0, 3)
        .map(a => `${a.time} ${a.type} ${a.src}`).join('<br>');
    }
  } catch (e) {}
}
setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""


def make_handler(analyzer: FlowWindowAnalyzer):
    class FlipCTLHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/status":
                with analyzer.lock:
                    payload = json.dumps({
                        "stats": analyzer.stats,
                        "alerts": list(analyzer.alerts),
                    }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(FLIPCTL_HTML.encode())

        def log_message(self, format, *args):
            return

    return FlipCTLHandler


def main():
    parser = argparse.ArgumentParser(description="Flipper One NPU Packet Sniffer")
    parser.add_argument("-i", "--iface", default="eth0", help="Interface (eth0, eth1, wlan0)")
    parser.add_argument("--rknn", default="traffic_ids_rk3576.rknn", help="Path to RKNN model")
    parser.add_argument("--onnx", default="traffic_ids.onnx", help="Fallback ONNX model")
    parser.add_argument("--port", type=int, default=8765, help="FlipCTL UI port")
    args = parser.parse_args()

    engine = NPUInferenceEngine(args.rknn, args.onnx)
    analyzer = FlowWindowAnalyzer(args.iface, engine)

    t_cap = threading.Thread(target=analyzer.capture_loop, daemon=True)
    t_inf = threading.Thread(target=analyzer.inference_loop, daemon=True)
    t_cap.start()
    t_inf.start()

    print(f"[*] Flipper One NPU Sniffer active on {args.iface} [{engine.backend}]")
    print(f"[*] FlipCTL 256x144 UI serving on http://127.0.0.1:{args.port}")

    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(analyzer))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        analyzer.running = False
        server.shutdown()


if __name__ == "__main__":
    main()
