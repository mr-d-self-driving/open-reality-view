#!/usr/bin/env python
"""Interactive 3D viewer for a saved drive (W77): play the drive and move the camera yourself, in a browser.

The world is saved by `run_live.py --save_world DIR` (static map once, movers + our car + ego pose per tick). This
server keeps it on the GPU and renders a frame for every camera the browser asks for (orbit, height, distance,
sideways / forward shift of the look-at point, time). No fixer pass: the 3D world rendered live, with the loose-dot
clean-up and road hole fill of the video pipeline (--raw: the bare point map).

  python scripts/world_viewer.py --world ~/rv_data/worlds/wynwood --port 8765
  then open http://<this machine>:8765 in a browser

Mouse: drag = orbit / height, wheel = distance, right-drag (or shift-drag) = move the look-at point.
Keys: space = play / pause, left / right = step one frame, r = reset the camera, m = full map of the drive
(everything the car has passed, instead of only what is within range of it; needs world_map.npz in the world).
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.compose.background import background  # noqa: E402
from rv.compose.cleanup import clean_render, ground_offset  # noqa: E402
from rv.compose.fill import ground_fill  # noqa: E402
from rv.geometry.camera import intrinsics_from_fov, look_at  # noqa: E402
from rv.splat.raster_metal import render  # noqa: E402
from rv.viz.full_map import load_full_map  # noqa: E402

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Reality View - 3D viewer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 html,body{margin:0;height:100%;background:#111;color:#ddd;font:14px system-ui,sans-serif;overflow:hidden}
 #v{position:absolute;inset:0 0 56px 0;display:flex;align-items:center;justify-content:center}
 #im{max-width:100%;max-height:100%;touch-action:none;user-select:none;-webkit-user-drag:none;cursor:grab}
 #bar{position:absolute;left:0;right:0;bottom:0;height:56px;display:flex;gap:12px;align-items:center;padding:0 14px;background:#1b1b1b}
 button{background:#333;color:#eee;border:0;border-radius:6px;padding:8px 14px;font-size:14px}
 input[type=range]{flex:1} #info{min-width:210px;text-align:right;font-variant-numeric:tabular-nums}
 #help{position:absolute;left:12px;top:10px;background:#000a;padding:6px 10px;border-radius:6px;font-size:12px;line-height:1.5}
</style></head><body>
<div id="v"><img id="im" draggable="false"></div>
<div id="help">drag: orbit / height &nbsp; wheel or pinch: distance &nbsp; right-drag or shift-drag: move look-at point<br>
space: play / pause &nbsp; arrows: step &nbsp; r: reset camera &nbsp; m: full map of the drive</div>
<div id="bar"><button id="pl">Play</button><input id="sl" type="range" min="0" max="__N__" value="0">
<button id="mp" style="display:__MAP__">Full map: off</button><button id="rs">Reset view</button><span id="info"></span></div>
<script>
const N=__N__, HZ=__HZ__; let s={i:0,az:0,h:5.5,d:12,sx:0,sy:0,map:0}; const def=JSON.stringify(s);
new URLSearchParams(location.search).forEach((v,k)=>{ if(k in s && !isNaN(parseFloat(v))) s[k]=parseFloat(v); });  // e.g. ?i=200&az=40&h=8&d=18 opens that moment and view
let playing=false, t0=0, i0=0, busy=false, dirty=true, fps=0, last=performance.now();
const im=document.getElementById('im'), sl=document.getElementById('sl'), info=document.getElementById('info'), pl=document.getElementById('pl');
function ask(){ if(busy) return; if(playing){ s.i=Math.min(N,Math.round(i0+(performance.now()-t0)/1000*HZ)); if(s.i>=N){playing=false;pl.textContent='Play';} dirty=true; sl.value=s.i; }
  if(!dirty) return; dirty=false; busy=true;
  const w=Math.min(1280,Math.round(window.innerWidth*Math.min(2,window.devicePixelRatio||1)/16)*16);
  im.src=`/frame?i=${s.i}&az=${s.az.toFixed(2)}&h=${s.h.toFixed(2)}&d=${s.d.toFixed(2)}&sx=${s.sx.toFixed(2)}&sy=${s.sy.toFixed(2)}&map=${s.map}&w=${w}&_=${Math.random()}`; }
im.onload=()=>{busy=false; const n=performance.now(); fps=0.8*fps+0.2*1000/(n-last); last=n;
  info.textContent=`frame ${s.i}/${N}  t=${(s.i/HZ).toFixed(2)} s  ${fps.toFixed(1)} fps`; };
im.onerror=()=>{busy=false; dirty=true;};
sl.value=s.i; setInterval(ask,15);
let drag=null;
im.addEventListener('pointerdown',e=>{im.setPointerCapture(e.pointerId); drag={x:e.clientX,y:e.clientY,pan:e.button==2||e.shiftKey}; im.style.cursor='grabbing';});
im.addEventListener('pointerup',e=>{drag=null; im.style.cursor='grab';});
im.addEventListener('pointermove',e=>{ if(!drag) return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y; drag.x=e.clientX; drag.y=e.clientY;
  if(drag.pan){ const a=s.az*Math.PI/180, k=s.d/600; s.sx+=(-dy*Math.cos(a)+dx*Math.sin(a))*k*-1; s.sy+=(-dy*Math.sin(a)-dx*Math.cos(a))*k*-1; }
  else { s.az-=dx*0.3; s.h=Math.max(0.6,Math.min(250,s.h+dy*0.05*Math.max(1,s.h/12))); } dirty=true; });
im.addEventListener('contextmenu',e=>e.preventDefault());
im.addEventListener('wheel',e=>{e.preventDefault(); s.d=Math.max(2.5,Math.min(400,s.d*(e.deltaY>0?1.08:0.925))); dirty=true;},{passive:false});
function toggle(){ playing=!playing; pl.textContent=playing?'Pause':'Play'; if(playing){ if(s.i>=N) s.i=0; t0=performance.now(); i0=s.i; } }
const mp=document.getElementById('mp'); function setmap(v){ s.map=v?1:0; mp.textContent='Full map: '+(s.map?'on':'off'); dirty=true; }
mp.onclick=()=>setmap(!s.map); setmap(s.map);
pl.onclick=toggle; sl.oninput=()=>{s.i=+sl.value; if(playing){t0=performance.now(); i0=s.i;} dirty=true;};
document.getElementById('rs').onclick=()=>{const i=s.i, m=s.map; s=JSON.parse(def); s.i=i; s.map=m; dirty=true;};
window.addEventListener('keydown',e=>{ if(e.code=='Space'){e.preventDefault();toggle();}
  if(e.code=='ArrowRight'){s.i=Math.min(N,s.i+1);sl.value=s.i;dirty=true;} if(e.code=='ArrowLeft'){s.i=Math.max(0,s.i-1);sl.value=s.i;dirty=true;}
  if(e.key=='r'){const i=s.i, m=s.map; s=JSON.parse(def); s.i=i; s.map=m; dirty=true;} if(e.key=='m'&&mp.style.display!='none') setmap(!s.map); });
window.addEventListener('resize',()=>{dirty=true;});
</script></body></html>"""


class World:
    def __init__(self, path: Path, dev: torch.device):
        z = np.load(path / "static.npz")
        self.dev = dev
        # the static map one snapshot per second (the live map only keeps what is within range of the car)
        self.snaps = sorted((path / "static").glob("*.npz")) if (path / "static").exists() else []
        self.snap_ticks = [int(p.stem) for p in self.snaps]
        self.scache: dict = {}
        if not self.snaps:
            self.scache[-1] = (torch.from_numpy(z["xyz"]).to(dev), torch.from_numpy(z["rgb"]).to(dev).float() / 255,
                               torch.from_numpy(z["radius"].astype(np.float32)).to(dev))
        self.hfov = float(z["hfov_deg"])
        self.max_px, self.fill, self.near = int(z["max_radius_px"]), int(z["fill_holes"]), float(z["near"])
        self.ticks = sorted((path / "ticks").glob("*.npz"))
        self.cache: dict = {}
        self.goff: dict = {}
        self.clean = True
        self.lock = threading.Lock()
        self.tick0 = int(self.ticks[0].stem) if self.ticks else 0
        self.path = path
        self.has_map = (path / "world_map.npz").exists()
        self.full = None  # the full map of the drive, loaded on first use
        print(f"world: {len(self.snaps)} static snapshots, {len(self.ticks)} frames", flush=True)

    def static_at(self, i: int):
        """Static map for frame index i: the newest snapshot at or before that tick (kept on the GPU, 3 at a time)."""
        if not self.snaps:
            return self.scache[-1]
        t = self.tick0 + i
        k = max(0, int(np.searchsorted(self.snap_ticks, t, side="right")) - 1)
        if k not in self.scache:
            z = np.load(self.snaps[k])
            while len(self.scache) >= 3:
                self.scache.pop(next(iter(self.scache)))
            self.scache[k] = (torch.from_numpy(z["xyz"]).to(self.dev), torch.from_numpy(z["rgb"]).to(self.dev).float() / 255,
                              torch.from_numpy(z["radius"].astype(np.float32)).to(self.dev))
        return self.scache[k]

    def full_map(self):
        """The whole drive as one map (everything that left the live window included, parked vehicles added)."""
        if self.full is None:
            m = load_full_map(self.path)
            self.full = (torch.from_numpy(m[0]).to(self.dev), torch.from_numpy(m[1]).to(self.dev).float() / 255,
                         torch.from_numpy(m[2].astype(np.float32)).to(self.dev))
            print(f"full map: {len(m[0])} points", flush=True)
        return self.full

    def tick(self, i: int):
        if i not in self.cache:
            z = np.load(self.ticks[i])
            if len(self.cache) > 400:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = (torch.from_numpy(z["xyz"]).to(self.dev), torch.from_numpy(z["rgb"]).to(self.dev).float() / 255,
                             torch.from_numpy(z["radius"].astype(np.float32)).to(self.dev), z["T_we"].astype(np.float64))
        return self.cache[i]

    @torch.no_grad()
    def frame(self, i: int, az: float, h: float, d: float, sx: float, sy: float, W: int, full: bool = False) -> bytes:
        W = int(np.clip(W // 16 * 16, 320, 1920))
        H = int(round(W * 9 / 16 / 2) * 2)
        with self.lock:
            dx, dc, dr, T_we = self.tick(int(np.clip(i, 0, len(self.ticks) - 1)))
            a = np.deg2rad(az)
            eye = np.array([sx - d * np.cos(a), sy - d * np.sin(a), h])
            tgt = np.array([sx + 10.0 * np.cos(a), sy + 10.0 * np.sin(a), 0.5])
            T_wc = T_we @ look_at(eye, tgt)
            K = torch.tensor(intrinsics_from_fov(W, H, self.hfov), dtype=torch.float32, device=self.dev)
            T_cw = torch.tensor(np.linalg.inv(T_wc), dtype=torch.float32, device=self.dev)
            full = full and self.has_map
            sx_, sc_, sr_ = self.full_map() if full else self.static_at(int(np.clip(i, 0, len(self.ticks) - 1)))
            mr = max(2, int(round(self.max_px * W / 1440)))
            out = render(torch.cat([sx_, dx]), torch.cat([sc_, dc]), torch.cat([sr_, dr]), K, T_cw, W, H,
                         max_radius_px=mr, fill_holes=self.fill, near=self.near)
            # road height under the car from the map (the ego frame sits ~0.3 m above the road)
            kf = (int(np.clip(i, 0, len(self.ticks) - 1)) // 10, full)
            if kf not in self.goff:
                o_ = ground_offset(sx_, T_we)
                self.goff[kf] = o_ if o_ is not None else 0.33
            gz = float(T_we[2, 3]) - self.goff[kf]
            bg = background(K, T_wc, gz, H, W)
            if self.clean:  # loose dots -> hole fill; holes in the road continue the asphalt round them
                pm = render(dx, dc, dr, K, T_cw, W, H, max_radius_px=mr, fill_holes=1, near=self.near).depth
                T_wct = torch.tensor(T_wc, dtype=torch.float32, device=self.dev)
                al, de = clean_render(out.rgb, out.alpha, out.depth, K, T_wct, gz,
                                      protect=torch.isfinite(pm) & (pm <= out.depth + 0.05))
                img = ground_fill(out.rgb, al, de, K, T_wct, gz, bg, fade_m=250.0 if full else 130.0)
            else:
                img = out.rgb * out.alpha[..., None] + bg * (1 - out.alpha[..., None])
            arr = (img.clamp(0, 1) * 255).byte().cpu().numpy()
        ok, buf = cv2.imencode(".jpg", arr[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--raw", action="store_true", help="show the bare point map (no dot clean-up, no road fill)")
    a = ap.parse_args()
    world = World(Path(a.world).expanduser(), torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    world.clean = not a.raw
    page = (PAGE.replace("__N__", str(len(world.ticks) - 1)).replace("__HZ__", str(a.hz))
            .replace("__MAP__", "inline-block" if world.has_map else "none").encode())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/frame":
                    q = {k: float(v[0]) for k, v in parse_qs(u.query).items() if k != "_"}
                    body = world.frame(int(q.get("i", 0)), q.get("az", 0.0), q.get("h", 5.5), q.get("d", 12.0),
                                       q.get("sx", 0.0), q.get("sy", 0.0), int(q.get("w", 1280)), bool(q.get("map", 0)))
                    ctype = "image/jpeg"
                elif u.path == "/":
                    body, ctype = page, "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"viewer on http://{a.host}:{a.port}  (started {time.strftime('%H:%M:%S')})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
