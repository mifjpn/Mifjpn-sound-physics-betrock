#!/usr/bin/env python3
# Clean-Room MIT Standalone Waveguide Reverb & Occlusion Audio Resource Pack Builder
import os, json, uuid, wave, shutil, zipfile
import numpy as np
from PIL import Image, ImageDraw

SR = 24000
PACK = "Mifjpn-sound-physics-betrock"

def duuid(k): return str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.sound.physics.v1." + k))
def dseed(k): return uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.sound.physics.seed." + k).int & 0xFFFFFFFF

def save_wav(buf_zf, rel, sig):
    pk = float(np.max(np.abs(sig)))
    if pk > 1e-7: sig = sig / pk * 0.80
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    b = io.BytesIO()
    with wave.open(b, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    buf_zf.writestr(rel, b.getvalue())

import io

def make_ir(kind):
    rng = np.random.default_rng(dseed("ir." + kind))
    dur, dec, wet, lp = {"cavern":(0.38,7.5,0.34,4),"canyon":(0.44,6.2,0.32,6),"sub":(0.26,12.0,0.26,16),"vault":(0.36,6.8,0.34,2),"sky":(0.30,9.5,0.22,8)}[kind]
    n = int(SR * dur); ir = np.zeros(n, dtype=np.float64)
    for ms in (17, 37, 61, 97, 149, 211, 283):
        p = int(SR * ms * 0.001)
        while p < n:
            j = min(n - 1, max(1, p + int(rng.integers(-8, 9))))
            ir[j] += (1.0 if rng.random() > 0.5 else -1.0) * np.exp(-dec * (j / SR))
            p += int(SR * ms * 0.001)
    k = np.exp(-np.linspace(0.0, 2.8, lp)); ir = np.convolve(ir, k / np.sum(k), mode="same")
    pk = float(np.max(np.abs(ir)))
    if pk > 1e-7: ir = ir / pk * wet
    ir[0] = 1.0
    return ir

FAMS = {
    "blast_echo":   ("canyon", 0.48, 68.0,   "shock", ["random.explode"]),
    "thunder_roll": ("canyon", 0.58, 54.0,   "rumble",["ambient.weather.thunder","ambient.weather.lightning.impact"]),
    "rain_canopy":  ("sky",    0.32, 920.0,  "drops", ["ambient.weather.rain"]),
    "cave_modal":   ("cavern", 0.54, 118.0,  "drone", ["ambient.cave"]),
    "drip_echo":    ("cavern", 0.22, 780.0,  "bloop", ["drip.water.pointed_dripstone","drip.lava.pointed_dripstone"]),
    "water_occl":   ("sub",    0.38, 145.0,  "hydro", ["liquid.water","ambient.underwater.enter","ambient.underwater.exit"]),
    "splash_echo":  ("cavern", 0.32, 240.0,  "hydro", ["game.player.swim.splash","random.splash"]),
    "lava_chamber": ("cavern", 0.34, 130.0,  "bloop", ["liquid.lava","liquid.lavapop"]),
    "arrow_ric":    ("cavern", 0.24, 1150.0, "chime", ["random.bowhit"]),
    "trident_ring": ("canyon", 0.36, 540.0,  "chime", ["item.trident.hit_ground","item.trident.return","item.trident.thunder"]),
    "amethyst_res": ("vault",  0.36, 1420.0, "chime", ["chime.amethyst_block","resonate.amethyst_block"]),
    "portal_swirl": ("vault",  0.50, 190.0,  "drone", ["portal.portal","portal.travel"]),
}

def build():
    root = os.path.dirname(os.path.abspath(__file__))
    irs = {k: make_ir(k) for k in ("cavern","canyon","sub","vault","sky")}
    out = os.path.join(root, PACK + ".mcpack")
    sdefs, cnt = {}, 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for fk, (irk, dur, f0, mode, evs) in FAMS.items():
            pool = []
            for i in range(1, 6):
                rng = np.random.default_rng(dseed(f"{fk}.{i}"))
                n = int(SR * dur); t = np.linspace(0.0, dur, n, endpoint=False); f = f0 * float(rng.uniform(0.92, 1.09))
                ns = rng.normal(0.0, 1.0, n)
                if mode == "shock": dry = 0.8 * np.sin(2*np.pi*f*(1+3*np.exp(-t*40))*t)*np.exp(-t*14) + 0.5*ns*np.exp(-t*22)
                elif mode == "rumble":
                    k = np.exp(-np.linspace(0,3,20)); dry = np.convolve(ns, k/np.sum(k), mode="same")*np.exp(-t*3.0) + 0.35*np.sin(2*np.pi*f*t)*np.exp(-t*6)
                elif mode == "drops":
                    dry = np.zeros(n)
                    for _ in range(22):
                        p = int(rng.uniform(0, dur-0.02)*SR); ln = int(rng.integers(24, 64)); dt = np.linspace(0, ln/SR, ln, endpoint=False)
                        dry[p:p+ln] += np.sin(2*np.pi*float(rng.uniform(750, 2300))*dt)*np.exp(-dt*140)
                elif mode == "drone": dry = (np.sin(np.pi*t/dur)**1.2)*(0.5*np.sin(2*np.pi*f*t)+0.35*np.sin(2*np.pi*f*1.5*t))
                elif mode == "bloop": dry = np.sin(2*np.pi*np.cumsum(np.linspace(f*0.65, f*1.75, n))/SR)*np.exp(-t*24)
                elif mode == "hydro":
                    k = np.exp(-np.linspace(0,3.2,18)); dry = np.convolve(ns, k/np.sum(k), mode="same")*np.exp(-t*10) + 0.3*np.sin(2*np.pi*f*t)*np.exp(-t*16)
                else: dry = sum((0.55/(j+1))*np.sin(2*np.pi*f*r*t)*np.exp(-t*(11+4*j)) for j, r in enumerate((1.0, 2.0, 3.01)))
                wet = np.convolve(dry, irs[irk], mode="full")[:n + len(irs[irk])//2]
                wet[-360:] *= np.linspace(1.0, 0.0, 360)
                rel = f"sounds/mifjpn_sound_physics/{fk}_{i}"
                save_wav(zf, rel + ".wav", wet); cnt += 1
                pool.append({"name": rel, "volume": 0.78, "pitch": round(0.95 + 0.02*i, 2)})
            cat = "weather" if "weather" in evs[0] else ("ambient" if "ambient" in evs[0] else "block")
            for ev in evs: sdefs[ev] = {"category": cat, "sounds": pool}

        zf.writestr("sounds/sound_definitions.json", json.dumps({"format_version": "1.20.20", "sound_definitions": sdefs}, indent=2))
        zf.writestr("manifest.json", json.dumps({
            "format_version": 2,
            "header": {"name": "Mifjpn Sound Physics (Bedrock)", "description": "Standalone 24kHz Waveguide Reverb & Occlusion Audio Pack (Zero Visual/Behavior Interference / MIT)", "uuid": duuid("hdr"), "version": [1,0,0], "min_engine_version": [1,26,0]},
            "modules": [{"type": "resources", "description": "Waveguide Spatial Audio", "uuid": duuid("res"), "version": [1,0,0]}]
        }, indent=2))
        ic = Image.new("RGBA", (128, 128), (14, 20, 32, 255)); d = ImageDraw.Draw(ic)
        d.rectangle([3, 3, 124, 124], outline=(96, 178, 255, 240), width=3)
        for r in (16, 30, 44, 56): d.ellipse([64-r, 64-r, 64+r, 64+r], outline=(96, 178, 255, 225 - r*2), width=2)
        ib = io.BytesIO(); ic.save(ib, format="PNG"); zf.writestr("pack_icon.png", ib.getvalue())
    print(f"[SoundPhysics OK] {cnt} WAVs -> {out}")

if __name__ == "__main__": build()
