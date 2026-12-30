#!/usr/bin/env python3
"""seekho.py - learn how a reference video is made, compare ours with it, and check our own finished video.

  naapo  VIDEO --out DIR            measure: shots, camera moves, look, flashes, big moments, tempo, cuts on the beat
  tulna  OURS_DIR REF_DIR           how far our measured video is from the measured reference, and what to change
  jaanch VIDEO [--story story.json] defects in a finished video: lost frames, wrong cuts, black, frozen, flicker, jumps

Needs numpy and ffmpeg only:
  uv run --with numpy python seekho.py ...
Learns timing, camera and light only.  Never take a reference's pictures, characters or story."""
import argparse, json, os, re, subprocess as sp, sys
import numpy as np

FF = next((d + '/' for d in ('/opt/homebrew/bin', '/usr/local/bin', '/usr/bin') if os.path.exists(d + '/ffmpeg')), '')
r3 = lambda v: round(float(v), 3)


def probe(p):
    j = json.loads(sp.run([FF + 'ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_type,width,height,avg_frame_rate,nb_frames,channels', '-of', 'json', p], capture_output=True, text=True).stdout or '{}')
    if not j.get('streams'): sys.exit(f'Video nahi khuli: {p}')
    v = next((s for s in j['streams'] if s['codec_type'] == 'video'), None); a = next((s for s in j['streams'] if s['codec_type'] == 'audio'), None)
    if not v: sys.exit('Isme video hai hi nahi')
    n, d = v['avg_frame_rate'].split('/'); return dict(w=v['width'], h=v['height'], fps=float(n) / float(d), dur=float(j['format']['duration']), frames=int(v.get('nb_frames') or 0), audio=bool(a), ch=a and a.get('channels'))


def frames(p, info, W=96, crop=None, limit=180):
    cw, ch = (crop[2], crop[3]) if crop else (info['w'], info['h']); H = max(16, round(W * ch / cw / 2) * 2)
    vf = (f'crop={cw}:{ch}:{crop[0]}:{crop[1]},' if crop else '') + f'scale={W}:{H}:flags=area,format=rgb24'
    raw = sp.run([FF + 'ffmpeg', '-v', 'error', '-t', str(limit), '-i', p, '-vf', vf, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8); n = len(a) // (W * H * 3); return a[:n * W * H * 3].reshape(n, H, W, 3)


def gray(f): return (f.astype(np.float32) @ np.array([.299, .587, .114], np.float32)) / 255


def find_crop(p, info):
    """phone recording or letterbox: keep only the band that really moves, and only when the rest is dead still"""
    n = 14; g = []
    for k in range(n):
        q = sp.run([FF + 'ffmpeg', '-v', 'error', '-ss', str((k + .5) / n * info['dur']), '-i', p, '-frames:v', '1', '-vf', 'scale=108:192:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
        if len(q) == 108 * 192: g.append(np.frombuffer(q, np.uint8).reshape(192, 108) / 255)
    if len(g) < 5: return None
    sd = np.std(g, 0); out = []
    for ax, size in ((1, info['h']), (0, info['w'])):
        m = sd.mean(ax); live = m > max(.012, m.max() * .12); i = np.where(live)[0]
        if not len(i): return None
        a, b = i[0], i[-1] + 1; dead = np.r_[m[:a], m[b:]]
        if len(dead) < .08 * len(m) or dead.max() > .010: a, b = 0, len(m)
        out.append((int(a / len(m) * size) // 2 * 2, int((b - a) / len(m) * size) // 2 * 2))
    (y, h), (x, w) = out; return None if w * h > .9 * info['w'] * info['h'] else (x, y, w, h)


def cuts_of(F, fps):
    """hard cuts from picture structure.  Each frame is normalised first, so a flash or a fade in light is not a cut."""
    n, H, W, _ = F.shape; b = max(1, W // 24); S = F[:, :H // b * b, :W // b * b].reshape(n, H // b, b, W // b, b, 3).mean((2, 4)).astype(np.float32) / 255
    V = S.reshape(n, -1); lum = V.mean(1); sd = V.std(1); ok = sd > .012; Z = (V - lum[:, None]) / np.maximum(sd, 1e-4)[:, None]; dist = np.zeros(n); last = None
    for i in range(n):
        if not ok[i]: continue
        if last is not None: dist[i] = 1 - float((Z[i] * Z[last]).mean())
        last = i
    cut = []
    for i in np.where(dist > .16)[0]:
        near = np.r_[dist[max(0, i - 9):i], dist[i + 1:i + 10]]; base = np.median(near) if len(near) else 0
        if dist[i] < max(.16, 5 * base) or dist[i] < near.max() * .999 and any(abs(i - c) < 4 for c in cut): continue
        # still the same picture a moment later than a moment before?  then it was only a flash or a passing object
        a = [k for k in range(max(0, i - 5), i) if ok[k] and .05 < lum[k] < .93][:1]; c = [k for k in range(i, min(n, i + 9)) if ok[k] and .05 < lum[k] < .93][-1:]
        if a and c and 1 - float((Z[a[0]] * Z[c[0]]).mean()) < .13: continue
        if cut and i - cut[-1] < max(3, .12 * fps): continue
        cut.append(int(i))
    soft = []; w = max(4, int(.35 * fps))      # slow change of picture: dissolve, wipe or whip pan
    for i in range(w, n - w, 2):
        if ok[i - w] and ok[i + w] and not any(i - w <= c <= i + w for c in cut) and 1 - float((Z[i - w] * Z[i + w]).mean()) > .75 and (not soft or i - soft[-1] > fps): soft.append(i)
    return cut, soft, dist, lum


def register(a, b, it=14):
    """how picture a moved to become picture b: shift x, shift y, zoom, turn.  Robust, so a walking person does not count as camera."""
    from numpy.linalg import lstsq
    p = np.zeros(4)
    def down(z): h, w = z.shape[0] // 2 * 2, z.shape[1] // 2 * 2; return z[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    P = [(a, b)]
    while min(P[-1][0].shape) > 28: P.append(tuple(map(down, P[-1])))
    for lv in range(len(P) - 1, -1, -1):
        A, B = P[lv]; H, W = A.shape; y, x = np.mgrid[0:H, 0:W].astype(np.float64); X = x - (W - 1) / 2; Y = y - (H - 1) / 2; sc = 2 ** lv; gy, gx = np.gradient(A)
        J = np.stack([gx, gy, gx * X + gy * Y, gy * X - gx * Y], -1).reshape(-1, 4)
        for _ in range(it):
            tx, ty = p[0] / sc, p[1] / sc; U = X * (1 + p[2]) - Y * p[3] + tx + (W - 1) / 2; V = Y * (1 + p[2]) + X * p[3] + ty + (H - 1) / 2
            inside = (U > 0) & (U < W - 1.01) & (V > 0) & (V < H - 1.01); u = np.clip(U, 0, W - 1.01); v = np.clip(V, 0, H - 1.01); i, j = u.astype(int), v.astype(int); f, g = u - i, v - j
            w = B[j, i] * (1 - f) * (1 - g) + B[j, i + 1] * f * (1 - g) + B[j + 1, i] * (1 - f) * g + B[j + 1, i + 1] * f * g; e = (A - w); e -= np.median(e[inside]) if inside.any() else 0
            s = 1.4826 * np.median(np.abs(e[inside])) + 1e-3 if inside.any() else 1; k = inside / (1 + (e / (2.2 * s)) ** 2); q = np.sqrt(k).ravel()[:, None]
            d = lstsq(J * q, (e.ravel()[:, None] * q)[:, 0], rcond=None)[0]; p += [d[0] * sc, d[1] * sc, d[2], d[3]]
            if abs(d[0]) + abs(d[1]) < .003 and abs(d[2]) < 1e-5: break
    return p


def camera(F, a, b, fps):
    n = max(3, min(9, int((b - a) / fps * 4) + 1)); idx = np.unique(np.linspace(a, b - 1, n).astype(int)); G = [gray(F[i]).astype(np.float64) for i in idx]; H, W = G[0].shape; tot = np.zeros(4); used = 0; seg = []
    for i, j, x, y in zip(idx, idx[1:], G, G[1:]):
        if min(x.std(), y.std()) < .02 or abs(x.mean() - y.mean()) > .2: continue
        p = register(x, y)
        if abs(p[0]) > W * .5 or abs(p[1]) > H * .5 or abs(p[2]) > .5: continue
        tot += p; used += (j - i) / fps; seg.append(np.hypot(p[0], p[1]) / W + abs(p[2]) / 2)
    if used < .08: return dict(kind=['pata nahi'], zoom=0, pan=0, tilt=0, turn=0, pace='?')
    z, px, ty, tu = tot[2] / used, tot[0] / W / used, tot[1] / H / used, tot[3] / used; k = []
    if abs(z) > .012: k.append('paas jaana' if z > 0 else 'door hatna')
    if abs(px) > .015: k.append('baayein' if px > 0 else 'daayein')      # picture slides right = camera goes left
    if abs(ty) > .015: k.append('upar' if ty > 0 else 'neeche')
    if abs(tu) > .02: k.append('ghoomna')
    s = max(abs(z), abs(px), abs(ty), abs(tu)); return dict(kind=k or ['sthir'], zoom=r3(z), pan=r3(px), tilt=r3(ty), turn=r3(tu), pace='sthir' if not k else 'dheema' if s < .05 else 'madhyam' if s < .15 else 'tez')


def palette(px, k=5):
    px = px[::max(1, len(px) // 5000)].astype(np.float64); c = px[np.argsort(px.sum(1))[np.linspace(0, len(px) - 1, k).astype(int)]]
    for _ in range(12): l = ((px[:, None] - c[None]) ** 2).sum(2).argmin(1); c = np.array([px[l == i].mean(0) if (l == i).any() else c[i] for i in range(k)])
    o = np.argsort(-np.bincount(l, minlength=k)); return ['#%02X%02X%02X' % tuple(int(q) for q in c[i]) for i in o]


def look(F, a, b):
    p = F[a:b:max(1, (b - a) // 6)].reshape(-1, 3).astype(np.float32); l = (p @ np.array([.299, .587, .114], np.float32)) / 255; rg = p[:, 0] - p[:, 1]; yb = (p[:, 0] + p[:, 1]) / 2 - p[:, 2]
    return dict(roshni=r3(l.mean()), contrast=r3(l.std()), andhera=r3((l < .10).mean()), rang=r3((np.hypot(rg.std(), yb.std()) + .3 * np.hypot(rg.mean(), yb.mean())) / 255), garam=r3((p[:, 0] - p[:, 2]).mean() / 255), palette=palette(p))


def held(F, a, b):
    """drawings per second: how often the picture really changes (anime holds a drawing for 2-3 frames)"""
    d = np.abs(np.diff(F[a:b].astype(np.int16), axis=0)); d = np.sort(d.reshape(len(d), -1), 1)[:, -max(20, d[0].size // 100):].mean(1); hi = np.percentile(d, 90); return r3((d > max(2.5, .30 * hi)).mean()) if hi > 2.5 else 0.


def sound(p, info):
    if not info['audio']: return dict(hai=False)
    g = lambda pan: np.frombuffer(sp.run([FF + 'ffmpeg', '-v', 'error', '-i', p, '-vn', '-af', pan, '-ar', '22050', '-ac', '1', '-f', 'f32le', '-'], capture_output=True).stdout, np.float32)
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9) if len(x) else -120
    y = g('anull') if info['ch'] == 1 else g('pan=mono|c0=.5*c0+.5*c1'); L = y if info['ch'] == 1 else g('pan=mono|c0=c0'); flip = db(y) < db(L) - 10; y = L if flip else y      # opposite channels cancel in mono
    if db(y) < -50 or len(y) < 22050 * 2: return dict(hai=True, chup=True)
    hop, N = 256, 1024; n = (len(y) - N) // hop; M = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y, N)[::hop][:n] * np.hanning(N), axis=1)); fr = 22050 / hop
    e = np.geomspace(2, 512, 33).astype(int); B = np.log1p(200 * np.stack([M[:, a:max(b, a + 1)].mean(1) for a, b in zip(e, e[1:])], 1)); on = np.maximum(0, np.diff(B, axis=0)).mean(1); on = np.r_[0, on]; on = np.maximum(0, on - np.convolve(on, np.ones(87) / 87, 'same')); on /= on.std() + 1e-9
    f = np.fft.rfft(on, 2 * len(on)); ac = np.fft.irfft(np.abs(f) ** 2)[:len(on)]; lag = np.arange(int(fr * 60 / 200), int(fr * 60 / 55)); sc = np.array([ac[k] + .5 * ac[min(2 * k, len(ac) - 1)] for k in lag]) * np.exp(-.5 * (np.log2(60 * fr / lag / 115) / .8) ** 2); T = int(lag[sc.argmax()])
    if 0 < T < len(ac) - 1: q = ac[T - 1] - 2 * ac[T] + ac[T + 1]; Tf = T + (.5 * (ac[T - 1] - ac[T + 1]) / q if q else 0)
    C = on.copy(); bk = np.full(len(on), -1); w = np.arange(-int(2 * T), -int(T / 2)); pen = -100 * np.log(-w / T) ** 2      # beat path: strong onsets, steady spacing
    for i in range(2 * T, len(on)): v = C[i + w] + pen; j = int(v.argmax()); C[i] = on[i] + v[j]; bk[i] = i + w[j]
    i = int(len(C) - T + C[-T:].argmax()); beats = []
    while i >= 0: beats.append(i); i = bk[i]
    beats = [r3((k * hop + N / 2) / 22050) for k in beats[::-1]]; conf = r3(ac[T] / ac[0]); h = 22050 // 4; lv = np.array([db(y[k:k + h]) for k in range(0, len(y) - h, h)]); sm = np.convolve(lv, np.ones(4) / 4, 'same')
    rise = sorted(((sm[k:k + 4].mean() - sm[k - 6:k].mean(), k / 4) for k in range(6, len(sm) - 4)), reverse=True); up = []
    for q, t in rise:
        if q > 3 and all(abs(t - u) > 3 for u in up): up.append(t)
        if len(up) == 3: break
    return dict(hai=True, chup=False, ulta_phase=bool(flip), bpm=round(float(60 * fr / Tf), 1), taal_pakki=conf, bharosa='pakka' if conf > .5 else 'kachcha, kaan se milao', beats=beats, awaaz_uthi=sorted(up))


def flashes(lum, fps):
    o = []; w = max(2, int(fps * .4))
    for i in range(2, len(lum) - 2):
        c = np.median(np.r_[lum[max(0, i - w):i], lum[i + 1:i + w + 1]])
        if (lum[i] > .72 and lum[i] - c > .2 or lum[i] < .03 and c - lum[i] > .12) and (not o or i / fps - o[-1] > .5): o.append(i / fps)
    return [r3(t) for t in o]


def naapo(p, out):
    os.makedirs(out, exist_ok=True); I = probe(p); crop = find_crop(p, I); F = frames(p, I, crop=crop); fps, n = I['fps'], len(F); cut, soft, dist, lum = cuts_of(F, fps); E = [0, *cut, n]; S = []
    for k, (a, b) in enumerate(zip(E, E[1:]), 1): S.append(dict(shot=k, start=r3(a / fps), end=r3(b / fps), len=r3((b - a) / fps), camera=camera(F, a, b, fps), look=look(F, a, b), badalte_frame=held(F, a, b) if b - a > 5 else None))
    au = sound(p, I); g = np.stack([gray(f)[::2, ::2] for f in F]); mv = np.r_[0, np.abs(np.diff(g, axis=0)).mean((1, 2))]; mv[[c for c in cut]] = 0; w = max(3, int(fps * .5)); mv = np.convolve(mv, np.ones(w) / w, 'same'); L = np.array([s['len'] for s in S]); fl = flashes(lum, fps); near = np.zeros(n)
    for c in cut: near += np.exp(-((np.arange(n) - c) / fps / .8) ** 2)
    ten = mv / (mv.max() + 1e-9) + .6 * near / (near.max() + 1e-9)
    for t in fl: ten += .8 * np.exp(-((np.arange(n) / fps - t) / .4) ** 2)
    pk = []
    for i in np.argsort(-ten):
        if all(abs(i - q) > 2 * fps for q in pk): pk.append(int(i))
        if len(pk) == 3: break
    R = dict(file=os.path.basename(p), video={k: (r3(v) if isinstance(v, float) else v) for k, v in I.items()}, crop=crop, shots=S, soft=[r3(i / fps) for i in soft], flash=fl, bade_pal=sorted(r3(q / fps) for q in pk), audio=au, look=look(F, 0, n))
    R['chaal'] = dict(shots=len(S), median_len=r3(np.median(L)), sabse_chhota=r3(L.min()), sabse_lamba=r3(L.max()), cut_per_10s=r3(10 * len(cut) / (n / fps)), camera_chalta=r3(sum(s['camera']['kind'] != ['sthir'] for s in S) / len(S)), camera_raftaar=r3(np.median([max(abs(s['camera'][k]) for k in ('zoom', 'pan', 'tilt')) for s in S])), pehla_cut=r3(cut[0] / fps) if cut else None)
    if au.get('beats') and cut:
        B = np.array(au['beats']); hit = np.mean([np.abs(B - c / fps).min() < .07 for c in cut]); luck = min(1, .14 * au['bpm'] / 60); R['chaal'].update(cut_taal_par=r3(hit), itna_to_kismat_se=r3(luck))
    json.dump(R, open(out + '/naap.json', 'w'), indent=1, ensure_ascii=False)
    for s in S:      # three moments of every shot, one file each shot, to look at with my own eyes
        d = s['len']; t = [s['start'] + d * q for q in (.12, .5, .88)]; vf = (f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}," if crop else '') + 'scale=300:-2'
        sp.run([FF + 'ffmpeg', '-v', 'error', '-y', *sum((['-ss', f'{x:.3f}', '-i', p] for x in t), []), '-filter_complex', ''.join(f'[{i}]trim=end_frame=1,{vf}[a{i}];' for i in range(3)) + '[a0][a1][a2]hstack=3', '-frames:v', '1', f"{out}/shot_{s['shot']:02d}.jpg"])
    c = R['chaal']; print(f"{R['file']}: {I['w']}x{I['h']} {fps:.2f}fps {n / fps:.1f}s" + (f"  (asli tasveer {crop[2]}x{crop[3]})" if crop else '')); print('  shots', len(S), '| beech ki lambai', c['median_len'], 's | har 10s mein cut', c['cut_per_10s'], '| camera chalta', f"{c['camera_chalta']:.0%}")
    for s in S: print(f"  #{s['shot']:02d} {s['start']:6.2f}-{s['end']:6.2f}  {'+'.join(s['camera']['kind']):22s} {s['camera']['pace']:8s} roshni {s['look']['roshni']:.2f} rang {s['look']['rang']:.2f}  {' '.join(s['look']['palette'][:3])}")
    print('  flash', fl, '| dheema badlaav', R['soft'], '| bade pal', R['bade_pal']); print('  awaaz', {k: v for k, v in au.items() if k != 'beats'}, {k: c[k] for k in ('cut_taal_par', 'itna_to_kismat_se') if k in c}); return R


def tulna(a, b):
    A, B = (json.load(open(d + '/naap.json')) for d in (a, b)); say = []; sc = {}
    def cmp(name, x, y, tol, hint):
        if x is None or y is None: return
        d = abs(x - y) / tol; sc[name] = round(100 * max(0, 1 - d / 2))
        if d > 1: say.append(f'{name}: hamara {x}, reference {y}. ' + hint[x < y])
    p, q = A['chaal'], B['chaal']; u, v = A['look'], B['look']
    cmp('shot ki lambai', p['median_len'], q['median_len'], max(.25, .3 * q['median_len']), ('Shots chhote karo', 'Shots ko thoda rukne do')); cmp('cut ki raftaar', p['cut_per_10s'], q['cut_per_10s'], max(.6, .3 * q['cut_per_10s']), ('Cut kam karo', 'Cut badhao')); cmp('pehla cut', p['pehla_cut'], q['pehla_cut'], max(.4, .4 * (q['pehla_cut'] or 1)), ('Hook jaldi badlo', 'Pehla shot thoda aur rakho'))
    cmp('camera chalta', p['camera_chalta'], q['camera_chalta'], .25, ('Kuch shots mein camera roko', 'Zyada shots mein camera chalao')); cmp('camera raftaar', p['camera_raftaar'], q['camera_raftaar'], max(.02, .5 * q['camera_raftaar']), ('Camera dheema karo', 'Camera tez karo'))
    cmp('roshni', u['roshni'], v['roshni'], .10, ('Thoda andhera karo', 'Roshni badhao')); cmp('contrast', u['contrast'], v['contrast'], .06, ('Contrast kam', 'Contrast badhao')); cmp('rang', u['rang'], v['rang'], .10, ('Rang halke karo', 'Rang gehre karo')); cmp('garmahat', u['garam'], v['garam'], .12, ('Rang thande karo', 'Rang garam karo')); cmp('taal par cut', p.get('cut_taal_par'), q.get('cut_taal_par'), .25, ('', 'Cut ko beat par lao'))
    sc['kul'] = round(np.mean(list(sc.values()))); json.dump(dict(score=sc, badlo=say), open(a + '/tulna.json', 'w'), indent=1, ensure_ascii=False); print('milan (100 = reference jaisa):', sc); print('\n'.join('  - ' + s for s in say) or '  bada farq nahi'); return sc, say


def story_cuts(f):
    k = json.load(open(f)); n = 0; o = []; ev = []
    for s in k['shots']:
        if n: o.append(n)
        vf = s.get('env', {}).get('VF')
        if vf: ck = int(vf.split(',')[1]); ev += [n + ck - s['from']] if s['from'] <= ck <= s['to'] else []
        n += s['to'] - s['from'] + 1
    ph = n if k.get('photo') else None; return o, n + (k['photo']['len'] if ph else 0), ph, ev


def jaanch(p, story=None, out=None):
    I = probe(p); F = frames(p, I); fps, n = I['fps'], len(F); cut, soft, dist, lum = cuts_of(F, fps); bad = []; note = []; plan = None; click = []; g = np.stack([gray(f) for f in F]); d = np.r_[0, np.abs(np.diff(g, axis=0)).mean((1, 2))]
    pts = sorted(float(x) for x in re.findall(r'[\d.]+', sp.run([FF + 'ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', p], capture_output=True, text=True).stdout)); gap = [r3(a) for a, b in zip(pts, pts[1:]) if b - a > 1.5 / fps]
    if gap: bad.append(f'frame gayab: {gap}')
    if (I['w'], I['h']) != (1080, 1920): bad.append(f"size {I['w']}x{I['h']}, 1080x1920 chahiye")
    if story:
        plan, tot, ph, click = story_cuts(story)
        if n != tot: bad.append(f'{n} frame hain, plan mein {tot}')
        miss = [c for c in plan if not any(abs(c - k) <= 1 for k in cut)]; extra = [k for k in cut if not any(abs(c - k) <= 1 for c in plan + ([ph] if ph else []))]
        if miss: note.append(f'plan ke cut saaf nahi dikhe: {[r3(c / fps) for c in miss]}')
        if extra: bad.append(f'bina plan ka cut: {[r3(c / fps) for c in extra]}')
    if not story:      # without the plan a sudden jump inside a shot looks like a cut: say so instead of passing silently
        q = [0, *cut, n]; tiny = [r3(x / fps) for x, y in zip(q, q[1:]) if (y - x) / fps < .35]
        if tiny: bad.append(f'bahut chhota shot, shayad jhatka: {tiny}')
        note.append(f'plan nahi diya: khud dekho ki ye sab asli cut hain: {[r3(c / fps) for c in cut]}')
    dark = [i for i in range(n) if lum[i] < .03]; blk = [r3(i / fps) for i in dark if not any(abs(i - c) <= 1 for c in click)]
    if blk: bad.append(f'kaala frame: {blk}')
    if lum[-1] < .03: bad.append('ant kaale par hai, loop tootega')
    run = 0
    for i in range(1, n + 1):
        if i < n and d[i] < .0006: run += 1; continue
        if run / fps >= 1: bad.append(f'{r3((i - run) / fps)}s par {r3(run / fps)}s tak sab jama hua')
        run = 0
    E = [0, *sorted(set(cut + (plan or []))), n]
    for a, b in zip(E, E[1:]):
        skip = {i for c in click for i in range(c - 1, c + 9)}; k = [i for i in range(a + 2, b - 2) if i not in skip]
        if len(k) < 8: continue
        for i in k:      # flicker: light jumps for one or two frames and comes back
            if min(abs(lum[i] - lum[i - 1]), abs(lum[i] - lum[i + 1])) > .02 and abs(lum[i - 1] - lum[i + 1]) < .008: bad.append(f'flicker {r3(i / fps)}s')
            near = np.sort(np.r_[d[max(a + 1, i - 8):i], d[i + 1:min(b, i + 9)]])      # third largest nearby: poses held on twos do not hide or fake a jump
            if d[i] > max(.015, 3.5 * near[-3]): bad.append(f'jhatka {r3(i / fps)}s')
    Z = lambda f: (lambda q: (q - q.mean()) / (q.std() + 1e-6))(gray(f)[::6, ::6]); note.append(f'loop: aakhri aur pehle frame ka milan {float((Z(F[0]) * Z(F[-1])).mean()):.2f} (1 = bilkul jud jaata hai)')
    R = dict(file=os.path.basename(p), frames=n, fps=r3(fps), awaaz=I['audio'], cut=[r3(c / fps) for c in cut], galti=bad, note=note); print(json.dumps(R, indent=1, ensure_ascii=False)); print('PAAS' if not bad else 'THEEK KARO'); out and json.dump(R, open(out, 'w'), indent=1, ensure_ascii=False); return R


if __name__ == '__main__':
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = q.add_subparsers(dest='k', required=True)
    x = s.add_parser('naapo'); x.add_argument('video'); x.add_argument('--out', required=True); x = s.add_parser('tulna'); x.add_argument('ours'); x.add_argument('ref'); x = s.add_parser('jaanch'); x.add_argument('video'); x.add_argument('--story'); x.add_argument('--out')
    a = q.parse_args()
    if a.k == 'naapo': naapo(a.video, a.out)
    elif a.k == 'tulna': tulna(a.ours, a.ref)
    else: sys.exit(1 if jaanch(a.video, a.story, a.out)['galti'] else 0)
