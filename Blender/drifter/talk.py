"""Turns a voice into mouth shapes, one 20 ms piece at a time, the way the game's voice chat hands it over (16 kHz, mono, 320 samples).
Nothing here looks at words: loudness opens the jaw, the balance of the bands tells ah from ee from oo, hiss shows the teeth, a sudden
dip while somebody speaks closes the lips. Plain arithmetic and one small FFT, so it can be carried over to C# line by line."""
import numpy as np
RATE, HOP, WIN = 16000, 320, 512
SHAPES = ("Open", "Wide", "Round", "Press", "Teeth")
BANDS = dict(full=(90, 3400), low=(90, 520), up=(520, 3400), f1=(290, 520), f1b=(520, 800), open=(560, 1150), back=(700, 1900), gap=(1200, 1900), front=(2100, 3100), deep=(90, 1500), high=(2400, 7700), sh=(1900, 3700), s=(4300, 7700))
LOOK, BACK = 5, 8          # pieces it looks ahead (100 ms, the game holds 120 ms of voice in store) and remembers
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(min(max(x, 0.), 1.))
db = lambda e: 10 * np.log10(e + 1e-12)

class Talker:
    """push(320 samples in -1..1) -> weights of the five shapes for the piece LOOK pieces ago"""
    def __init__(self):
        self.buf = np.zeros(WIN); self.win = np.hanning(WIN + 1)[:WIN]; f = np.fft.rfftfreq(WIN, 1 / RATE); self.sel = {k: (f >= a) & (f < b) for k, (a, b) in BANDS.items()}; self.peak = -36.; self.w = np.zeros(5); q = {k: -90. for k in BANDS}; q["peak"] = self.peak; self.past = [q] * (LOOK + BACK + 1); self.keep = 0.; self.log = None
    def push(self, s):
        dt = HOP / RATE; self.buf = np.concatenate([self.buf[HOP:], s]); p = np.abs(np.fft.rfft(self.buf * self.win)) ** 2 / (WIN * WIN * .375 / 2); E = {k: db(p[m].sum()) for k, m in self.sel.items()}
        self.peak = max(self.peak - 5 * dt, E["full"], -40.); E["peak"] = self.peak; self.past = self.past[1:] + [E]          # how loud this voice gets: up at once, down 5 dB a second, so quiet and loud talkers open alike
        e = self.past[BACK]; peak = max(q["peak"] for q in self.past[BACK:]); before = max(q["full"] for q in self.past[BACK - 5:BACK]); after = max(q["full"] for q in self.past[BACK + 1:]); level = e["full"]
        loud = ss((level - (peak - 25)) / 22); hiss = ss((e["high"] - e["deep"] + 4) / 9) * ss((e["high"] - (peak - 32)) / 10)
        d = e["open"] - e["f1"]; fr = e["front"] - e["back"]; ah = ss((d + 8) / 18); wide = ss((fr + 9) / 11)          # ah: first resonance high; ee: second one above 2100 Hz
        oo = ss((-4 - fr) / 7) * ss((e["f1"] - e["f1b"] - 4) / 6); oh = ss((e["open"] - e["gap"] - 13) / 8) * (1 - ss((d - 4) / 8)); rnd = max(oo, oh) * (1 - wide)
        dip = min(before, after) - level; burst = ss((max(q["s"] for q in self.past[BACK:BACK + 4]) - (peak - 30)) / 8); dull = ss((e["low"] - e["up"] - 4) / 5)          # a sudden hole in mid-word: b, p, m close the lips, t and k (a sharp burst follows) hardly
        hole = ss((dip - 6.5 + 3 * dull) / 5) * (1 - hiss) * ss((min(before, after) - (peak - 24)) / 6); start = ss((after - level - 6) / 5) * dull * ss((level - (peak - 26)) / 6); end = ss((before - level - 6) / 5) * dull * ss((level - (peak - 28)) / 6)          # and the hum of an m at the beginning or the end
        press = max(hole * (1 - .75 * burst), start, end) * (1 - hiss); self.keep = .06 if press > .5 else self.keep - dt; press = max(press, .9 * (self.keep > 0)); v = (1 - max(press, hole)) * (1 - hiss); sh = hiss * ss((e["sh"] - e["s"] + 6) / 7)
        t = np.array([(.80 * loud * (.36 + .64 * ah) * v + .06 * hiss) * (1 - .80 * rnd), .85 * wide * loud * v + .18 * (hiss - sh), min(1.35 * rnd * loud * v + .85 * sh, 1.), .95 * press, .85 * hiss - .25 * sh])
        up = np.array([.030, .040, .045, .016, .022]); dn = np.array([.050, .060, .065, .034, .045]); self.w = self.w + (t - self.w) * (1 - np.exp(-dt / np.where(t > self.w, up, dn))); self.log = dict(e, loud=loud, hiss=hiss, ah=ah, fr=fr, wide=wide, oo=oo, oh=oh, dip=dip, hole=hole, start=start, end=end, burst=burst, sh_=sh, peak=peak); o = self.w.copy(); o[[0, 1, 2, 4]] *= 1 - ss(self.w[3] / .75); return o          # pressed lips are shut: whatever else was going on fades out completely

def read(f):
    import wave
    w = wave.open(f); assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2); return np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.
def curves(a):
    """times (middle of what was heard) and weights"""
    T = Talker(); a = np.r_[a, np.zeros(HOP * (LOOK + 1))]; n = len(a) // HOP; W = np.array([T.push(a[i * HOP:(i + 1) * HOP]) for i in range(n)])[LOOK:]; return (np.arange(len(W)) + 1) * HOP / RATE - WIN / RATE / 2, W
def sample(a, fps, lead=.035):
    """weights for the pictures of a video; the mouth is a touch ahead of the sound, as with real people (the game has 120 ms in store)"""
    t, W = curves(a); q = np.arange(int(len(a) / RATE * fps)) / fps + lead; return np.stack([np.interp(q, t, W[:, k]) for k in range(5)], 1)

def picture(f, out, w=1800):
    """what was heard and what the mouth does with it"""
    from PIL import Image, ImageDraw
    a = read(f); t, W = curves(a); n = len(t); im = Image.new("RGB", (w, 160 + 5 * 62 + 24), (18, 19, 21)); d = ImageDraw.Draw(im); L = len(a) / RATE; X = lambda s: s / L * w
    S = np.array([db(np.abs(np.fft.rfft(a[max(0, i * 160 - 256):][:512] * np.hanning(512)[:len(a[max(0, i * 160 - 256):][:512])], 512)) ** 2 / 48000) for i in range(len(a) // 160)]).T[::-1]; g = np.clip((S + 75) / 70, 0, 1) ** 1.3 * 255; im.paste(Image.fromarray(g.astype(np.uint8)).resize((w, 160)).convert("RGB"), (0, 0)); C = ((235, 120, 90), (240, 200, 90), (120, 170, 240), (220, 120, 220), (140, 230, 170))
    for k in range(5):
        y = 160 + (k + 1) * 62; d.polygon([(0, y)] + [(X(q), y - 56 * v) for q, v in zip(t, W[:, k])] + [(w, y)], fill=C[k]); d.text((4, y - 58), SHAPES[k], fill=(230, 230, 230))
    for s in np.arange(0, L, .5): d.line([(X(s), 160 + 310), (X(s), 160 + 316)], fill=(160, 160, 160)); d.text((X(s) + 2, 160 + 311), "%.1f" % s, fill=(150, 150, 150))
    im.save(out)
if __name__ == "__main__":
    import sys
    picture(sys.argv[1], sys.argv[2]); a = read(sys.argv[1]); print("%.2f s, loudest %.2f" % (len(a) / RATE, np.abs(a).max()))
