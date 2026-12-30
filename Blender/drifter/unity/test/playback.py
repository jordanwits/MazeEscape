"""do the lips fit what is heard?   playback.py sound.wav out.txt"""
import sys, os, numpy as np
sys.path.insert(0, os.environ.get("DRIFTER_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import talk
t, W = talk.curves(talk.read(sys.argv[1])); D = np.loadtxt(sys.argv[2]); on = D[:, 1] >= 0; h = D[on, 1]; M = D[on, 2:]; f = lambda s: np.stack([np.interp(h + s, t, W[:, k]) for k in range(5)], 1)
L = np.arange(-.15, .1501, .005); e = np.array([np.sqrt(((f(s) - M) ** 2).mean()) for s in L]); i = e.argmin(); c = [np.corrcoef(f(L[i])[:, k], M[:, k])[0, 1] for k in range(5)]; last = np.where(on)[0][-1]; q = D[last:, 2:].max(1); shut = D[last:, 0][q > .02]
print("   heard %4d of %4d pictures | mouth is %+.0f ms ahead of the sound | left over %.3f | agreement %s | shut %.2f s after the last word, at the very end %.3f" % (on.sum(), len(D), 1e3 * L[i], e[i], " ".join("%s %.2f" % (n, v) for n, v in zip(talk.SHAPES, c)), (shut[-1] - D[last, 0]) if len(shut) else 0, D[-1, 2:].max()))
