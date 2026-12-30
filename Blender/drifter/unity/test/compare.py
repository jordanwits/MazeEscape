import sys, os, numpy as np
sys.path.insert(0, os.environ.get("DRIFTER_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import talk
a = talk.read(sys.argv[1]); a = np.r_[a, np.zeros(talk.HOP * (talk.LOOK + 1))]; n = len(a) // talk.HOP; T = talk.Talker(); P = np.array([T.push(a[i * talk.HOP:(i + 1) * talk.HOP]) for i in range(n)]); C = np.loadtxt(sys.argv[2])[:n]; d = np.abs(P[:len(C)] - C)
print("%s: %d pieces, largest difference %.6f, largest weights %s" % (os.path.basename(sys.argv[1]), len(C), d.max(), dict(zip(talk.SHAPES, P.max(0).round(2)))))
