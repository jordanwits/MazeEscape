"""The two small additions to the voice scripts that VoiceMouth.cs needs.   python voice_patch.py <folder with the scripts>   (repeatable; keeps line ends)"""
import sys
D = sys.argv[1]
def edit(f, L):
    p = D + "/" + f; raw = open(p, newline="", encoding="utf-8-sig").read(); bom = open(p, "rb").read(3) == b"\xef\xbb\xbf"; cr = "\r\n" in raw; s = raw.replace("\r\n", "\n")
    for a, b in L:
        if b in s: continue
        assert s.count(a) == 1, (f, s.count(a), a[:80]); s = s.replace(a, b)
    open(p, "w", encoding="utf-8-sig" if bom else "utf-8", newline="\r\n" if cr else "\n").write(s); print("edited", f)
edit("VoicePlaybackStream.cs", [("""    void WriteFrame(short[] frame, int count, long slot)
""", """    /// <summary>The play head, in samples since the ring started (absolute, never wraps). For <see cref="VoiceMouth"/>.</summary>
    public long PlayedSamples => _played;

    /// <summary>Speech is queued or playing.</summary>
    public bool HasQueuedAudio => _active;

    /// <summary>
    /// Copies the block with this absolute number (position / 320) out of the ring, before it is heard. False if it has
    /// not been written (yet) or has been played and cleared.
    /// </summary>
    public bool TryCopyBlock(long block, float[] samples)
    {
        long from = block * Block;
        if (_clip == null || from < _cleared || from + Block > _writtenEnd)
            return false;
        return _clip.GetData(samples, (int)(from % RingSamples));
    }

    void WriteFrame(short[] frame, int count, long slot)
""")])
edit("NetworkPlayerVoice.cs", [("    PlayerHealth _speakerHealth;\n", "    PlayerHealth _speakerHealth;\n    /// <summary>Characters whose face can talk; null for the others.</summary>\n    VoiceMouth _mouth;\n"),
 ("            _speakerHealth = GetComponent<PlayerHealth>();\n", "            _speakerHealth = GetComponent<PlayerHealth>();\n            _mouth = GetComponentInChildren<VoiceMouth>(true);\n"),
 ("            _remoteOutput?.Tick();\n            return;\n", "            _remoteOutput?.Tick();\n            if (_mouth != null)\n                _mouth.Follow(_remoteOutput, _speakerHealth != null && _speakerHealth.IsDead);\n            return;\n")])
