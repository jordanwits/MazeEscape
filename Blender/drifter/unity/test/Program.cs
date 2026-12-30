using System; using System.Diagnostics; using System.Globalization; using System.IO;
static class Program
{
    static void Main(string[] a)
    {
        byte[] b = File.ReadAllBytes(a[0]); int at = 12; while (System.Text.Encoding.ASCII.GetString(b, at, 4) != "data") at += 8 + BitConverter.ToInt32(b, at + 4);
        int n = Math.Min(BitConverter.ToInt32(b, at + 4), b.Length - at - 8) / 2; at += 8; int blocks = (n + 320 * 6) / 320; float[] x = new float[blocks * 320 + 320]; for (int i = 0; i < n; i++) x[i] = BitConverter.ToInt16(b, at + 2 * i) / 32768f;
        var m = new VoiceMouthShapes(); m.Push(x); m.Reset(); long g0 = GC.GetTotalMemory(false); var w = Stopwatch.StartNew(); var o = new float[blocks][];
        for (int i = 0; i < blocks; i++) { m.Push(x, i * 320); o[i] = (float[])m.Weights.Clone(); }
        double ms = w.Elapsed.TotalMilliseconds; using (var f = new StreamWriter(a[1])) foreach (var r in o) f.WriteLine(string.Join(" ", Array.ConvertAll(r, v => v.ToString("R", CultureInfo.InvariantCulture))));
        Console.WriteLine("{0} blocks, {1:F1} ms in all, {2:F4} ms each", blocks, ms, ms / blocks);
    }
}
