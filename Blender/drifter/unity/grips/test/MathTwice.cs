// CharacterGripMath with random numbers. Built once with Unity's own UnityEngine.CoreModule and once with FakeUnity.cs (math.sh): both must print the same,
// and the first run fails if anything in it still needs Unity's native side.
using System; using UnityEngine;
static class MathTwice
{
    static void Main()
    {
        var r = new System.Random(5); Func<float> f = () => (float)(r.NextDouble() * 2 - 1); Func<Vector3> v = () => new Vector3(f(), f(), f()); Func<Quaternion> q = () => Quaternion.Normalize(new Quaternion(f(), f(), f(), f()));
        Action<Quaternion> p = a => { float s = a.w < 0 ? -1 : 1; Console.WriteLine($"{a.x * s:0.0000} {a.y * s:0.0000} {a.z * s:0.0000} {a.w * s:0.0000}".Replace("-0.0000", "0.0000")); };
        for (int i = 0; i < 200; i++)
        {
            Quaternion a = q(), b = q(); Vector3 s = v(), c = v() * .3f; p(CharacterGripMath.Blend(a, b, (float)r.NextDouble())); p(CharacterGripMath.FromEuler(v() * 180)); p(CharacterGripMath.FromTo(v(), v())); p(CharacterGripMath.LaterWristTurn(a, new Vector3(-74.7f, 0, 0)));
            float roll = CharacterGripMath.WristRoll(a, b, v().normalized); Console.WriteLine($"{roll:0.000} {CharacterGripMath.ForearmShare(roll, .5f):0.000} {CharacterGripMath.SocketShiftForScale(.85f, s).magnitude:0.0000}");
            Vector3 elbow = s + c, wrist = elbow + v() * .3f, goal = s + v() * .4f; CharacterGripMath.TwoBone(s, elbow, wrist, goal, out Quaternion up, out Quaternion low); Vector3 e2 = s + up * c, w2 = e2 + low * (up * (wrist - elbow)); float reach = c.magnitude + (wrist - elbow).magnitude, d = (goal - s).magnitude, near = Math.Abs(c.magnitude - (wrist - elbow).magnitude);
            if (d < reach * .99f && d > near + .01f && (w2 - goal).magnitude > 2e-5f) Console.WriteLine("TwoBone misses by " + (w2 - goal).magnitude); p(up); p(CharacterGripMath.ShoulderTurn(s, elbow, wrist, wrist + c, goal + v(), .35f));
        }
    }
}
