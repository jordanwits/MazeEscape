// --- probe: measures a figure.
Func<GameObject, string, Transform> bone = (figure, name) => figure.GetComponentsInChildren<Transform>(true).First(q => q.name == name);
Func<GameObject, Func<float[]>> probe = figure => { // metres: top of him, top of the mallet, lowest skin, reach to the sides, fist to grip at scale 1, mallet head x y z
  var skin = figure.GetComponentInChildren<SkinnedMeshRenderer>(); var mesh = skin.sharedMesh; int mallet = Array.FindIndex(skin.bones, b => b.name == "Mallet");
  var ofMallet = mesh.boneWeights.Select(w => w.boneIndex0 == mallet).ToArray(); var baked = new Mesh(); var points = new List<Vector3>();
  var stick = skin.bones[mallet]; var grip = bone(figure, "LeftGrip"); var hand = bone(figure, "mixamorig:LeftHand"); var fist = (Vector3)typeof(ClownHandGrip).GetField("fistInHand", hidden).GetValue(figure.GetComponent<ClownHandGrip>());
  // Its head is the thicker end of the handle on which LeftGrip sits.
  skin.BakeMesh(baked, true); baked.GetVertices(points); var toStick = stick.worldToLocalMatrix * skin.transform.localToWorldMatrix; var along = grip.localPosition.normalized; var own = Enumerable.Range(0, points.Count).Where(i => ofMallet[i]).Select(i => toStick.MultiplyPoint3x4(points[i])).ToArray(); // the mesh itself is not readable
  Func<float, Vector3[]> half = side => own.Where(p => Vector3.Dot(p, along) * side > .2f).ToArray(); Func<Vector3[], float> thick = part => part.Length == 0 ? 0 : part.Average(p => Vector3.ProjectOnPlane(p, along).magnitude);
  var headPart = thick(half(1)) > thick(half(-1)) ? half(1) : half(-1); var headAt = headPart.Aggregate(Vector3.zero, (a, b) => a + b) / Mathf.Max(1, headPart.Length);
  return () => { skin.BakeMesh(baked, true); baked.GetVertices(points); var m = Matrix4x4.TRS(figure.transform.position, figure.transform.rotation, Vector3.one).inverse * skin.transform.localToWorldMatrix; float top = -9, malletTop = -9, low = 9, side = 0;
    float a = m.m00, b = m.m01, c = m.m02, d = m.m03, e = m.m10, f = m.m11, g = m.m12, k = m.m13; // by hand: this runs for every point in every frame
    for (int i = 0; i < points.Count; i++) { var q = points[i]; float x = a * q.x + b * q.y + c * q.z + d, y = e * q.x + f * q.y + g * q.z + k; if (x < 0) x = -x; if (x > side) side = x; if (ofMallet[i]) { if (y > malletTop) malletTop = y; } else { if (y > top) top = y; if (y < low) low = y; } }
    var h = stick.TransformPoint(headAt); return new[] { top, malletTop, low, side, Vector3.Distance(hand.TransformPoint(fist), grip.position) / figure.transform.lossyScale.y, h.x, h.y, h.z }; };
};
