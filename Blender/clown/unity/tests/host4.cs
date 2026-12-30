//! OUTDIR=game
//! WIDTH=854
//! EVERY=3
//! MODE=full
//! LIGHT=5
//! VIDEO=true
//! PLANT=true
//! ROOM=false
// In the hosted Level02: the real AI against the local player, 120 s of game time at most. MODE:
//   full   two swings (growth, hit time, laugh), loses him (search), a flash, a hit (flinch), death
//   hunt   two swings only      flash   flash, hit, death only
// ROOM=true starts in the high main room if one is found (the corridors are too narrow to film him at 2.8).
//#include alone.inc.cs
Application.runInBackground = true; string outDir = "__SCRATCH__/__OUTDIR__/"; System.IO.Directory.CreateDirectory(outDir); var log = new System.Text.StringBuilder(); var complaints = new List<string>();
Application.LogCallback hear = (text, stack, kind) => { if (kind != LogType.Log && complaints.Count < 60) complaints.Add(kind + ": " + text.Split('\n')[0]); }; Application.logMessageReceived += hear;
var go = ai.gameObject; var life = me.GetComponentInChildren<PlayerHealth>(); var his = ai.GetComponent<ClownHealth>(); ai.GetComponent<ClownFootPlant>().enabled = __PLANT__;
//#include probe.inc.cs
//#include camera.inc.cs
var measure = probe(go); var toeL = bone(go, "mixamorig:LeftToeBase"); var toeR = bone(go, "mixamorig:RightToeBase"); var hips = bone(go, "mixamorig:Hips"); var face = bone(go, "mixamorig:Head"); var look = typeof(ClownHeadLook).GetField("headFaceAxisLocal", hidden);
var csv = new System.Text.StringBuilder("t,state,clip,phase,x,y,z,lx,ly,lz,rx,ry,rz,hx,hy,hz,yaw,scale,bend,squeeze,speed,gait,top,mallet,low,side,grip,mx,my,mz,floor\n"); Func<Vector3, string> v3 = q => q.x.ToString("F4") + "," + q.y.ToString("F4") + "," + q.z.ToString("F4");
if (__ROOM__) { var zone = UnityEngine.Object.FindFirstObjectByType<CarnivalMainRoomZone>(); UnityEngine.AI.NavMeshHit at; if (zone == null || !UnityEngine.AI.NavMesh.SamplePosition(zone.transform.position, out at, 8f, -1)) return "no main room to stand in"; var his2 = ai.GetComponent<CharacterController>(); his2.enabled = false; agent.Warp(at.position); ai.transform.position = at.position; his2.enabled = true; }
string mode = "__MODE__", last = ""; int stage = mode == "flash" ? 3 : 0, swings = 0; float since = 0, looked = 0; bool swinging = false, hit = false; Vector3 before = ai.transform.position, preyBefore = me.transform.position; var body = me.GetComponentsInChildren<SkinnedMeshRenderer>(true);
Action<float, string> say = (t, what) => log.AppendLine(t.ToString("F2") + " " + what); Time.captureFramerate = 30; int first = Time.frameCount; UnityEngine.Events.UnityAction hook = null;
Action end = () => { Application.onBeforeRender -= hook; Time.captureFramerate = 0; Application.logMessageReceived -= hear; if (cam != null) UnityEngine.Object.Destroy(cam.gameObject); if (lamp != null) UnityEngine.Object.Destroy(lamp.gameObject); log.AppendLine("console: " + (complaints.Count == 0 ? "clean" : string.Join("\n  ", complaints.Distinct()))); System.IO.File.WriteAllText(outDir + "frames.csv", csv.ToString()); System.IO.File.WriteAllText(outDir + "log.txt", log.ToString()); };
hook = () => {
  int f = Time.frameCount - first; float t = f / 30f; if (ai == null || me == null || !EditorApplication.isPlaying) { log.AppendLine("he or the player is gone"); end(); return; }
  try {
    foreach (var r in body) { r.enabled = true; r.forceRenderingOff = false; r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On; } shoot(f);
    if (!life.IsDead && life.CurrentHealth < life.MaxHealth) life.RestoreFullHealth(); // two blows would kill the only player and end the run
    string state = field("_state").ToString(); var m = measure(); float s = ai.transform.lossyScale.y; bool turning = an.IsInTransition(0); var si = turning ? an.GetNextAnimatorStateInfo(0) : an.GetCurrentAnimatorStateInfo(0); var ci = turning ? an.GetNextAnimatorClipInfo(0) : an.GetCurrentAnimatorClipInfo(0); string clip = ci.Length > 0 ? ci.OrderByDescending(q => q.weight).First().clip.name : "-";
    float floorAt = float.NaN; foreach (var h in Physics.RaycastAll(ai.transform.position + Vector3.up, Vector3.down, 3f, ~0, QueryTriggerInteraction.Ignore)) if (!h.transform.IsChildOf(ai.transform) && !h.transform.IsChildOf(me.transform) && !(h.point.y < floorAt)) floorAt = h.point.y;
    csv.AppendLine(t.ToString("F4") + "," + state + "," + clip + (turning ? "*" : "") + "," + si.normalizedTime.ToString("F4") + "," + v3(ai.transform.position) + "," + v3(toeL.position) + "," + v3(toeR.position) + "," + v3(hips.position) + "," + ai.transform.eulerAngles.y.ToString("F3") + "," + s.ToString("F4") + "," + ofSize("_bend").ToString("F3") + "," + ofSize("_squeeze").ToString("F3") + "," + an.GetFloat("Speed").ToString("F3") + "," + an.GetFloat("GaitRate").ToString("F2") + "," + string.Join(",", m.Select(q => q.ToString("F4"))) + "," + floorAt.ToString("F4"));
    if (state == "Attacking" && !swinging) { say(t, "SWING starts, prey at " + Vector3.Distance(me.transform.position, ai.transform.position).ToString("F2") + " m, scale " + s.ToString("F2")); hit = false; } if (state != "Attacking" && swinging) { swings++; say(t, "swing " + swings + " over"); } swinging = state == "Attacking";
    if (swinging && !hit && (bool)field("_hammerHitDone")) { hit = true; say(t, "HIT " + (Time.time - (float)field("_attackStartedTime")).ToString("F3") + " s after the decision, clip at " + (si.normalizedTime * si.length).ToString("F3") + " s, mallet head " + (Vector3.Distance(new Vector3(m[5], 0, m[7]), new Vector3(preyBefore.x, 0, preyBefore.z)) / s).ToString("F2") + " body lengths beside the prey, " + (m[6] - ai.transform.position.y).ToString("F2") + " m up"); }
    preyBefore = me.transform.position; var v = (ai.transform.position - before) * 30; before = ai.transform.position; string key = state + " " + clip;
    if (key != last || f % 60 == 0) { last = key; var target = size.LookTarget; float off = target == null ? -1 : Vector3.Angle(face.TransformDirection((Vector3)look.GetValue(ai.GetComponent<ClownHeadLook>())), target.position + Vector3.up * 1.5f - face.position); say(t, key.PadRight(20) + new Vector2(v.x, v.z).magnitude.ToString("F1") + " m/s scale " + s.ToString("F2") + " bend " + ofSize("_bend").ToString("F2") + " squeeze " + ofSize("_squeeze").ToString("F2") + " gait " + an.GetFloat("GaitRate").ToString("F2") + " prey " + Vector3.Distance(me.transform.position, ai.transform.position).ToString("F1") + " | root over floor " + ((ai.transform.position.y - floorAt) * 100).ToString("F1") + " cm, lowest skin " + ((ai.transform.position.y + m[2] - floorAt) * 100).ToString("F1") + " cm, hair " + m[0].ToString("F2") + " mallet " + m[1].ToString("F2") + " m, fist to grip " + (m[4] * s * 100).ToString("F1") + " cm, face off by " + off.ToString("F0") + " deg"); }
    if (stage == 0 && t > 3) { var at = spot(ai.transform.position, 7, 10, true); if (at != null) { stand(me, at.Value); stage = 1; since = t; say(t, "PLAYER in sight"); } }
    if (stage == 1 && swings < 2 && state != "Attacking" && state != "Chase" && t - since > 8) { var at = spot(ai.transform.position, 5, 9, true); if (at != null) stand(me, at.Value); since = t; say(t, "player in sight again"); }
    if (stage == 1 && swings >= 2) { since = t; if (mode == "hunt") stage = 9; else { stage = 2; say(t, "waits, then the player disappears"); } }
    if (stage == 2 && looked == 0 && t - since > 4) { var at = spot(ai.transform.position, 28, 45, false); if (at != null) { stand(me, at.Value); say(t, "PLAYER gone"); } looked = t; }
    if (stage == 2 && looked > 0 && (t - looked > 22 || an.GetBool("Searching") && t - looked > 14)) stage = 3;
    if (stage == 3 && t > 2) { EnemyBlindEffect.Apply(ai, 5f); say(t, "FLASH"); stage = 4; since = t; }
    if (stage == 4 && t - since > 7) { his.TakeDamage(60f, true, me.transform, life); say(t, "HIT BY A WEAPON"); stage = 5; since = t; }
    if (stage == 5 && t - since > 2) { his.TakeDamage(9999f, true, me.transform, life); say(t, "KILLED"); stage = 6; since = t; }
    follow(); if ((stage == 6 && t - since > 7) || (stage == 9 && t - since > 3) || t > 120) { say(t, "end at stage " + stage); end(); }
  } catch (Exception e) { log.AppendLine(e.ToString()); end(); }
};
Application.onBeforeRender += hook; return "started, " + gone + " other enemies sent away, player at " + me.transform.position + ", clown at " + ai.transform.position;
