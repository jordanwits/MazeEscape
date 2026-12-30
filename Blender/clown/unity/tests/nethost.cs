//! OUTDIR=net
//! WAITFOR=2
//! HOSTPREY=true
// Host side of net.sh, once WAITFOR players stand in the level: puts the Clown in front of the prey, lets him swing twice,
// then a flash, a hit and his death, and writes the times down next to the client's log (host.txt, server time in both).
//#include alone.inc.cs
if (nm.ConnectedClientsList.Count < __WAITFOR__ || nm.ConnectedClientsList.Any(c => c.PlayerObject == null)) return "waiting for the second player";
Application.runInBackground = true; string file = "__SCRATCH__/__OUTDIR__/host.txt"; System.IO.Directory.CreateDirectory("__SCRATCH__/__OUTDIR__"); var log = new System.Text.StringBuilder();
Func<Unity.Netcode.NetworkObject> prey = () => __HOSTPREY__ || nm.ConnectedClientsList.Count < 2 ? me : nm.ConnectedClientsList.First(c => c.ClientId != nm.LocalClientId).PlayerObject;
float start = Time.time, nextPut = 6, since = 0; string last = ""; int stage = 0, swings = 0; bool swinging = false, hit = false; UnityEngine.Events.UnityAction hook = null;
Action<string> say = what => { log.AppendLine((Time.time - start).ToString("F2") + " server " + nm.ServerTime.Time.ToString("F2") + " " + what); System.IO.File.WriteAllText(file, log.ToString()); };
hook = () => {
  if (ai == null || !EditorApplication.isPlaying || !nm.IsListening) { Application.onBeforeRender -= hook; return; }
  try {
    float t = Time.time - start; var who = prey(); string state = field("_state").ToString(); foreach (var c in nm.ConnectedClientsList) { var life = c.PlayerObject != null ? c.PlayerObject.GetComponentInChildren<PlayerHealth>() : null; if (life != null && !life.IsDead && life.CurrentHealth < life.MaxHealth) life.RestoreFullHealth(); }
    var si = an.GetCurrentAnimatorStateInfo(0); string key = state + " " + string.Join("+", an.GetCurrentAnimatorClipInfo(0).Select(c => c.clip.name)) + (an.IsInTransition(0) ? "*" : "");
    if (state == "Attacking" && !swinging) hit = false; if (state != "Attacking" && swinging) swings++; swinging = state == "Attacking"; if (swinging && !hit && (bool)field("_hammerHitDone")) { hit = true; say("HIT " + (Time.time - (float)field("_attackStartedTime")).ToString("F3") + " s after the decision"); }
    if (key != last) { last = key; say(key.PadRight(24) + " at " + (si.normalizedTime * si.length).ToString("F2") + " s scale " + ai.transform.lossyScale.y.ToString("F2") + " prey " + (who != null ? Vector3.Distance(who.transform.position, ai.transform.position).ToString("F1") : "-")); }
    if (stage == 0 && swings < 2 && t > nextPut && state != "Attacking" && state != "Chase" && who != null) { nextPut = t + 8; if (who == me) { var free = spot(ai.transform.position, 7, 10, true); if (free != null) { stand(me, free.Value); say("prey put in front of him"); } return; } var at = spot(who.transform.position, 7, 10, true); if (at != null) { var body = ai.GetComponent<CharacterController>(); body.enabled = false; agent.Warp(at.Value); ai.transform.position = at.Value; ai.transform.rotation = Quaternion.LookRotation(Vector3.ProjectOnPlane(who.transform.position - at.Value, Vector3.up)); body.enabled = true; say("put in front of the prey"); } }
    if (stage == 0 && (swings >= 2 || t > 45)) { stage = 1; since = t; }
    if (stage == 1 && t - since > 4) { stage = 2; since = t; EnemyBlindEffect.Apply(ai, 5f); say("FLASH"); }
    if (stage == 2 && t - since > 7) { stage = 3; since = t; ai.GetComponent<ClownHealth>().TakeDamage(60f); say("HIT BY A WEAPON"); }
    if (stage == 3 && t - since > 2) { stage = 4; ai.GetComponent<ClownHealth>().TakeDamage(9999f); say("KILLED"); }
  } catch (Exception e) { Application.onBeforeRender -= hook; log.AppendLine(e.ToString()); System.IO.File.WriteAllText(file, log.ToString()); }
};
Application.onBeforeRender += hook; return "watching, " + gone + " other enemies sent away";
