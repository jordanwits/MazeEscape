// --- figure: puts the Clown up without his mind. Needs __PREFAB__; after stage.inc.cs.
var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("__PREFAB__"); if (prefab == null) return "no prefab __PREFAB__";
Func<Vector3, GameObject> put = at => { var figure = (GameObject)UnityEngine.Object.Instantiate(prefab, at, Quaternion.identity); figure.GetComponent<ClownAI>().enabled = false; figure.GetComponent<UnityEngine.AI.NavMeshAgent>().enabled = false; figure.GetComponent<CharacterController>().enabled = false; return figure; };
//#include probe.inc.cs
