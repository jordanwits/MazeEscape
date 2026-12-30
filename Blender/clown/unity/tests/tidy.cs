// After play tests: puts back the two assets that Level02 writes its runtime look into, and removes the test copy of the prefab.
if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling || EditorApplication.isUpdating) return "wait";
var edge = AssetDatabase.LoadAssetAtPath<Material>("Assets/Resources/PostFx/PosterizeEdge.mat"); edge.SetFloat("_PosterizeBlend", .3f); edge.SetFloat("_Intensity", 0f); EditorUtility.SetDirty(edge); AssetDatabase.SaveAssetIfDirty(edge);
var urp = AssetDatabase.LoadAssetAtPath<UnityEngine.Rendering.Universal.UniversalRenderPipelineAsset>("Assets/Settings/PC_RPAsset.asset"); urp.renderScale = 1f; urp.upscalingFilter = UnityEngine.Rendering.Universal.UpscalingFilterSelection.Auto; EditorUtility.SetDirty(urp); AssetDatabase.SaveAssetIfDirty(urp);
bool gone = AssetDatabase.DeleteAsset("Assets/Characters/Clown/ClownTest.prefab");
return "tidied, test copy removed: " + gone;
