using System.Collections.Generic;
using UnityEngine;
using UnityEngine.AI;

/// <summary>
/// Cuts the leaf of an open door out of the NavMesh. The maze NavMesh is baked without door leaves, so that a closed door
/// is a way through for whoever can open it. An open leaf stands out into the hall though, and a path that led through it
/// sent the Security Guard into the pocket behind it, where he ran against the leaf for good. Nothing is cut while the
/// door is closed or swinging.
///
/// Added at runtime by <see cref="SecurityGuardAI"/> on the server, so only levels with guards have it.
/// </summary>
[DisallowMultipleComponent]
public class OpenDoorObstacle : MonoBehaviour
{
    readonly List<NavMeshObstacle> _leaf = new();
    HingeInteractDoor _door;
    bool _blocking;

    public static void EnsureOnAllDoors()
    {
        HingeInteractDoor[] doors = FindObjectsByType<HingeInteractDoor>(FindObjectsSortMode.None);
        for (int i = 0; i < doors.Length; i++)
        {
            if (!doors[i].TryGetComponent(out OpenDoorObstacle _))
                doors[i].gameObject.AddComponent<OpenDoorObstacle>();
        }
    }

    void Awake()
    {
        _door = GetComponent<HingeInteractDoor>();
        if (_door == null)
            return;

        var colliders = new List<Collider>();
        _door.AppendSolidDoorColliders(colliders, includePairedLeaf: false);
        for (int i = 0; i < colliders.Count; i++)
        {
            Bounds local;
            if (colliders[i] is BoxCollider box)
                local = new Bounds(box.center, box.size);
            else if (colliders[i] is MeshCollider mesh && mesh.sharedMesh != null)
                local = mesh.sharedMesh.bounds;
            else
                continue;

            NavMeshObstacle obstacle = colliders[i].gameObject.AddComponent<NavMeshObstacle>();
            obstacle.enabled = false;
            obstacle.shape = NavMeshObstacleShape.Box;
            obstacle.center = local.center;
            obstacle.size = local.size;
            obstacle.carveOnlyStationary = false;
            obstacle.carving = true;
            _leaf.Add(obstacle);
        }
    }

    void Update()
    {
        bool blocking = _door != null && _door.IsOpen && !_door.IsBusy;
        if (blocking == _blocking)
            return;

        _blocking = blocking;
        for (int i = 0; i < _leaf.Count; i++)
        {
            if (_leaf[i] != null)
                _leaf[i].enabled = blocking;
        }
    }
}
