using UnityEngine;
using UnityEngine.AI;

/// <summary>
/// Leads a hunter (Jailor, Clown, Security Guard) down the middle of the halls instead of along their walls.
///
/// <para>A NavMesh path is pulled tight like a string: it lies on the inside edge of every corner and runs along the
/// wall between two of them. The maze NavMesh is baked for a slim body (0.32 m), the hunters are up to three times as
/// wide, so following that path means grinding along the walls. This class takes the agent's path, moves the next few
/// metres of it off the walls (to the middle where there is not enough room for the full gap), rounds it, and steers
/// towards a point a little ahead on that line. Only NavMesh queries are used, so pits count as walls too.</para>
///
/// <para>The agent still finds the path and decides when to brake; this only chooses the line he walks. One instance per
/// hunter, server-side only.</para>
/// </summary>
public sealed class HunterPathSteering
{
    const int MaxCorners = 48;
    const int MaxPoints = 26;
    const float PointSpacing = 0.6f;
    /// <summary>How much of the path is worked out ahead (m).</summary>
    const float Horizon = 9f;
    const float RebuildSeconds = 0.12f;
    const int Passes = 2;

    /// <summary>Metres sideways per metre forward at most when he starts out next to a wall, so he drifts off it instead of stepping aside.</summary>
    const float LeaveWallSlope = 0.6f;
    /// <summary>The same towards the end of the path: whatever he walks to may well stand against a wall.</summary>
    const float ApproachSlope = 1f;
    /// <summary>He comes to a pit in line with the jump over this distance (m).</summary>
    const float PitRunUp = 2.2f;

    const float HeadingDegreesPerSecond = 300f;
    /// <summary>Without a call for this long he has been doing something else, and sets off from the way he faces.</summary>
    const float FreshStartSeconds = 0.25f;

    /// <summary>He looks this far ahead (m) for others in his way.</summary>
    const float PassLookAhead = 6f;
    /// <summary>Room left between two bodies that pass each other (m).</summary>
    const float PassGap = 0.3f;
    static readonly Collider[] s_others = new Collider[32];

    /// <summary>
    /// Layers of the characters he walks round. None for a hunter with right of way over everyone he meets (the others
    /// step aside then); needed where equals share the halls.
    /// </summary>
    readonly int _passLayers;

    readonly Vector3[] _corners = new Vector3[MaxCorners];
    readonly Vector3[] _path = new Vector3[MaxPoints];
    readonly float[] _walked = new float[MaxPoints];
    Vector3[] _line = new Vector3[MaxPoints];
    Vector3[] _next = new Vector3[MaxPoints];
    int _count;
    bool _endsAtGoal;

    float _nextRebuildTime;
    Vector3 _builtForDestination;
    Vector3 _heading;
    float _lastSteerTime = float.NegativeInfinity;

    public HunterPathSteering(int passLayers = 0) => _passLayers = passLayers;

    /// <summary>
    /// The velocity to walk with this frame.
    /// </summary>
    /// <param name="currentSpeed">Horizontal speed he had last frame (m/s).</param>
    /// <param name="maxSpeed">Speed of what he is doing now (m/s).</param>
    /// <param name="bodyRadius">World radius of his body (m).</param>
    /// <param name="wallGap">Room to leave between his body and a wall (m). In a hall too narrow for it he takes the middle.</param>
    public Vector3 Steer(NavMeshAgent agent, Transform body, float currentSpeed, float maxSpeed, float bodyRadius, float wallGap)
    {
        Vector3 position = body.position;
        Vector3 agentVelocity = Flat(agent.desiredVelocity);
        float speed = Mathf.Min(agentVelocity.magnitude, maxSpeed);

        bool fresh = Time.time - _lastSteerTime > FreshStartSeconds;
        _lastSteerTime = Time.time;
        if (fresh)
        {
            _heading = Flat(body.forward).normalized;
            _count = 0;
        }

        Vector3 wanted = speed > 0.01f ? agentVelocity.normalized : _heading;
        if (!agent.isOnOffMeshLink)
        {
            RebuildIfNeeded(agent, position, bodyRadius, wallGap);
            if (TryAim(agent, position, currentSpeed, out Vector3 aim, out float left))
            {
                wanted = aim;
                // The agent stands still while it works on a new path. The old line is good for that long.
                if (agent.pathPending && left > 0.5f)
                    speed = Mathf.Max(speed, Mathf.Min(currentSpeed, maxSpeed));
            }
        }

        if (_passLayers != 0 && speed > 0.01f)
            wanted = RoundOthers(body, position, wanted, speed, bodyRadius, FilterOf(agent));

        if (wanted.sqrMagnitude < 0.0001f || _heading.sqrMagnitude < 0.0001f)
        {
            _heading = wanted;
            return wanted * speed;
        }

        // Turning round takes a moment, and he slows down for it rather than walking backwards until he faces the way.
        float turn = Vector3.Angle(_heading, wanted);
        speed *= Mathf.Lerp(1f, 0.3f, Mathf.InverseLerp(45f, 140f, turn));
        _heading = Quaternion.AngleAxis(
            Mathf.Clamp(
                Vector3.SignedAngle(_heading, wanted, Vector3.up),
                -HeadingDegreesPerSecond * Time.deltaTime,
                HeadingDegreesPerSecond * Time.deltaTime),
            Vector3.up) * _heading;
        _heading = Flat(_heading).normalized;

        speed = Mathf.MoveTowards(currentSpeed, speed, Mathf.Max(1f, agent.acceleration) * Time.deltaTime);
        return _heading * speed;
    }

    /// <summary>
    /// Moves a point on the NavMesh away from the walls next to it, to the middle where there is not enough room.
    /// NavMesh.SamplePosition answers a point inside a wall with the nearest edge, so places picked with it are
    /// mostly right against a wall.
    /// </summary>
    /// <param name="gap">Room wanted between the point and the wall (m).</param>
    public static Vector3 AwayFromWalls(NavMeshAgent agent, Vector3 point, float gap)
    {
        NavMeshQueryFilter filter = FilterOf(agent);
        float clearance = Mathf.Max(0f, gap - BakedRadius(agent));
        for (int pass = 0; pass < 3; pass++)
        {
            float tightest = clearance - 0.02f;
            Vector3 shift = Vector3.zero;
            for (int i = 0; i < 4; i++)
            {
                Vector3 axis = Quaternion.AngleAxis(i * 45f, Vector3.up) * Vector3.forward;
                float ahead = FreeDistance(point, axis, clearance * 2f, filter);
                float behind = FreeDistance(point, -axis, clearance * 2f, filter);
                float nearest = Mathf.Min(ahead, behind);
                if (nearest >= tightest)
                    continue;
                tightest = nearest;
                shift = axis * (Mathf.Min(clearance - nearest, Mathf.Abs(ahead - behind) * 0.5f) * (ahead > behind ? 1f : -1f));
            }

            if (shift.sqrMagnitude < 0.0004f)
                break;
            point += shift;
        }

        return NavMesh.SamplePosition(point, out NavMeshHit hit, 0.5f, filter) ? hit.position : point;
    }

    /// <summary>True if he can walk from one point to the other within the given distance, so there is no wall between them.</summary>
    public static bool IsShortWalk(NavMeshAgent agent, Vector3 from, Vector3 to, float maxMeters, NavMeshPath scratch)
    {
        if (!NavMesh.CalculatePath(from, to, FilterOf(agent), scratch) || scratch.status != NavMeshPathStatus.PathComplete)
            return false;

        Vector3[] corners = scratch.corners;
        float meters = 0f;
        for (int i = 1; i < corners.Length; i++)
            meters += Vector3.Distance(corners[i - 1], corners[i]);
        return meters <= maxMeters;
    }

    /// <summary>Direction of the first metres of a path.</summary>
    public static Vector3 SetOffDirection(NavMeshPath path)
    {
        const float firstMeters = 2f;
        Vector3[] corners = path.corners;
        if (corners.Length < 2)
            return Vector3.zero;

        Vector3 to = corners[corners.Length - 1];
        for (int i = 1; i < corners.Length; i++)
        {
            if (Flat(corners[i] - corners[0]).sqrMagnitude < firstMeters * firstMeters)
                continue;
            float length = Vector3.Distance(corners[i - 1], corners[i]);
            to = Vector3.Lerp(corners[i - 1], corners[i], Mathf.Min(1f, firstMeters / Mathf.Max(0.001f, length)));
            break;
        }

        return Flat(to - corners[0]).normalized;
    }

    void RebuildIfNeeded(NavMeshAgent agent, Vector3 position, float bodyRadius, float wallGap)
    {
        if (agent.pathPending || !agent.hasPath)
        {
            if (!agent.pathPending)
                _count = 0;
            return;
        }

        if (_count >= 2
            && Time.time < _nextRebuildTime
            && (agent.destination - _builtForDestination).sqrMagnitude < 0.25f)
            return;

        _nextRebuildTime = Time.time + RebuildSeconds;
        _builtForDestination = agent.destination;
        NavMeshQueryFilter filter = FilterOf(agent);
        float clearance = Mathf.Max(0.05f, bodyRadius + Mathf.Max(0.05f, wallGap) - BakedRadius(agent));

        CollectPoints(agent, position, filter);
        if (_count < 3)
            return;

        for (int pass = 0; pass < Passes; pass++)
        {
            MoveOffWalls(clearance, filter);
            RoundOff();
        }

        KeepOnNavMesh(filter);
    }

    /// <summary>The agent's path from where he stands up to the horizon, the goal or the next pit, as evenly spaced points.</summary>
    void CollectPoints(NavMeshAgent agent, Vector3 position, NavMeshQueryFilter filter)
    {
        _count = 0;
        int corners = agent.path.GetCornersNonAlloc(_corners);
        if (corners < 2)
            return;

        _corners[0] = position;
        corners = EndAtPit(agent, corners, filter);

        AddPoint(position, 0f);
        float walked = 0f;
        _endsAtGoal = false;
        for (int i = 1; i < corners; i++)
        {
            Vector3 from = _corners[i - 1];
            float length = Vector3.Distance(from, _corners[i]);
            if (length >= 0.05f)
            {
                int steps = Mathf.CeilToInt(length / PointSpacing);
                for (int k = 1; k <= steps; k++)
                {
                    if (_count >= MaxPoints || walked >= Horizon)
                        return;
                    walked += length / steps;
                    AddPoint(Vector3.Lerp(from, _corners[i], (float)k / steps), walked);
                }
            }
        }

        _endsAtGoal = corners < MaxCorners;
    }

    void AddPoint(Vector3 point, float walked)
    {
        _path[_count] = point;
        _line[_count] = point;
        _walked[_count] = walked;
        _count++;
    }

    /// <summary>
    /// The jump over a pit begins at one exact spot and goes straight across. The line ends there, and its last stretch
    /// runs in the direction of the jump.
    /// </summary>
    int EndAtPit(NavMeshAgent agent, int corners, NavMeshQueryFilter filter)
    {
        OffMeshLinkData link = agent.nextOffMeshLinkData;
        if (!link.valid)
            return corners;

        for (int i = 1; i < corners; i++)
        {
            if (Flat(_corners[i] - link.startPos).sqrMagnitude > 0.5f * 0.5f)
                continue;

            Vector3 across = Flat(link.endPos - link.startPos).normalized;
            Vector3 edge = _corners[i];
            Vector3 runUp = edge - across * PitRunUp;
            if (i + 1 < MaxCorners
                && Vector3.Dot(edge - _corners[0], across) > PitRunUp + 0.3f
                && !NavMesh.Raycast(edge, runUp, out _, filter))
            {
                _corners[i] = runUp;
                _corners[i + 1] = edge;
                return i + 2;
            }

            return i + 1;
        }

        return corners;
    }

    void MoveOffWalls(float clearance, NavMeshQueryFilter filter)
    {
        float total = _walked[_count - 1];
        _next[0] = _line[0];
        for (int i = 1; i < _count; i++)
        {
            _next[i] = _line[i];
            bool last = i == _count - 1;
            if (last && _endsAtGoal)
                continue;

            Vector3 along = Flat(_line[last ? i : i + 1] - _line[i - 1]);
            if (along.sqrMagnitude < 0.0001f)
                continue;

            Vector3 side = Vector3.Cross(Vector3.up, along.normalized);
            float right = FreeDistance(_line[i], side, clearance * 2f, filter);
            float left = FreeDistance(_line[i], -side, clearance * 2f, filter);
            float missing = clearance - Mathf.Min(left, right);
            if (missing <= 0f)
                continue;

            float shift = Mathf.Min(missing, Mathf.Abs(right - left) * 0.5f);
            Vector3 offset = _line[i] + side * (right > left ? shift : -shift) - _path[i];

            float most = _walked[i] * LeaveWallSlope;
            if (_endsAtGoal)
                most = Mathf.Min(most, (total - _walked[i]) * ApproachSlope);
            _next[i] = _path[i] + Vector3.ClampMagnitude(offset, most);
        }

        (_line, _next) = (_next, _line);
    }

    void RoundOff()
    {
        _next[0] = _line[0];
        _next[_count - 1] = _line[_count - 1];
        for (int i = 1; i < _count - 1; i++)
            _next[i] = _line[i] * 0.5f + (_line[i - 1] + _line[i + 1]) * 0.25f;
        (_line, _next) = (_next, _line);
    }

    /// <summary>Goes back to the agent's own path wherever the moved line would lead through something.</summary>
    void KeepOnNavMesh(NavMeshQueryFilter filter)
    {
        for (int i = 1; i < _count; i++)
        {
            if (!NavMesh.Raycast(_line[i - 1], _line[i], out _, filter))
                continue;
            _line[i] = Vector3.Lerp(_line[i], _path[i], 0.5f);
            if (NavMesh.Raycast(_line[i - 1], _line[i], out _, filter))
                _line[i] = _path[i];
        }
    }

    /// <summary>Direction to a point on the line a little ahead of him, and how much of the line is left.</summary>
    bool TryAim(NavMeshAgent agent, Vector3 position, float currentSpeed, out Vector3 direction, out float left)
    {
        direction = Vector3.zero;
        left = 0f;
        if (_count < 2)
            return false;

        // Where he is on the line. It is rebuilt often, so that is always near its beginning.
        int segment = 0;
        float along = 0f;
        float nearest = float.MaxValue;
        for (int i = 0; i < _count - 1 && _walked[i] < 3f; i++)
        {
            Vector3 step = Flat(_line[i + 1] - _line[i]);
            float t = step.sqrMagnitude > 0.0001f
                ? Mathf.Clamp01(Vector3.Dot(Flat(position - _line[i]), step) / step.sqrMagnitude)
                : 0f;
            float distance = Flat(_line[i] + step * t - position).sqrMagnitude;
            if (distance >= nearest)
                continue;
            nearest = distance;
            segment = i;
            along = t;
        }

        if (nearest > 1.5f * 1.5f)
        {
            _count = 0; // he was moved by something else
            return false;
        }

        left = _walked[_count - 1] - Mathf.Lerp(_walked[segment], _walked[segment + 1], along);
        NavMeshQueryFilter filter = FilterOf(agent);
        float ahead = Mathf.Clamp(currentSpeed * 0.4f, 0.9f, 1.8f);
        for (int attempt = 0; attempt < 3; attempt++, ahead *= 0.5f)
        {
            Vector3 aim = PointAhead(segment, along, ahead);
            Vector3 to = Flat(aim - position);
            if (to.sqrMagnitude < 0.01f)
                return false;
            if (attempt < 2 && NavMesh.Raycast(position, aim, out _, filter))
                continue;
            direction = to.normalized;
            return true;
        }

        return false;
    }

    /// <summary>
    /// Turns the direction aside as far as it takes to get past the first character he would otherwise walk into. Two who
    /// come towards each other work this out from the same positions and speeds, so they never step to the same side.
    /// </summary>
    Vector3 RoundOthers(Transform body, Vector3 position, Vector3 wanted, float speed, float bodyRadius, NavMeshQueryFilter filter)
    {
        int found = Physics.OverlapSphereNonAlloc(
            position + Vector3.up, PassLookAhead, s_others, _passLayers, QueryTriggerInteraction.Ignore);
        float soonest = float.MaxValue;
        Vector3 aside = Vector3.zero;
        float asideMeters = 0f;
        float passed = 0f;
        for (int i = 0; i < found; i++)
        {
            if (s_others[i] is not CharacterController other || other.transform == body)
                continue;

            Vector3 to = Flat(other.transform.position - position);
            Vector3 closing = wanted * speed - Flat(other.velocity);
            float closingSpeed = closing.magnitude;
            if (closingSpeed < 0.3f || Vector3.Dot(to, wanted) <= 0f)
                continue;

            closing /= closingSpeed;
            float seconds = Vector3.Dot(to, closing) / closingSpeed;
            if (seconds <= 0f || seconds >= soonest)
                continue;

            // Where the other is, seen from him, when they are closest.
            Vector3 miss = to - closing * Vector3.Dot(to, closing);
            float room = bodyRadius + other.radius * other.transform.lossyScale.x + PassGap;
            float missMeters = miss.magnitude;
            if (missMeters >= room || NavMesh.Raycast(position, other.transform.position, out _, filter))
                continue;

            soonest = seconds;
            // Straight at each other, both keep to their right.
            aside = missMeters > 0.1f ? miss / -missMeters : Vector3.Cross(Vector3.up, closing);
            asideMeters = room - missMeters;
            passed = room + missMeters;
        }

        if (soonest == float.MaxValue)
            return wanted;

        // Aside by the time they meet, at 50 degrees at the most. Against a wall he takes the other side.
        Vector3 ahead = wanted * Mathf.Max(speed * soonest * 0.6f, 0.4f);
        Vector3 turned = Vector3.RotateTowards(wanted, (ahead + aside * asideMeters).normalized, 50f * Mathf.Deg2Rad, 0f);
        if (!NavMesh.Raycast(position, position + turned * 0.8f, out _, filter))
            return turned;
        turned = Vector3.RotateTowards(wanted, (ahead - aside * passed).normalized, 50f * Mathf.Deg2Rad, 0f);
        return NavMesh.Raycast(position, position + turned * 0.8f, out _, filter) ? wanted : turned;
    }

    Vector3 PointAhead(int segment, float along, float meters)
    {
        Vector3 from = Vector3.Lerp(_line[segment], _line[segment + 1], along);
        for (int i = segment + 1; i < _count; i++)
        {
            float length = Vector3.Distance(from, _line[i]);
            if (length >= meters)
                return Vector3.Lerp(from, _line[i], meters / Mathf.Max(0.001f, length));
            meters -= length;
            from = _line[i];
        }

        return from;
    }

    static float FreeDistance(Vector3 from, Vector3 direction, float reach, NavMeshQueryFilter filter)
    {
        if (!NavMesh.Raycast(from, from + direction * reach, out NavMeshHit hit, filter))
            return reach;
        return float.IsInfinity(hit.distance) || float.IsNaN(hit.distance) ? 0f : Mathf.Min(hit.distance, reach);
    }

    static NavMeshQueryFilter FilterOf(NavMeshAgent agent) =>
        new NavMeshQueryFilter { agentTypeID = agent.agentTypeID, areaMask = agent.areaMask };

    /// <summary>The NavMesh already ends this far from every wall.</summary>
    static float BakedRadius(NavMeshAgent agent) => NavMesh.GetSettingsByID(agent.agentTypeID).agentRadius;

    static Vector3 Flat(Vector3 v)
    {
        v.y = 0f;
        return v;
    }
}
