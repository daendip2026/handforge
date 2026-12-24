using UnityEngine;

public sealed class ArmMapping
{
    public static readonly HumanBodyBones[] LeftArm =
    {
        HumanBodyBones.LeftUpperArm,
        HumanBodyBones.LeftLowerArm,
        HumanBodyBones.LeftHand,
    };

    public static readonly HumanBodyBones[] RightArm =
    {
        HumanBodyBones.RightUpperArm,
        HumanBodyBones.RightLowerArm,
        HumanBodyBones.RightHand,
    };

    // Vectors in the avatar's axes as (outward, up, forward); outward is away from the body.
    // Where the wrist goes at the reference, in metres from the shoulder joint.
    private static readonly Vector3 ReferenceWrist = new Vector3(0.2f, 0f, 0.2f);
    // The elbow flips when the shoulder-wrist line is parallel to this, so do not point it, or its opposite, where the hand works.
    private static readonly Vector3 ElbowDirection = new Vector3(0.6f, -0.8f, -0.3f);

    // Linear blend skinning collapses the mesh at a joint that takes all of the palm's twist, so the wrist and the elbow share it.
    private const float ForearmShareOfTwist = 0.5f;

    // Degrees, for the right arm; the left arm's is the opposite. The forearm jumps half a turn where the twist wraps around,
    // and the back of the hand to the camera is near 180, so the twist is read in a range centred here and not on 0.
    private const float MiddleOfTwistRange = -40f;

    private readonly Transform _avatar;
    private readonly Transform _upperArm;
    private readonly Transform _lowerArm;
    private readonly Transform _hand;
    private readonly Quaternion _upperArmRest;
    private readonly Quaternion _lowerArmRest;
    private readonly Quaternion _handRest;
    private readonly float _upperArmLength;
    private readonly float _lowerArmLength;
    private readonly float _outward; // sign of the avatar's x that points away from the body
    private Vector3? _reference;

    private ArmMapping(Transform avatar, Transform upperArm, Transform lowerArm, Transform hand, float outward)
    {
        _avatar = avatar;
        _upperArm = upperArm;
        _lowerArm = lowerArm;
        _hand = hand;
        _outward = outward;
        _upperArmRest = upperArm.localRotation;
        _lowerArmRest = lowerArm.localRotation;
        _handRest = hand.localRotation;
        _upperArmLength = Vector3.Distance(upperArm.position, lowerArm.position);
        _lowerArmLength = Vector3.Distance(lowerArm.position, hand.position);
    }

    /// <summary>Finds the bones of <paramref name="arm"/> (<see cref="LeftArm"/> or <see cref="RightArm"/>) and takes their current rotations as the rest pose; on false, <paramref name="missing"/> is the first bone not found.</summary>
    public static bool TryCreate(
        Animator animator,
        HumanBodyBones[] arm,
        out ArmMapping mapping,
        out HumanBodyBones missing)
    {
        mapping = null;
        if (!HumanoidBones.TryFind(animator, arm, out Transform[] bones, out missing))
            return false;

        // The avatar faces +z, so its left is -x.
        float outward = arm[0] == HumanBodyBones.LeftUpperArm ? -1f : 1f;
        mapping = new ArmMapping(animator.transform, bones[0], bones[1], bones[2], outward);
        return true;
    }

    /// <summary>Makes <paramref name="wrist"/>, a <see cref="HandFrame.Hand.WristPosition"/>, the position at which <see cref="Apply"/> holds the avatar's wrist in front of its shoulder.</summary>
    public void RecordReference(Vector3 wrist)
    {
        _reference = wrist;
    }

    /// <summary>Moves the avatar's wrist as far as <paramref name="wrist"/> is from the reference, up to the arm's full reach; does nothing before <see cref="RecordReference"/>. The hand bone turns with the arm, so set its rotation afterwards.</summary>
    /// <param name="wrist">A <see cref="HandFrame.Hand.WristPosition"/>.</param>
    /// <param name="handRotation">The world rotation the hand bone will be given.</param>
    public void Apply(Vector3 wrist, Quaternion handRotation)
    {
        if (_reference == null) return;

        _upperArm.localRotation = _upperArmRest;
        _lowerArm.localRotation = _lowerArmRest;
        ReachFor(ToWorld(ReferenceWrist) + _avatar.rotation * (wrist - _reference.Value));
        TwistForearm(handRotation);
    }

    private Vector3 ToWorld(Vector3 outwardUpForward)
    {
        outwardUpForward.x *= _outward;
        return _avatar.rotation * outwardUpForward;
    }

    // From the rest pose. `target` is from the shoulder joint, in world axes.
    private void ReachFor(Vector3 target)
    {
        Vector3 shoulder = _upperArm.position;
        float upper = _upperArmLength;
        float lower = _lowerArmLength;
        float reach = Mathf.Clamp(target.magnitude, Mathf.Abs(upper - lower), upper + lower);
        // Rounding at either end of the reach can put it past 1, where Sqrt gives NaN.
        float cos = Mathf.Clamp(
            (upper * upper + reach * reach - lower * lower) / (2f * upper * reach), -1f, 1f);

        // z along the target and y to the elbow's side; also defined when the two are parallel (Unity docs).
        Quaternion plane = Quaternion.LookRotation(target, ToWorld(ElbowDirection));
        Vector3 elbow = shoulder + plane * new Vector3(0f, Mathf.Sqrt(1f - cos * cos), cos) * upper;
        Vector3 wrist = shoulder + plane * Vector3.forward * reach;

        _upperArm.rotation =
            Quaternion.FromToRotation(_lowerArm.position - shoulder, elbow - shoulder) * _upperArm.rotation;
        _lowerArm.rotation =
            Quaternion.FromToRotation(_hand.position - _lowerArm.position, wrist - _lowerArm.position) * _lowerArm.rotation;
    }

    private void TwistForearm(Quaternion handRotation)
    {
        Vector3 axis = _hand.localPosition.normalized;
        Quaternion fromRest =
            Quaternion.Inverse(_lowerArm.rotation) * handRotation * Quaternion.Inverse(_handRest);
        float twist = 2f * Mathf.Rad2Deg
            * Mathf.Atan2(Vector3.Dot(new Vector3(fromRest.x, fromRest.y, fromRest.z), axis), fromRest.w);
        float middle = MiddleOfTwistRange * _outward;
        twist = middle + Mathf.DeltaAngle(middle, twist);
        _lowerArm.localRotation *= Quaternion.AngleAxis(twist * ForearmShareOfTwist, axis);
    }
}
