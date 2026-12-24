using HandForge.Proto;
using UnityEngine;

// Keeps the generated wire types out of the bone mappings.
public sealed class HandFrame
{
    public const int LandmarkCount = 21;

    private HandFrame(Hand left, Hand right)
    {
        Left = left;
        Right = right;
    }

    /// <summary>The performer's left hand, or null if the frame has none.</summary>
    public Hand Left { get; }

    /// <summary>The performer's right hand, or null if the frame has none.</summary>
    public Hand Right { get; }

    /// <summary>Converts <paramref name="frame"/>, taking the first hand of each label.</summary>
    /// <exception cref="System.ArgumentOutOfRangeException">A hand has fewer than <see cref="LandmarkCount"/> landmarks.</exception>
    /// <exception cref="System.NullReferenceException">A hand has no wrist position; the schema promises one.</exception>
    public static HandFrame FromWire(Frame frame)
    {
        Hand left = null;
        Hand right = null;
        foreach (HandPose hand in frame.Hands)
        {
            // MediaPipe can label both hands the same (observed).
            if (hand.Handedness == Handedness.Left && left == null)
                left = new Hand(hand);
            else if (hand.Handedness == Handedness.Right && right == null)
                right = new Hand(hand);
        }
        return new HandFrame(left, right);
    }

    private static Vector3 ToUnitySpace(Landmark p)
    {
        // A reflection: landmarks are right-handed with +y down, Unity left-handed with +y up.
        // All three negated so the performer's left, up and forward land on the avatar, which faces +z.
        return new Vector3(-p.X, -p.Y, -p.Z);
    }

    /// <summary>One hand in metres, in Unity axes.</summary>
    public sealed class Hand
    {
        internal Hand(HandPose hand)
        {
            Points = new Vector3[LandmarkCount];
            for (int i = 0; i < LandmarkCount; i++)
                Points[i] = ToUnitySpace(hand.Landmarks[i]);
            WristPosition = ToUnitySpace(hand.WristPosition);
        }

        /// <summary>The <see cref="LandmarkCount"/> landmarks, with the origin inside the hand.</summary>
        public Vector3[] Points { get; }

        /// <summary>The wrist, with the origin at the camera lens.</summary>
        public Vector3 WristPosition { get; }
    }
}
