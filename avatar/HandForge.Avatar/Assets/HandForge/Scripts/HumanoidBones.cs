using UnityEngine;

public static class HumanoidBones
{
    /// <summary>Finds the avatar's bones for <paramref name="ids"/>, in that order; on false, <paramref name="missing"/> is the first bone not found.</summary>
    public static bool TryFind(
        Animator animator,
        HumanBodyBones[] ids,
        out Transform[] bones,
        out HumanBodyBones missing)
    {
        bones = new Transform[ids.Length];
        missing = ids[0];
        for (int i = 0; i < ids.Length; i++)
        {
            bones[i] = animator.GetBoneTransform(ids[i]);
            if (bones[i] == null)
            {
                missing = ids[i];
                return false;
            }
        }
        return true;
    }
}
