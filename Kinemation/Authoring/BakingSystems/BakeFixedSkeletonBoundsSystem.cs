using Latios.Psyshock;
using Latios.Transforms;
using Unity.Burst;
using Unity.Collections;
using Unity.Entities;
using Unity.Jobs;
using Unity.Mathematics;

namespace Latios.Kinemation.Authoring
{
    [BakingType]
    internal struct SkeletonBoundsRequest : IComponentData
    {
        public bool manual;
        public Aabb bounds;
    }

    // Keep one summary per clip request so an incremental bake can reuse unchanged clips.
    [BakingType]
    internal struct BoundsClipOwner : IComponentData
    {
        public Entity skeleton;
    }

    [BakingType]
    internal struct SampledBoneRange : IBufferElementData
    {
        public float3 min;
        public float3 max;
        public float maxScale;
    }
}

namespace Latios.Kinemation.Authoring.Systems
{
#if !LATIOS_DISABLE_ACL
    [BurstCompile]
    internal struct CaptureBoneRangesJob : IJob
    {
        [ReadOnly] public NativeArray<int> parents;
        [ReadOnly] public NativeArray<TransformQvvs> rest;
        [ReadOnly] public NativeArray<TransformQvvs> samples;
        [ReadOnly] public NativeArray<SkeletonClipToBake> clips;
        public NativeArray<SampledBoneRange> ranges;

        public void Execute()
        {
            var pose = new NativeArray<TransformQvvs>(parents.Length, Allocator.Temp);
            // As in OptimizedSkeletonAspect.Sync, root motion belongs to the entity.
            pose[0] = TransformQvvs.identity;
            ranges[0] = new SampledBoneRange { maxScale = 1f };
            for (int i = 1; i < parents.Length; i++)
            {
                var bone = qvvs.mul(pose[parents[i]], rest[i]);
                pose[i] = bone;
                ranges[i] = new SampledBoneRange
                {
                    min = bone.position, max = bone.position, maxScale = math.cmax(math.abs(bone.stretch * bone.scale))
                };
            }

            foreach (var clip in clips)
            {
                int count = clip.boneTransformCount / parents.Length;
                for (int frame = 0; frame < count; frame++)
                {
                    for (int i = 1; i < parents.Length; i++)
                    {
                        var local = samples[clip.boneTransformStart + i * count + frame];
                        var bone = qvvs.mul(pose[parents[i]], local);
                        pose[i] = bone;
                        var range = ranges[i];
                        range.min = math.min(range.min, bone.position);
                        range.max = math.max(range.max, bone.position);
                        range.maxScale = math.max(range.maxScale, math.cmax(math.abs(bone.stretch * bone.scale)));
                        ranges[i] = range;
                    }
                }
            }
        }
    }
#endif

    [WorldSystemFilter(WorldSystemFilterFlags.BakingSystem)]
    [DisableAutoCreation]
    [BurstCompile]
    public partial struct BakeFixedSkeletonBoundsSystem : ISystem
    {
        [BakingType]
        struct GeneratedBounds : IComponentData { }

        [BurstCompile]
        public void OnUpdate(ref SystemState state)
        {
            var commands = new EntityCommandBuffer(state.WorldUpdateAllocator);
            var query = SystemAPI.QueryBuilder().WithAll<BoundsClipOwner>().WithOptions(EntityQueryOptions.IncludePrefab | EntityQueryOptions.IncludeDisabledEntities).Build();
            var sets = new NativeParallelMultiHashMap<Entity, Entity>(query.CalculateEntityCount(), state.WorldUpdateAllocator);
            foreach (var (owner, set) in SystemAPI.Query<RefRO<BoundsClipOwner>>().WithOptions(EntityQueryOptions.IncludePrefab | EntityQueryOptions.IncludeDisabledEntities).WithEntityAccess())
                sets.Add(owner.ValueRO.skeleton, set);

            // Only remove bounds created by this system, including on authoring removal.
            foreach (var (_, root) in SystemAPI.Query<RefRO<FixedSkeletonBounds>>().WithAll<GeneratedBounds>().WithNone<SkeletonBoundsRequest>().WithOptions(EntityQueryOptions.IncludePrefab | EntityQueryOptions.IncludeDisabledEntities).WithEntityAccess())
                Remove(commands, root);

            var bindings = new NativeList<short>(state.WorldUpdateAllocator);
            foreach (var (request, meshes, root) in SystemAPI.Query<RefRO<SkeletonBoundsRequest>, DynamicBuffer<AutoBindSkinnedMeshToSkeleton>>()
                         .WithOptions(EntityQueryOptions.IncludePrefab | EntityQueryOptions.IncludeDisabledEntities).WithEntityAccess())
            {
                var bounds = request.ValueRO.bounds;
                if (request.ValueRO.manual || TryCalculate(state.EntityManager, root, meshes, sets, bindings, out bounds))
                {
                    commands.AddComponent(root, new FixedSkeletonBounds { localBounds = bounds });
                    commands.AddComponent<GeneratedBounds>(root);
                }
                else if (SystemAPI.HasComponent<GeneratedBounds>(root))
                    Remove(commands, root);
            }
            commands.Playback(state.EntityManager);
        }

        static void Remove(EntityCommandBuffer commands, Entity root)
        {
            commands.RemoveComponent<FixedSkeletonBounds>(root);
            commands.RemoveComponent<GeneratedBounds>(root);
        }

        static bool TryCalculate(EntityManager em, Entity root, DynamicBuffer<AutoBindSkinnedMeshToSkeleton> meshes,
                                 NativeParallelMultiHashMap<Entity, Entity> sets, NativeList<short> bindings, out Aabb bounds)
        {
            bounds = default;
            if (!sets.ContainsKey(root) || !em.HasComponent<SkeletonBindingPathsBlobReference>(root))
                return false;
            var paths = em.GetComponentData<SkeletonBindingPathsBlobReference>(root).blob;
            if (!paths.IsCreated)
                return false;

            int count = paths.Value.pathsInReversedNotation.Length;
            var radii = new NativeArray<float>(count, Allocator.Temp);
            foreach (var mesh in meshes)
            {
                var entity = mesh.skinnedMeshEntity;
                if (!em.HasComponent<MeshDeformDataBlobReference>(entity))
                    return false;
                var data = em.GetComponentData<MeshDeformDataBlobReference>(entity).blob;
                if (!data.IsCreated)
                    return false;

                if (em.HasBuffer<OverrideSkinningBoneIndex>(entity))
                {
                    bindings.Clear();
                    bindings.AddRange(em.GetBuffer<OverrideSkinningBoneIndex>(entity, true).Reinterpret<short>().AsNativeArray());
                }
                else
                {
                    if (!em.HasComponent<MeshBindingPathsBlobReference>(entity))
                        return false;
                    var meshPaths = em.GetComponentData<MeshBindingPathsBlobReference>(entity).blob;
                    if (!meshPaths.IsCreated || !BindingUtilities.TrySolveBindings(meshPaths, paths, bindings, out _))
                        return false;
                }

                ref var offsets = ref data.Value.skinningData.maxRadialOffsetsInBoneSpaceByBone;
                if (bindings.Length != offsets.Length)
                    return false;
                for (int i = 0; i < bindings.Length; i++)
                {
                    int bone = bindings[i];
                    if ((uint)bone >= (uint)count)
                        return false;
                    radii[bone] = math.max(radii[bone], offsets[i]);
                }
            }

            float3 min = float.MaxValue;
            float3 max = float.MinValue;
            foreach (var set in sets.GetValuesForKey(root))
            {
                var ranges = em.GetBuffer<SampledBoneRange>(set, true);
                if (ranges.Length != count)
                    return false;
                for (int i = 0; i < count; i++)
                {
                    if (radii[i] <= 0f)
                        continue;
                    var range = ranges[i];
                    float radius = radii[i] * range.maxScale;
                    min = math.min(min, range.min - radius);
                    max = math.max(max, range.max + radius);
                }
            }
            if (!math.all(min <= max & math.isfinite(min) & math.isfinite(max)))
                return false;

            // Leave room for interpolation, compression and inertial blends between poses.
            float3 margin = math.max(0.05f, (max - min) * 0.1f);
            bounds = new Aabb(min - margin, max + margin);
            return true;
        }
    }
}
