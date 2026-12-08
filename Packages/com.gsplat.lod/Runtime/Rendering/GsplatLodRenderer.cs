// Renderer core (spec §7.6). The boundary with the rest of the system is
// intentionally narrow (§7.6.1): it draws a splat pool GraphicsBuffer through
// a sorted order buffer; it knows nothing about trees, slicing or streaming.

using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR;

namespace GsplatLod
{
    public sealed class GsplatLodRenderer : System.IDisposable
    {
        public const int SplatInstanceSize = 128;
        const int PrecomputeGroupSize = 64;        // numthreads in GsplatLodPrecompute.compute
        const int MaxDispatchGroups = 65535;

        readonly Material m_material;
        readonly Mesh m_mesh;
        readonly MaterialPropertyBlock m_props;

        // Stereo precompute path (see GsplatLodPrecompute.compute).
        readonly ComputeShader m_precompute;
        readonly int m_precomputeKernel = -1;
        readonly Material m_materialPre;
        readonly MaterialPropertyBlock m_propsPre;
        CommandBuffer m_cmd;
        GraphicsBuffer m_preBuffer;       // uint4 per splat
        GraphicsBuffer m_preAlphaBuffer;  // uint per splat
        GraphicsBuffer m_eyeBuffer;       // uint2 per splat per eye
        int m_preCapacity;
        readonly System.Collections.Generic.List<XRDisplaySubsystem> m_displays = new();

        /// <summary>Use the compute pre-pass for stereo XR cameras: the splat
        /// projection is done once per splat per eye instead of once per quad
        /// corner in the vertex shader. Ignored when compute is unsupported or
        /// the camera is not single-pass stereo.</summary>
        public bool Precompute;

        /// <summary>True when the last Render call used the precompute path.</summary>
        public bool LastUsedPrecompute { get; private set; }

        static readonly int k_splatPre = Shader.PropertyToID("_SplatPre");
        static readonly int k_splatPreAlpha = Shader.PropertyToID("_SplatPreAlpha");
        static readonly int k_splatEye = Shader.PropertyToID("_SplatEye");
        static readonly int k_splatPreOut = Shader.PropertyToID("_SplatPreOut");
        static readonly int k_splatPreAlphaOut = Shader.PropertyToID("_SplatPreAlphaOut");
        static readonly int k_splatEyeOut = Shader.PropertyToID("_SplatEyeOut");
        static readonly int k_eyeCount = Shader.PropertyToID("_EyeCount");
        static readonly int k_eyeStride = Shader.PropertyToID("_EyeStride");
        static readonly int k_eyeView0 = Shader.PropertyToID("_EyeView0");
        static readonly int k_eyeView1 = Shader.PropertyToID("_EyeView1");
        static readonly int k_eyeFocal = Shader.PropertyToID("_EyeFocal");
        static readonly int k_eyeScreen = Shader.PropertyToID("_EyeScreen");

        static readonly int[] k_splatPool =
        {
            Shader.PropertyToID("_SplatPool0"),
            Shader.PropertyToID("_SplatPool1"),
            Shader.PropertyToID("_SplatPool2"),
            Shader.PropertyToID("_SplatPool3"),
        };
        static readonly int k_splatBufferCap = Shader.PropertyToID("_SplatBufferCap");
        static readonly int k_chunkSlotTable = Shader.PropertyToID("_ChunkSlotTable");
        static readonly int k_orderBuffer = Shader.PropertyToID("_OrderBuffer");
        static readonly int k_splatCount = Shader.PropertyToID("_SplatCount");
        static readonly int k_splatInstanceSize = Shader.PropertyToID("_SplatInstanceSize");
        static readonly int k_matrixM = Shader.PropertyToID("_MATRIX_M");
        static readonly int k_gammaToLinear = Shader.PropertyToID("_GammaToLinear");
        static readonly int k_kernelAlphaCutoff = Shader.PropertyToID("_KernelAlphaCutoff");
        static readonly int k_minPixelRadius = Shader.PropertyToID("_MinPixelRadius");

        /// <summary>Minimum contributing alpha; raising it shrinks splat quads
        /// (large fill-rate savings on mobile GPUs at slight quality cost).</summary>
        public float KernelAlphaCutoff = 1f / 255f;

        /// <summary>Minimum on-screen splat radius in pixels; smaller splats
        /// are culled (fill-rate savings).</summary>
        public float MinPixelRadius = 1f;

        public GsplatLodRenderer(Shader shader, ComputeShader precompute = null)
        {
            if (!shader)
                throw new System.ArgumentNullException(nameof(shader), "GsplatLod/Splat shader missing");
            m_material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            m_mesh = CreateBatchQuadMesh(SplatInstanceSize);
            m_props = new MaterialPropertyBlock();

            if (precompute && SystemInfo.supportsComputeShaders && precompute.HasKernel("CSPrecompute"))
            {
                m_precompute = precompute;
                m_precomputeKernel = precompute.FindKernel("CSPrecompute");
                m_materialPre = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
                m_materialPre.EnableKeyword("GSPLAT_PRECOMPUTED");
                m_propsPre = new MaterialPropertyBlock();
                m_cmd = new CommandBuffer { name = "GsplatLod Precompute" };
            }
        }

        /// <summary>True when a precompute shader was given and compute is supported.</summary>
        public bool PrecomputeAvailable => m_precomputeKernel >= 0;

        /// <summary>
        /// Draws <paramref name="count"/> splats. orderBuffer holds sorted
        /// global indices; slotTable maps chunkId to pool slot. The pool may
        /// span up to four buffers (platform max-buffer-size limit): each buffer
        /// serves <paramref name="bufferSplatCapacity"/> splats, so pool index i
        /// reads splatPools[i / cap] at local offset i % cap. splatPools must be
        /// length SplatPagePool.MaxBuffers with unused entries aliased to [0].
        /// <paramref name="bufferCount"/> is how many of them are distinct; the
        /// shader declares only those, because GLES caps vertex-stage shader
        /// storage blocks at 4 on Adreno and counts declared blocks.
        /// <paramref name="camera"/> restricts the draw to one camera; the
        /// caller submits once per camera so that cameras driven by a manual
        /// Camera.Render() (XREAL's capture rig) also get the splats, which an
        /// unrestricted Update-time submission misses when it renders earlier
        /// in the frame than the submission.
        /// </summary>
        public void Render(GraphicsBuffer[] splatPools, int bufferCount, int bufferSplatCapacity,
            GraphicsBuffer slotTable, GraphicsBuffer orderBuffer,
            int count, Matrix4x4 localToWorld, Bounds worldBounds, int layer, bool gammaToLinear,
            Camera camera = null, ScriptableRenderContext? context = null)
        {
            LastUsedPrecompute = false;
            if (count <= 0)
                return;

            // Round up to a declared variant: a 3-buffer pool uses the 4 form.
            int declared = bufferCount <= 1 ? 1 : bufferCount <= 2 ? 2 : 4;

            if (Precompute && TryRenderPrecomputed(splatPools, bufferSplatCapacity, slotTable, orderBuffer,
                    count, localToWorld, worldBounds, layer, gammaToLinear, camera, context, declared))
            {
                LastUsedPrecompute = true;
                return;
            }

            SetPoolVariant(m_material, declared);
            for (int b = 0; b < declared; b++)
                m_props.SetBuffer(k_splatPool[b], splatPools[b]);
            m_props.SetInteger(k_splatBufferCap, bufferSplatCapacity);
            m_props.SetBuffer(k_chunkSlotTable, slotTable);
            m_props.SetBuffer(k_orderBuffer, orderBuffer);
            m_props.SetInteger(k_splatCount, count);
            m_props.SetInteger(k_splatInstanceSize, SplatInstanceSize);
            m_props.SetInteger(k_gammaToLinear, gammaToLinear ? 1 : 0);
            m_props.SetFloat(k_kernelAlphaCutoff, KernelAlphaCutoff);
            m_props.SetFloat(k_minPixelRadius, MinPixelRadius);
            m_props.SetMatrix(k_matrixM, localToWorld);

            var rp = new RenderParams(m_material)
            {
                worldBounds = worldBounds,
                matProps = m_props,
                layer = layer,
                camera = camera,
            };
            Graphics.RenderMeshPrimitives(rp, m_mesh, 0,
                Mathf.CeilToInt(count / (float)SplatInstanceSize));
        }

        bool TryRenderPrecomputed(GraphicsBuffer[] splatPools, int bufferSplatCapacity,
            GraphicsBuffer slotTable, GraphicsBuffer orderBuffer,
            int count, Matrix4x4 localToWorld, Bounds worldBounds, int layer, bool gammaToLinear,
            Camera camera, ScriptableRenderContext? context, int declared)
        {
            if (m_precomputeKernel < 0 || camera == null || !camera.stereoEnabled)
                return false;
            var mode = XRSettings.stereoRenderingMode;
            if (mode != XRSettings.StereoRenderingMode.SinglePassInstanced &&
                mode != XRSettings.StereoRenderingMode.SinglePassMultiview)
                return false;
            if ((count + PrecomputeGroupSize - 1) / PrecomputeGroupSize > MaxDispatchGroups)
                return false;
            if (!TryGetEyes(camera, out Matrix4x4 view0, out Matrix4x4 view1,
                    out float focal0, out float focal1, out Vector2 eyeScreen))
                return false;

            EnsurePrecomputeCapacity(count);

            var cs = m_precompute;
            int k = m_precomputeKernel;
            var cmd = m_cmd;
            cmd.Clear();
            for (int b = 0; b < 4; b++)
                cmd.SetComputeBufferParam(cs, k, k_splatPool[b], splatPools[b]);
            cmd.SetComputeIntParam(cs, k_splatBufferCap, bufferSplatCapacity);
            cmd.SetComputeBufferParam(cs, k, k_chunkSlotTable, slotTable);
            cmd.SetComputeBufferParam(cs, k, k_orderBuffer, orderBuffer);
            cmd.SetComputeBufferParam(cs, k, k_splatPreOut, m_preBuffer);
            cmd.SetComputeBufferParam(cs, k, k_splatPreAlphaOut, m_preAlphaBuffer);
            cmd.SetComputeBufferParam(cs, k, k_splatEyeOut, m_eyeBuffer);
            cmd.SetComputeIntParam(cs, k_splatCount, count);
            cmd.SetComputeIntParam(cs, k_eyeCount, 2);
            cmd.SetComputeIntParam(cs, k_eyeStride, m_preCapacity);
            cmd.SetComputeMatrixParam(cs, k_matrixM, localToWorld);
            cmd.SetComputeMatrixParam(cs, k_eyeView0, view0);
            cmd.SetComputeMatrixParam(cs, k_eyeView1, view1);
            cmd.SetComputeVectorParam(cs, k_eyeFocal, new Vector4(focal0, focal1, 0f, 0f));
            cmd.SetComputeVectorParam(cs, k_eyeScreen, new Vector4(eyeScreen.x, eyeScreen.y, 0f, 0f));
            cmd.SetComputeFloatParam(cs, k_kernelAlphaCutoff, KernelAlphaCutoff);
            cmd.SetComputeFloatParam(cs, k_minPixelRadius, MinPixelRadius);
            cmd.DispatchCompute(cs, k, (count + PrecomputeGroupSize - 1) / PrecomputeGroupSize, 1, 1);

            // Runs before this camera's passes, so the draw below sees the
            // results. Each camera dispatches right before its own render, so
            // reusing the buffers across cameras is safe.
            if (context.HasValue)
                context.Value.ExecuteCommandBuffer(cmd);
            else
                Graphics.ExecuteCommandBuffer(cmd);

            // The precomputed variant declares no pool buffers, but a pool
            // keyword must still be set; keep it in step with the pool.
            SetPoolVariant(m_materialPre, declared);
            m_propsPre.SetBuffer(k_splatPre, m_preBuffer);
            m_propsPre.SetBuffer(k_splatPreAlpha, m_preAlphaBuffer);
            m_propsPre.SetBuffer(k_splatEye, m_eyeBuffer);
            m_propsPre.SetInteger(k_eyeStride, m_preCapacity);
            m_propsPre.SetVector(k_eyeFocal, new Vector4(focal0, focal1, 0f, 0f));
            m_propsPre.SetInteger(k_splatCount, count);
            m_propsPre.SetInteger(k_splatInstanceSize, SplatInstanceSize);
            m_propsPre.SetInteger(k_gammaToLinear, gammaToLinear ? 1 : 0);
            m_propsPre.SetFloat(k_kernelAlphaCutoff, KernelAlphaCutoff);
            m_propsPre.SetFloat(k_minPixelRadius, MinPixelRadius);
            m_propsPre.SetMatrix(k_matrixM, localToWorld);

            var rp = new RenderParams(m_materialPre)
            {
                worldBounds = worldBounds,
                matProps = m_propsPre,
                layer = layer,
                camera = camera,
            };
            Graphics.RenderMeshPrimitives(rp, m_mesh, 0,
                Mathf.CeilToInt(count / (float)SplatInstanceSize));
            return true;
        }

        // Per-eye view matrix and focal length in pixels (eye texture width x
        // P[0][0], the same focal the vertex shader derives). Prefers the XR
        // display subsystem's render parameters, which are what URP itself
        // renders with; falls back to the camera's stereo matrices.
        bool TryGetEyes(Camera camera, out Matrix4x4 view0, out Matrix4x4 view1,
            out float focal0, out float focal1, out Vector2 eyeScreen)
        {
            eyeScreen = new Vector2(XRSettings.eyeTextureWidth, XRSettings.eyeTextureHeight);

            m_displays.Clear();
            SubsystemManager.GetSubsystems(m_displays);
            foreach (var display in m_displays)
            {
                if (!display.running || display.GetRenderPassCount() < 1)
                    continue;
                display.GetRenderPass(0, out XRDisplaySubsystem.XRRenderPass pass);
                if (pass.GetRenderParameterCount() < 2)
                    continue;
                pass.GetRenderParameter(camera, 0, out XRDisplaySubsystem.XRRenderParameter p0);
                pass.GetRenderParameter(camera, 1, out XRDisplaySubsystem.XRRenderParameter p1);
                if (pass.renderTargetDesc.width > 0)
                    eyeScreen = new Vector2(pass.renderTargetDesc.width, pass.renderTargetDesc.height);
                view0 = p0.view;
                view1 = p1.view;
                focal0 = eyeScreen.x * p0.projection.m00;
                focal1 = eyeScreen.x * p1.projection.m00;
                return eyeScreen.x > 0f && focal0 > 0f && focal1 > 0f;
            }

            view0 = camera.GetStereoViewMatrix(Camera.StereoscopicEye.Left);
            view1 = camera.GetStereoViewMatrix(Camera.StereoscopicEye.Right);
            focal0 = eyeScreen.x * camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Left).m00;
            focal1 = eyeScreen.x * camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Right).m00;
            return eyeScreen.x > 0f && focal0 > 0f && focal1 > 0f;
        }

        void EnsurePrecomputeCapacity(int count)
        {
            if (m_preBuffer != null && count <= m_preCapacity)
                return;
            // Grow with headroom so a slowly rising visible count does not
            // reallocate every frame.
            int capacity = Mathf.Max(count + count / 4, 1024);
            ReleasePrecomputeBuffers();
            m_preBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, 16);
            m_preAlphaBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, 4);
            m_eyeBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity * 2, 8);
            m_preCapacity = capacity;
        }

        void ReleasePrecomputeBuffers()
        {
            m_preBuffer?.Dispose();
            m_preBuffer = null;
            m_preAlphaBuffer?.Dispose();
            m_preAlphaBuffer = null;
            m_eyeBuffer?.Dispose();
            m_eyeBuffer = null;
            m_preCapacity = 0;
        }

        static readonly string[] k_poolKeywords = { "GSPLAT_POOLS_1", "GSPLAT_POOLS_2", "GSPLAT_POOLS_4" };

        static void SetPoolVariant(Material material, int declared)
        {
            string want = declared == 1 ? k_poolKeywords[0]
                : declared == 2 ? k_poolKeywords[1] : k_poolKeywords[2];
            foreach (string kw in k_poolKeywords)
            {
                if (kw == want)
                    material.EnableKeyword(kw);
                else
                    material.DisableKeyword(kw);
            }
        }

        // Batched quad mesh: N quads per instance, vertex z carries the
        // in-batch splat index (same trick as gsplat-unity — SPI-safe because
        // it goes through regular mesh instancing).
        static Mesh CreateBatchQuadMesh(int batchSize)
        {
            var positions = new Vector3[4 * batchSize];
            var indices = new int[6 * batchSize];
            for (uint i = 0; i < (uint)batchSize; ++i)
            {
                float zBits;
                unsafe { zBits = *(float*)&i; }
                int b = (int)i * 4;
                positions[b + 0] = new Vector3(-1, -1, zBits);
                positions[b + 1] = new Vector3(1, -1, zBits);
                positions[b + 2] = new Vector3(-1, 1, zBits);
                positions[b + 3] = new Vector3(1, 1, zBits);
                int t = (int)i * 6;
                indices[t + 0] = b + 0;
                indices[t + 1] = b + 1;
                indices[t + 2] = b + 2;
                indices[t + 3] = b + 1;
                indices[t + 4] = b + 3;
                indices[t + 5] = b + 2;
            }

            return new Mesh
            {
                name = "GsplatLodBatchQuad",
                vertices = positions,
                triangles = indices,
                hideFlags = HideFlags.HideAndDontSave,
            };
        }

        public void Dispose()
        {
            if (m_material)
                Object.DestroyImmediate(m_material);
            if (m_mesh)
                Object.DestroyImmediate(m_mesh);
            if (m_materialPre)
                Object.DestroyImmediate(m_materialPre);
            ReleasePrecomputeBuffers();
            m_cmd?.Release();
            m_cmd = null;
        }
    }
}
