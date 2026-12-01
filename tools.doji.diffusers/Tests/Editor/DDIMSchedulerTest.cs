using NUnit.Framework;
using Unity.InferenceEngine;
using static Doji.AI.Diffusers.Scheduler;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Tests for <see cref="DDIMScheduler"/>.
    /// </summary>
    public class DDIMSchedulerTest {

        private DDIMScheduler _scheduler;

        private float[] ExpectedBetas {
            get {
                return TestUtils.LoadFromFile("ddim_test_betas");
            }
        }

        /// <summary>
        /// Loads deterministic random samples with shape (4, 3, 8, 8)
        /// </summary>
        private Tensor<float> DummySamples {
            get {
                return TestUtils.LoadTensorFromFile("scheduler_test_random_samples", new TensorShape(4, 3, 8, 8));
            }
        }

        /// <summary>
        /// Load expected after running a full loop with deterministic inputs
        /// </summary>
        private float[] ExpectedOutput {
            get {
                return TestUtils.LoadFromFile("ddim_test_expected_output");
            }
        }

        private Ops _ops;

        [SetUp]
        public void SetUp() {
            var config = new SchedulerConfig() {
                BetaEnd = 0.02f,
                BetaSchedule = Schedule.Linear,
                BetaStart = 0.0001f,
                NumTrainTimesteps = 1000,
                ClipSample = true,
                SetAlphaToOne = false,
                StepsOffset = 1,
                PredictionType = Prediction.V_Prediction,
            };
            _ops = new Ops(BackendType.GPUCompute);
            _scheduler = new DDIMScheduler(config);
            _scheduler.Ops = _ops;
        }

        /// <summary>
        /// The betas of diffusers' rescale_zero_terminal_snr for the scaled_linear schedule of Stable Diffusion,
        /// as prs-eth/marigold-depth-v1-1 uses it.
        /// </summary>
        [Test]
        public void RescaleZeroTerminalSnr_MatchesDiffusers() {
            var betas = new float[1000];
            for (int i = 0; i < betas.Length; i++) {
                float b = UnityEngine.Mathf.Lerp(UnityEngine.Mathf.Sqrt(0.00085f), UnityEngine.Mathf.Sqrt(0.012f), i / 999f);
                betas[i] = b * b;
            }
            float[] rescaled = DDIMScheduler.RescaleZeroTerminalSnr(betas);
            float[] actual = { rescaled[0], rescaled[1], rescaled[500], rescaled[998], rescaled[999] };
            TestUtils.AssertClose(new[] { 0.00085002f, 0.00091726f, 0.00553083f, 0.75113177f, 1.0f }, actual, 1e-5f, "rescaled betas");
        }

        /// <summary>The timesteps of diffusers' DDIMScheduler(timestep_spacing="trailing").</summary>
        [TestCase(1, new float[] { 999 })]
        [TestCase(3, new float[] { 999, 666, 332 })]
        [TestCase(4, new float[] { 999, 749, 499, 249 })]
        [TestCase(10, new float[] { 999, 899, 799, 699, 599, 499, 399, 299, 199, 99 })]
        public void SetTimesteps_Trailing_MatchesDiffusers(int steps, float[] expected) {
            using var scheduler = new DDIMScheduler(new SchedulerConfig { TimestepSpacing = Spacing.Trailing });
            scheduler.SetTimesteps(steps);
            Assert.That(scheduler.Timesteps, Is.EqualTo(expected));
        }

        [TearDown]
        public void TearDown() {
            _scheduler?.Dispose();
            _ops?.Dispose();
        }

        [Test]
        public void TestInit() {
            Assert.That(_scheduler.Timesteps, Is.Not.Null);
            Assert.That(_scheduler.Timesteps.Length, Is.EqualTo(1000));
            for (int i = 0; i < 1000; i++) {
                Assert.That(_scheduler.Timesteps[i], Is.EqualTo(1000 - i - 1));
            }
        }

        [Test]
        public void TestBetas() {
            CollectionAssert.AreEqual(ExpectedBetas, _scheduler.Betas, new FloatArrayComparer(0.00001f));
        }

        [Test]
        public void TestStepsOffset() {
            _scheduler.SetTimesteps(10);
            var expected = new int[] { 901, 801, 701, 601, 501, 401, 301, 201, 101, 1 };
            CollectionAssert.AreEqual(expected, _scheduler.Timesteps);
        }

        [Test]
        public void TestFullLoop() {
            _scheduler.SetTimesteps(10);
            using var dummySamples = DummySamples;
            var sample = dummySamples;

            foreach (int t in _scheduler.Timesteps) {
                var residual = Model(sample, t);
                var stepArgs = new StepArgs(residual, t, sample);
                sample = _scheduler.Step(stepArgs).PrevSample;
            }

            _ops.ExecuteCommandBufferAndClear();
            CollectionAssert.AreEqual(ExpectedOutput, sample.DownloadToArray(), new FloatArrayComparer(0.00001f));
        }

        private Tensor<float> Model(Tensor<float> sampleTensor, int t) {
            var result = _ops.Mul(sampleTensor, (float)t / (t + 1));
            _ops.ExecuteCommandBufferAndClear();
            return result;
        }
    }
}