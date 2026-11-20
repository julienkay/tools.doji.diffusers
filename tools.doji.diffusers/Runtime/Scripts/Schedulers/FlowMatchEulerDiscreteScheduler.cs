using System;
using System.Linq;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The Euler scheduler for flow matching models (FLUX, SD3), diffusers' <c>FlowMatchEulerDiscreteScheduler</c>.
    /// The model predicts the velocity, and each step moves the sample along it: <c>x + (sigma_next - sigma) * v</c>.
    /// </summary>
    /// <remarks>
    /// Supports the static shift and the dynamic, resolution-dependent shift (<c>use_dynamic_shifting</c> with a
    /// <c>mu</c>). Karras, exponential and beta sigmas, a terminal shift, inverted sigmas and stochastic sampling
    /// are not supported yet.
    /// </remarks>
    public class FlowMatchEulerDiscreteScheduler : Scheduler {

        /// <summary>
        /// The noise levels of the schedule, with a final 0: one more than <see cref="Scheduler.Timesteps"/>.
        /// </summary>
        public float[] Sigmas { get; private set; }

        private int? _stepIndex;
        private int? _beginIndex;
        private readonly float _sigmaMin;
        private readonly float _sigmaMax;

        public FlowMatchEulerDiscreteScheduler(SchedulerConfig config, BackendType backend = BackendType.GPUCompute) : base(config, backend) {
            Config.NumTrainTimesteps ??= 1000;
            Config.Shift ??= 1.0f;
            Config.UseDynamicShifting ??= false;
            Config.TimeShiftType ??= "exponential";
            if (Config.UseKarrasSigmas == true || Config.UseExponentialSigmas == true || Config.UseBetaSigmas == true
                || Config.ShiftTerminal != null || Config.InvertSigmas == true || Config.StochasticSampling == true) {
                throw new NotSupportedException("FlowMatchEulerDiscreteScheduler supports neither Karras, exponential or beta sigmas, " +
                    "a terminal shift, inverted sigmas, nor stochastic sampling yet.");
            }
            if (Config.TimeShiftType != "exponential" && Config.TimeShiftType != "linear") {
                throw new ArgumentException($"`time_shift_type` must be 'exponential' or 'linear', not '{Config.TimeShiftType}'.");
            }

            int n = NumTrainTimesteps;
            float[] sigmas = Enumerable.Range(0, n).Select(i => (n - i) / (float)n).ToArray();
            if (Config.UseDynamicShifting == false) {
                sigmas = StaticShift(sigmas);
            }
            Sigmas = sigmas;
            Timesteps = sigmas.Select(s => s * n).ToArray();
            _sigmaMax = sigmas[0];
            _sigmaMin = sigmas[^1];
        }

        /// <summary>
        /// Sets a schedule of <paramref name="numInferenceSteps"/> evenly spaced timesteps. A scheduler with
        /// dynamic shifting needs a <c>mu</c>: use <see cref="SetTimesteps(float[], float?)"/>.
        /// </summary>
        public override void SetTimesteps(int numInferenceSteps) {
            float[] sigmas = ArrayUtils.Linspace(_sigmaMax * NumTrainTimesteps, _sigmaMin * NumTrainTimesteps, numInferenceSteps)
                .Select(t => t / NumTrainTimesteps).ToArray();
            SetSchedule(sigmas, null);
        }

        /// <summary>
        /// Sets the schedule from the given <paramref name="sigmas"/>, shifted by <paramref name="mu"/> when
        /// the scheduler uses dynamic shifting, as diffusers' <c>set_timesteps(sigmas=..., mu=...)</c> does.
        /// </summary>
        public void SetTimesteps(float[] sigmas, float? mu) {
            SetSchedule(sigmas, mu);
        }

        private void SetSchedule(float[] sigmas, float? mu) {
            if (Config.UseDynamicShifting == true) {
                if (mu == null) {
                    throw new ArgumentException("`mu` must be given when `use_dynamic_shifting` is true.");
                }
                sigmas = TimeShift(mu.Value, sigmas);
            } else {
                sigmas = StaticShift(sigmas);
            }
            NumInferenceSteps = sigmas.Length;
            Timesteps = sigmas.Select(s => s * NumTrainTimesteps).ToArray();
            Sigmas = sigmas.Append(0f).ToArray();
            _stepIndex = null;
            _beginIndex = null;
        }

        private float[] StaticShift(float[] sigmas) {
            float shift = Config.Shift.Value;
            return sigmas.Select(s => shift * s / (1 + (shift - 1) * s)).ToArray();
        }

        private float[] TimeShift(float mu, float[] sigmas) {
            float m = Config.TimeShiftType == "exponential" ? (float)Math.Exp(mu) : mu;
            return sigmas.Select(t => m / (m + (1f / t - 1f))).ToArray();
        }

        /// <inheritdoc/>
        public override void SetBeginIndex(int beginIndex) {
            _beginIndex = beginIndex;
        }

        /// <inheritdoc/>
        public override SchedulerOutput Step(StepArgs args) {
            SetStepArgs(args);
            _stepIndex ??= _beginIndex ?? IndexForTimestep(timestep);
            float dt = Sigmas[_stepIndex.Value + 1] - Sigmas[_stepIndex.Value];
            Tensor<float> prevSample = Ops.Add(sample, Ops.Mul(modelOutput, dt));
            _stepIndex++;
            return new SchedulerOutput(prevSample);
        }

        /// <summary>
        /// The index of <paramref name="t"/> in the schedule. A timestep that appears twice gives the second
        /// index, so that a schedule that starts in the middle does not skip a sigma.
        /// </summary>
        private int IndexForTimestep(float t) {
            int[] indices = Enumerable.Range(0, Timesteps.Length).Where(i => Timesteps[i] == t).ToArray();
            if (indices.Length == 0) {
                throw new ArgumentException($"The timestep {t} is not in the schedule.");
            }
            return indices[indices.Length > 1 ? 1 : 0];
        }

        public static FlowMatchEulerDiscreteScheduler FromConfig(SchedulerConfig cfg, BackendType b) => FromConfig<FlowMatchEulerDiscreteScheduler>(cfg, b);
    }
}
