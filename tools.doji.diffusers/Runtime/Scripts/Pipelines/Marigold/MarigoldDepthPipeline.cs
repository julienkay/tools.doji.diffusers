using Doji.AI.Transformers;
using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The options of the ensembling of <see cref="MarigoldDepthPipeline"/>, diffusers' <c>ensembling_kwargs</c>.
    /// </summary>
    [Serializable]
    public class EnsemblingOptions {

        public enum ReductionMethod { Median, Mean }

        /// <summary>The ensembling function applied in every pixel location.</summary>
        public ReductionMethod Reduction { get; set; } = ReductionMethod.Median;

        /// <summary>Strength of the regularizer that pulls the aligned predictions to the unit range from 0 to 1.</summary>
        public float RegularizerStrength { get; set; } = 0.02f;

        /// <summary>Maximum number of the alignment solver steps.</summary>
        public int MaxIter { get; set; } = 2;

        /// <summary>Alignment solver tolerance. The solver stops when the tolerance is reached.</summary>
        public float Tol { get; set; } = 1e-3f;

        /// <summary>Resolution at which the alignment is performed. Null aligns at the processing resolution.</summary>
        public int? MaxRes { get; set; } = 1024;
    }

    /// <summary>
    /// The arguments of <see cref="MarigoldDepthPipeline"/>.
    /// </summary>
    public class MarigoldDepthParameters : PipelineParameters, IImageParameters {

        /// <summary>
        /// The images to estimate the depth of, in [0, 1]. A <c>Texture</c> or a <c>Tensor&lt;float&gt;</c> of shape
        /// (batch, 1 or 3, height, width) converts to it.
        /// </summary>
        [JsonIgnore]
        public PipelineImageInput Image { get; set; }

        /// <summary>
        /// Number of ensemble predictions. Recommended values are 5 and higher for better precision, or 1 for faster inference.
        /// </summary>
        [JsonProperty("ensemble_size")]
        public int? EnsembleSize { get; set; }

        /// <summary>
        /// Effective processing resolution. When set to `0`, matches the larger input image dimension.
        /// This produces crisper predictions, but may also lead to the overall loss of global context.
        /// Null resolves to the optimal value from the model config.
        /// </summary>
        [JsonProperty("processing_resolution")]
        public int? ProcessingResolution { get; set; }

        /// <summary>
        /// When enabled, the output prediction is resized to match the input dimensions.
        /// When disabled, the longer side of the output will equal to <see cref="ProcessingResolution"/>.
        /// </summary>
        [JsonProperty("match_input_resolution")]
        public bool? MatchInputResolution { get; set; }

        /// <summary>
        /// Resampling method used to resize input images to <see cref="ProcessingResolution"/>.
        /// </summary>
        [JsonProperty("resample_method_input")]
        public ResampleMethod? ResampleMethodInput { get; set; }

        /// <summary>
        /// Resampling method used to resize output predictions to match the input resolution.
        /// </summary>
        [JsonProperty("resample_method_output")]
        public ResampleMethod? ResampleMethodOutput { get; set; }

        /// <summary>
        /// The number of predictions that each run of the models computes at once.
        /// </summary>
        [JsonProperty("batch_size")]
        public int? BatchSize { get; set; }

        /// <summary>
        /// Extra arguments for precise ensembling control.
        /// </summary>
        [JsonProperty("ensembling_kwargs")]
        public EnsemblingOptions EnsemblingOptions { get; set; }

        /// <summary>
        /// When enabled, <see cref="MarigoldDepthOutput.Uncertainty"/> holds the predictive uncertainty map. Needs an
        /// <see cref="EnsembleSize"/> greater than 1.
        /// </summary>
        [JsonProperty("output_uncertainty")]
        public bool? OutputUncertainty { get; set; }

        internal override void FillFrom(PipelineParameters source) {
            base.FillFrom(source);
            if (source is MarigoldDepthParameters s) {
                Image ??= s.Image;
                EnsembleSize ??= s.EnsembleSize;
                ProcessingResolution ??= s.ProcessingResolution;
                MatchInputResolution ??= s.MatchInputResolution;
                ResampleMethodInput ??= s.ResampleMethodInput;
                ResampleMethodOutput ??= s.ResampleMethodOutput;
                BatchSize ??= s.BatchSize;
                EnsemblingOptions ??= s.EnsemblingOptions;
                OutputUncertainty ??= s.OutputUncertainty;
            }
        }
    }

    /// <summary>
    /// Monocular depth estimation with Marigold, diffusers' <c>MarigoldDepthPipeline</c>, for example
    /// <c>prs-eth/marigold-depth-v1-1</c>. See <see href="https://marigoldmonodepth.github.io"/>.
    /// </summary>
    /// <remarks>
    /// <c>Generate</c> returns the depth predictions in [0, 1], of shape (images, 1, height, width): diffusers'
    /// <c>prediction</c> with <c>output_type="pt"</c>. The models load from weights in diffusers' own format.
    /// </remarks>
    public partial class MarigoldDepthPipeline : DiffusionPipeline<MarigoldDepthParameters, MarigoldDepthOutput> {

        private MarigoldPipelineConfig _config;
        public override PipelineConfig Config {
            get { return _config; }
            protected set { _config = value as MarigoldPipelineConfig; }
        }

        public new MarigoldImageProcessor ImageProcessor { get; }

        private bool ScaleInvariant => _config?.ScaleInvariant ?? true;
        private bool ShiftInvariant => _config?.ShiftInvariant ?? true;

#pragma warning disable IDE1006 // Naming Styles
        private int ensembleSize => Parameters.EnsembleSize.Value;
        private int processingResolution => Parameters.ProcessingResolution.Value;
        private bool matchInputResolution => Parameters.MatchInputResolution.Value;
        private ResampleMethod resampleMethodInput => Parameters.ResampleMethodInput.Value;
        private ResampleMethod resampleMethodOutput => Parameters.ResampleMethodOutput.Value;
        private EnsemblingOptions ensemblingOptions => Parameters.EnsemblingOptions;
        private bool outputUncertainty => Parameters.OutputUncertainty.Value;
        private int marigoldBatchSize => Parameters.BatchSize.Value;
#pragma warning restore IDE1006

        private Tensor<float> _emptyTextEmbedding;

        public MarigoldDepthPipeline(
            VaeEncoder vaeEncoder,
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            BackendType backend) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend, vaeEncoder)
        {
            if (vaeEncoder == null) {
                throw new ArgumentNullException(nameof(vaeEncoder));
            }
            ImageProcessor = new MarigoldImageProcessor(VaeScaleFactor);
        }

        public override MarigoldDepthParameters GetDefaultParameters() {
            return new MarigoldDepthParameters() {
                NumInferenceSteps = _config?.DefaultDenoisingSteps,
                EnsembleSize = 1,
                ProcessingResolution = _config?.DefaultProcessingResolution,
                MatchInputResolution = true,
                ResampleMethodInput = ResampleMethod.Bilinear,
                ResampleMethodOutput = ResampleMethod.Bilinear,
                BatchSize = 1,
                EnsemblingOptions = new EnsemblingOptions(),
                OutputUncertainty = false,
            };
        }

        protected override void CheckInputs() {
            if (Parameters.NumInferenceSteps == null) {
                throw new ArgumentException("`num_inference_steps` is not specified and could not be resolved from the model config.");
            }
            if (numInferenceSteps < 1) {
                throw new ArgumentException("`num_inference_steps` must be positive.");
            }
            if (ensembleSize < 1) {
                throw new ArgumentException("`ensemble_size` must be positive.");
            }
            if (ensembleSize == 2) {
                UnityEngine.Debug.LogWarning("`ensemble_size` == 2 results are similar to no ensembling (1); consider increasing the value to at least 3.");
            }
            if (ensembleSize == 1 && outputUncertainty) {
                throw new ArgumentException("Computing uncertainty by setting `output_uncertainty=True` also requires setting `ensemble_size` greater than 1.");
            }
            if (Parameters.ProcessingResolution == null) {
                throw new ArgumentException("`processing_resolution` is not specified and could not be resolved from the model config.");
            }
            if (processingResolution < 0) {
                throw new ArgumentException("`processing_resolution` must be non-negative: 0 for native resolution, or any positive value for downsampled processing.");
            }
            if (processingResolution % VaeScaleFactor != 0) {
                throw new ArgumentException($"`processing_resolution` must be a multiple of {VaeScaleFactor}.");
            }
            if (marigoldBatchSize < 1) {
                throw new ArgumentException("`batch_size` must be positive.");
            }
            if (latents != null && seed != null) {
                throw new ArgumentException("`latents` and `seed` cannot be used together.");
            }
            if (Parameters.Image == null) {
                throw new ArgumentException($"Please provide an 'Image' to estimate depth with a {GetType().Name}.");
            }
        }

        protected override async Task<MarigoldDepthOutput> RunAsync(bool sync) {
            int batch = marigoldBatchSize;

            // Empty text conditioning.
            if (_emptyTextEmbedding == null) {
                await EncodeEmptyTextAsync(sync);
            }

            // Preprocess: normalize, resize to the processing resolution, pad to the VAE scale factor.
            var (processedCpu, padding, originalResolution) = ImageProcessor.Preprocess(image, processingResolution, resampleMethodInput);
            Tensor<float> processed = _ops.NewTensor(processedCpu.shape, processedCpu.DownloadToArray());
            processedCpu.Dispose();
            int numImages = processed.shape[0];

            // Encode the image into latent space, ensembleSize times, and start from noise (or the given latents).
            var (imageLatent, predLatent) = await PrepareLatentsAsync(processed, batch, sync); // [N*E,4,h,w]
            Tensor<float> batchEmptyTextEmbedding = _ops.Repeat(_emptyTextEmbedding, batch, axis: 0);

            // Denoise all N*E latents, batchSize at a time.
            var predLatents = new List<Tensor<float>>();
            for (int i = 0; i < numImages * ensembleSize; i += batch) {
                int end = Math.Min(i + batch, numImages * ensembleSize);
                Tensor<float> batchImageLatent = _ops.Split(imageLatent, 0, i, end);
                Tensor<float> batchPredLatent = _ops.Split(predLatent, 0, i, end);
                int effectiveBatchSize = end - i;
                Tensor<float> text = _ops.Split(batchEmptyTextEmbedding, 0, 0, effectiveBatchSize);

                Scheduler.SetTimesteps(numInferenceSteps);
                foreach (float t in Scheduler.Timesteps) {
                    Tensor<float> batchLatent = _ops.Concat(batchImageLatent, batchPredLatent, axis: 1);
                    using Tensor timestep = Unet.CreateTimestep(new TensorShape(effectiveBatchSize), t);
                    _ops.ExecuteCommandBufferAndClear();
                    Tensor<float> noise = await Unet.ExecuteAsync(batchLatent, timestep, text, sync: sync);
                    batchPredLatent = Scheduler.Step(new Scheduler.StepArgs(noise, t, batchPredLatent, generator: generator)).PrevSample;
                }
                predLatents.Add(batchPredLatent);
            }
            predLatent = predLatents.Count == 1 ? predLatents[0] : (Tensor<float>)_ops.Concat(predLatents, axis: 0);

            // Decode, batchSize at a time.
            var predictions = new List<Tensor<float>>();
            for (int i = 0; i < predLatent.shape[0]; i += batch) {
                predictions.Add(await DecodePredictionAsync(_ops.Split(predLatent, 0, i, Math.Min(i + batch, predLatent.shape[0])), sync));
            }
            Tensor<float> decoded = predictions.Count == 1 ? predictions[0] : (Tensor<float>)_ops.Concat(predictions, axis: 0);
            _ops.ExecuteCommandBufferAndClear();

            // On the CPU: remove the padding, ensemble, and resize to the input.
            TensorShape decodedShape = decoded.shape;
            ImageArray prediction = MarigoldImageProcessor.UnpadImage(
                new ImageArray(decodedShape[0], decodedShape[1], decodedShape[2], decodedShape[3], decoded.DownloadToArray()), padding);
            ImageArray uncertainty = null;
            if (ensembleSize > 1) {
                (prediction, uncertainty) = EnsembleAll(prediction, numImages);
            }
            if (matchInputResolution) {
                prediction = MarigoldImageProcessor.ResizeAntialias(prediction, originalResolution.height, originalResolution.width, resampleMethodOutput, isAA: false);
                if (uncertainty != null) {
                    uncertainty = MarigoldImageProcessor.ResizeAntialias(uncertainty, originalResolution.height, originalResolution.width, resampleMethodOutput, isAA: false);
                }
            }
            Tensor<float> uncertaintyTensor = uncertainty == null ? null
                : new Tensor<float>(new TensorShape(uncertainty.N, uncertainty.C, uncertainty.H, uncertainty.W), uncertainty.Data);
            var predictionTensor = new Tensor<float>(new TensorShape(prediction.N, prediction.C, prediction.H, prediction.W), prediction.Data);
            return new MarigoldDepthOutput(predictionTensor, uncertaintyTensor, CreateMetadata());
        }

        /// <summary>The empty prompt, encoded once and kept by the pipeline.</summary>
        private async Task EncodeEmptyTextAsync(bool sync) {
            int[] ids = Tokenizer.Encode("", padding: Padding.None, maxLength: Tokenizer.ModelMaxLength, truncation: Truncation.LongestFirst)
                .InputIds.ToArray();
            using var inputIds = new Tensor<int>(new TensorShape(1, ids.Length), ids);
            await TextEncoder.ExecuteAsync(inputIds, sync);
            _emptyTextEmbedding = TextEncoder.CopyOutput(0) as Tensor<float>;
        }

        /// <summary>
        /// diffusers' <c>prepare_latents</c>: the latent mode of each image times the scaling factor, repeated for each
        /// ensemble member, and the noise to denoise.
        /// </summary>
        private async Task<(Tensor<float> imageLatent, Tensor<float> predLatent)> PrepareLatentsAsync(Tensor<float> processed, int batch, bool sync) {
            var encoded = new List<Tensor<float>>();
            for (int i = 0; i < processed.shape[0]; i += batch) {
                Tensor<float> slice = _ops.Split(processed, 0, i, Math.Min(i + batch, processed.shape[0]));
                _ops.ExecuteCommandBufferAndClear();
                encoded.Add(_ops.Mul(await VaeEncoder.ExecuteAsync(slice, sync), VaeScalingFactor));
            }
            Tensor<float> imageLatent = encoded.Count == 1 ? encoded[0] : (Tensor<float>)_ops.Concat(encoded, axis: 0);
            if (ensembleSize > 1) {
                // repeat_interleave along the batch.
                TensorShape shape = imageLatent.shape;
                int length = shape.length / shape[0];
                Tensor<float> expanded = _ops.Expand(_ops.Reshape(imageLatent, new TensorShape(shape[0], 1, length)), new TensorShape(shape[0], ensembleSize, length));
                imageLatent = _ops.Reshape(expanded, new TensorShape(shape[0] * ensembleSize, shape[1], shape[2], shape[3]));
            }
            if (latents == null) {
                return (imageLatent, _ops.RandomNormal(imageLatent.shape, 0, 1, seed.Value));
            }
            if (latents.shape != imageLatent.shape) {
                throw new ArgumentException($"`latents` has unexpected shape={latents.shape} expected={imageLatent.shape}.");
            }
            return (imageLatent, latents);
        }

        /// <summary>
        /// diffusers' <c>decode_prediction</c>: the mean of the decoded channels, clipped to [-1, 1] and shifted to [0, 1].
        /// </summary>
        private async Task<Tensor<float>> DecodePredictionAsync(Tensor<float> predLatent, bool sync) {
            Tensor<float> scaled = _ops.Div(predLatent, VaeScalingFactor);
            _ops.ExecuteCommandBufferAndClear();
            Tensor<float> prediction = await VaeDecoder.ExecuteAsync(scaled, sync);
            prediction = _ops.ReduceMean(prediction, new[] { 1 }, keepDim: true);
            prediction = _ops.Clip(prediction, -1.0f, 1.0f);
            return _ops.Div(_ops.Add(prediction, 1.0f), 2.0f);
        }

        private (ImageArray prediction, ImageArray uncertainty) EnsembleAll(ImageArray prediction, int numImages) {
            int plane = prediction.H * prediction.W;
            var depth = new ImageArray(numImages, 1, prediction.H, prediction.W);
            var uncertainty = outputUncertainty ? new ImageArray(numImages, 1, prediction.H, prediction.W) : null;
            for (int n = 0; n < numImages; n++) {
                var members = new ImageArray(ensembleSize, 1, prediction.H, prediction.W);
                Array.Copy(prediction.Data, n * ensembleSize * plane, members.Data, 0, ensembleSize * plane);
                var (d, u) = EnsembleDepth(members, ScaleInvariant, ShiftInvariant, outputUncertainty, ensemblingOptions ?? new EnsemblingOptions());
                Array.Copy(d, 0, depth.Data, n * plane, plane);
                if (uncertainty != null) {
                    Array.Copy(u, 0, uncertainty.Data, n * plane, plane);
                }
            }
            return (depth, uncertainty);
        }

        /// <summary>
        /// diffusers' <c>ensemble_depth</c>: aligns the scale and shift of the predictions of one image with each other,
        /// combines them per pixel, and normalizes the result to [0, 1]. The alignment minimizes the same cost with
        /// the same BFGS solver, computed in double precision.
        /// </summary>
        /// <param name="depth">The predictions of one image, shape (ensemble, 1, height, width).</param>
        internal static (float[] depth, float[] uncertainty) EnsembleDepth(ImageArray depth, bool scaleInvariant, bool shiftInvariant,
            bool outputUncertainty, EnsemblingOptions options)
        {
            if (!scaleInvariant && shiftInvariant) {
                throw new ArgumentException("Pure shift-invariant ensembling is not supported.");
            }
            int e = depth.N;
            bool shift = scaleInvariant && shiftInvariant;
            bool median = options.Reduction == EnsemblingOptions.ReductionMethod.Median;

            double[] param = null;
            if (scaleInvariant || shiftInvariant) {
                ImageArray toAlign = depth;
                if (options.MaxRes is int maxRes && Math.Max(depth.H, depth.W) > maxRes) {
                    toAlign = MarigoldImageProcessor.ResizeToMaxEdge(depth, maxRes, ResampleMethod.NearestExact);
                }
                double[] values = Array.ConvertAll(toAlign.Data, v => (double)v);
                int pixels = toAlign.H * toAlign.W;
                param = InitParam(values, e, pixels, shift);
                double[] aligned = new double[values.Length];
                double[] scratch = new double[e];
                double[] reduced = new double[pixels];
                double Cost(double[] p) {
                    Align(values, p, e, pixels, shift, aligned);
                    double cost = 0.0;
                    for (int i = 0; i < e; i++) {
                        for (int j = i + 1; j < e; j++) {
                            double sum = 0.0;
                            for (int k = 0; k < pixels; k++) {
                                double diff = aligned[i * pixels + k] - aligned[j * pixels + k];
                                sum += diff * diff;
                            }
                            cost += Math.Sqrt(sum / pixels);
                        }
                    }
                    if (options.RegularizerStrength > 0) {
                        Reduce(aligned, e, pixels, median, scratch, reduced);
                        double errNear = Math.Abs(reduced.Min());
                        double errFar = Math.Abs(1.0 - reduced.Max());
                        cost += (errNear + errFar) * options.RegularizerStrength;
                    }
                    return cost;
                }
                param = Bfgs.Minimize(Cost, param, options.Tol, options.MaxIter);
            }

            int n = depth.H * depth.W;
            double[] all = Array.ConvertAll(depth.Data, v => (double)v);
            if (param != null) {
                Align(all, param, e, n, shift, all);
            }
            double[] prediction = new double[n];
            double[] uncertainty = outputUncertainty ? new double[n] : null;
            double[] member = new double[e];
            for (int k = 0; k < n; k++) {
                for (int i = 0; i < e; i++) {
                    member[i] = all[i * n + k];
                }
                if (median) {
                    double m = Median(member);
                    prediction[k] = m;
                    if (uncertainty != null) {
                        for (int i = 0; i < e; i++) {
                            member[i] = Math.Abs(all[i * n + k] - m);
                        }
                        uncertainty[k] = Median(member);
                    }
                } else {
                    double mean = member.Sum() / e;
                    prediction[k] = mean;
                    if (uncertainty != null) {
                        // torch.std: the unbiased estimate.
                        double sq = 0.0;
                        foreach (double v in member) {
                            sq += (v - mean) * (v - mean);
                        }
                        uncertainty[k] = Math.Sqrt(sq / (e - 1));
                    }
                }
            }

            double max = prediction.Max();
            double min = shift ? prediction.Min() : 0.0;
            double range = Math.Max(max - min, 1e-6);
            var depthOut = new float[n];
            for (int k = 0; k < n; k++) {
                depthOut[k] = (float)((prediction[k] - min) / range);
            }
            float[] uncertaintyOut = uncertainty == null ? null : Array.ConvertAll(uncertainty, u => (float)(u / range));
            return (depthOut, uncertaintyOut);
        }

        private static double[] InitParam(double[] depth, int e, int pixels, bool shift) {
            var param = new double[shift ? 2 * e : e];
            for (int i = 0; i < e; i++) {
                double min = double.PositiveInfinity, max = double.NegativeInfinity;
                for (int k = 0; k < pixels; k++) {
                    double v = depth[i * pixels + k];
                    min = Math.Min(min, v);
                    max = Math.Max(max, v);
                }
                if (shift) {
                    double s = 1.0 / Math.Max(max - min, 1e-6);
                    param[i] = s;
                    param[e + i] = -s * min;
                } else {
                    param[i] = 1.0 / Math.Max(max, 1e-6);
                }
            }
            return param;
        }

        private static void Align(double[] depth, double[] param, int e, int pixels, bool shift, double[] result) {
            for (int i = 0; i < e; i++) {
                double s = param[i];
                double t = shift ? param[e + i] : 0.0;
                for (int k = 0; k < pixels; k++) {
                    result[i * pixels + k] = depth[i * pixels + k] * s + t;
                }
            }
        }

        private static void Reduce(double[] aligned, int e, int pixels, bool median, double[] scratch, double[] result) {
            for (int k = 0; k < pixels; k++) {
                for (int i = 0; i < e; i++) {
                    scratch[i] = aligned[i * pixels + k];
                }
                result[k] = median ? Median(scratch) : scratch.Sum() / e;
            }
        }

        /// <summary>torch.median: the lower of the two middle values for an even count. Sorts <paramref name="values"/>.</summary>
        private static double Median(double[] values) {
            for (int i = 1; i < values.Length; i++) {
                double v = values[i];
                int j = i - 1;
                while (j >= 0 && values[j] > v) {
                    values[j + 1] = values[j];
                    j--;
                }
                values[j + 1] = v;
            }
            return values[(values.Length - 1) / 2];
        }

        public override void Dispose() {
            base.Dispose();
            _emptyTextEmbedding?.Dispose();
        }
    }
}
