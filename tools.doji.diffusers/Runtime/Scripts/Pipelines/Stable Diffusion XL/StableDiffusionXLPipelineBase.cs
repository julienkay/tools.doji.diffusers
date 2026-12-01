using Doji.AI.Transformers;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The parts that diffusers' SDXL pipelines have in common: two text encoders and the added time ids.
    /// </summary>
    public abstract class StableDiffusionXLPipelineBase<TParameters> : DiffusionPipeline<TParameters, ImagePipelineOutput>, IStableDiffusionXLEncoders
        where TParameters : PipelineParameters, new() {

        private StableDiffusionXLPipelineConfig _config;
        public override PipelineConfig Config {
            get { return _config; }
            protected set { _config = value as StableDiffusionXLPipelineConfig; }
        }

        public CLIPTokenizer Tokenizer2 { get; }
        public TextEncoder TextEncoder2 { get; }

        /// <summary>
        /// The tokenizers and text encoders that encode the prompt. A refiner has only the second ones.
        /// </summary>
        public List<(CLIPTokenizer Tokenizer, TextEncoder TextEncoder)> Encoders => Tokenizer != null && TextEncoder != null
            ? new() { (Tokenizer, TextEncoder), (Tokenizer2, TextEncoder2) }
            : new() { (Tokenizer2, TextEncoder2) };

        protected StableDiffusionXLPipelineBase(
            VaeDecoder vaeDecoder,
            TextEncoder textEncoder,
            CLIPTokenizer tokenizer,
            Scheduler scheduler,
            Unet unet,
            TextEncoder textEncoder2,
            CLIPTokenizer tokenizer2,
            BackendType backend,
            VaeEncoder vaeEncoder = null) : base(vaeDecoder, textEncoder, tokenizer, scheduler, unet, backend, vaeEncoder)
        {
            Tokenizer2 = tokenizer2;
            TextEncoder2 = textEncoder2;
        }

        /// <summary>
        /// Create a pipeline reusing the components of the given SDXL pipeline.
        /// </summary>
        internal StableDiffusionXLPipelineBase(DiffusionPipeline pipe) : base(pipe) {
            var encoders = (IStableDiffusionXLEncoders)pipe;
            Tokenizer2 = encoders.Tokenizer2;
            TextEncoder2 = encoders.TextEncoder2;
        }

        /// <summary>
        /// <c>StableDiffusionXLPipeline.encode_prompt</c> of diffusers.
        /// </summary>
        internal override async Task<Embeddings> EncodePromptAsync(
            Input prompt,
            int numImagesPerPrompt,
            bool doClassifierFreeGuidance,
            Input negativePrompt = null,
            Tensor<float> promptEmbeds = null,
            Tensor<float> negativePromptEmbeds = null,
            Tensor<float> pooledPromptEmbeds = null,
            Tensor<float> negativePooledPromptEmbeds = null,
            bool sync = false)
        {
            int batchSize = GetBatchSize(prompt, promptEmbeds);

            if (promptEmbeds == null) {
                var promptEmbedsList = new List<Tensor<float>>();
                foreach (var (tokenizer, textEncoder) in Encoders) {
                    Tensor<int> textInputIds = TokenizePrompt(tokenizer, prompt);
                    ModelOutput outputs = await textEncoder.ExecuteAsync(textInputIds, sync);

                    // We are only ALWAYS interested in the pooled output of the final text encoder
                    if (pooledPromptEmbeds == null && outputs[0].shape.rank == 2) {
                        pooledPromptEmbeds = CopyOwnedOutput(textEncoder, 0);
                    }
                    promptEmbedsList.Add(CopyOwnedOutput(textEncoder, -2));
                }
                promptEmbeds = _ops.Concatenate(promptEmbedsList, -1);
            }

            // get unconditional embeddings for classifier free guidance
            bool zeroOutNegativePrompt = negativePrompt is null && _config.ForceZerosForEmptyPrompt;
            if (doClassifierFreeGuidance && negativePromptEmbeds is null && zeroOutNegativePrompt) {
                negativePromptEmbeds = _ops.Zeros<float>(promptEmbeds.shape);
                negativePooledPromptEmbeds = _ops.Zeros<float>(pooledPromptEmbeds.shape);
            } else if (doClassifierFreeGuidance && negativePromptEmbeds is null) {
                BatchInput uncondTokens = GetUncondTokens(prompt, negativePrompt, batchSize);
                var negativePromptEmbedsList = new List<Tensor<float>>();
                foreach (var (tokenizer, textEncoder) in Encoders) {
                    Tensor<int> uncondInputIds = Tokenize(tokenizer, uncondTokens, promptEmbeds.shape[1]);
                    ModelOutput outputs = await textEncoder.ExecuteAsync(uncondInputIds, sync);

                    // We are only ALWAYS interested in the pooled output of the final text encoder
                    if (negativePooledPromptEmbeds == null && outputs[0].shape.rank == 2) {
                        negativePooledPromptEmbeds = CopyOwnedOutput(textEncoder, 0);
                    }
                    negativePromptEmbedsList.Add(CopyOwnedOutput(textEncoder, -2));
                }
                negativePromptEmbeds = _ops.Concatenate(negativePromptEmbedsList, -1);
            }

            // duplicate text embeddings for each generation per prompt
            promptEmbeds = _ops.Repeat(promptEmbeds, numImagesPerPrompt, axis: 0);
            pooledPromptEmbeds = _ops.Repeat(pooledPromptEmbeds, numImagesPerPrompt, axis: 0);
            if (doClassifierFreeGuidance) {
                negativePromptEmbeds = _ops.Repeat(negativePromptEmbeds, numImagesPerPrompt, axis: 0);
                negativePooledPromptEmbeds = _ops.Repeat(negativePooledPromptEmbeds, numImagesPerPrompt, axis: 0);
            }

            _ops.ExecuteCommandBufferAndClear();
            return new Embeddings() {
                PromptEmbeds = promptEmbeds,
                NegativePromptEmbeds = negativePromptEmbeds,
                PooledPromptEmbeds = pooledPromptEmbeds,
                NegativePooledPromptEmbeds = negativePooledPromptEmbeds
            };
        }

        /// <summary>
        /// The added time ids of SDXL: the given sizes and coordinates, then <paramref name="last"/>,
        /// which is the target size or the aesthetic score.
        /// </summary>
        private protected Tensor<float> GetAddTimeIds((int, int) originalSize, (int, int) cropsCoordsTopLeft, params float[] last) {
            float[] ids = new float[] { originalSize.Item1, originalSize.Item2, cropsCoordsTopLeft.Item1, cropsCoordsTopLeft.Item2 }
                .Concatenate(last);
            return _ops.NewTensor(new TensorShape(1, ids.Length), ids);
        }

        protected override IEnumerable<ModelRunner> Models => TextEncoder2 == null ? base.Models : base.Models.Append(TextEncoder2);

        public override void Dispose() {
            base.Dispose();
            if (!SharesModels) {
                TextEncoder2?.Dispose();
            }
        }
    }

    /// <summary>The second text encoder of an SDXL pipeline.</summary>
    internal interface IStableDiffusionXLEncoders {
        CLIPTokenizer Tokenizer2 { get; }
        TextEncoder TextEncoder2 { get; }
    }
}
