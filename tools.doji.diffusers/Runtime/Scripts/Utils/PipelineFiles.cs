using Doji.AI.ModelHub;
using Newtonsoft.Json.Linq;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The files that a pipeline load reads from its repository, for the load prompt of AI Model Hub.
    /// </summary>
    internal static class PipelineFiles {

        /// <summary>
        /// Every file of a pipeline repository, chosen from its <c>model_index.json</c> when no manifest lists the repository.
        /// </summary>
        /// <param name="img2img">Whether the load needs the <c>vae_encoder</c>.</param>
        /// <param name="passedParts">Parts that come from elsewhere, for example <c>transformer</c> from a GGUF file.
        /// Their files do not download.</param>
        public static HubRequest Request(string modelId, bool img2img, params string[] passedParts) {
            return HubRequest.Select(modelId, async preview =>
                Select(preview.Files, await preview.ReadTextAsync("model_index.json"), img2img, passedParts));
        }

        /// <summary>
        /// Applies the rules of the pipeline loaders: the parts of <c>model_index.json</c>, the json and txt files of each
        /// part, and <c>{part}/model.sentis</c>, else <c>{part}/model.onnx</c>
        /// (<see cref="ModelRepository.GetModelPath"/>), else the <c>.safetensors</c> weights of diffusers' own format
        /// (<see cref="ModelRepository.GetSafetensorsPath"/>). The <c>vae_encoder</c> only for img2img and Marigold.
        /// </summary>
        internal static IReadOnlyList<string> Select(IReadOnlyList<string> files, string modelIndex, bool img2img, IReadOnlyCollection<string> passedParts) {
            var index = JObject.Parse(modelIndex);
            img2img |= ((string)index["_class_name"])?.StartsWith("Marigold", StringComparison.Ordinal) == true;
            var all = new HashSet<string>(files, StringComparer.Ordinal);
            var selected = new List<string> { "model_index.json" };
            foreach (var property in index.Properties()) {
                string part = property.Name;
                if (part.StartsWith("_", StringComparison.Ordinal) || !IsComponent(property.Value)
                    || part == "safety_checker" || part == "feature_extractor"
                    || (part == "vae_encoder" && !img2img) || passedParts.Contains(part)) {
                    continue;
                }
                selected.AddRange(files.Where(f => IsSmallFileOf(f, part)));
                // Null for a part without a model, for example a tokenizer or a scheduler.
                string model = new[] { $"{part}/model.sentis", $"{part}/model.onnx" }.FirstOrDefault(all.Contains)
                    ?? ModelRepository.GetSafetensorsPath(part, all.Contains);
                if (model != null) {
                    selected.Add(model);
                }
            }
            return selected;
        }

        private static bool IsComponent(JToken value) => value is JArray { Count: > 0 } a && a[0].Type != JTokenType.Null;

        private static bool IsSmallFileOf(string path, string part) {
            return path.StartsWith(part + "/", StringComparison.Ordinal)
                && path.IndexOf('/', part.Length + 1) < 0
                && (path.EndsWith(".json", StringComparison.Ordinal) || path.EndsWith(".txt", StringComparison.Ordinal));
        }
    }
}
