using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Diffusers {

    public interface IModel<T> : IConfigurable<T> where T : Config {

        private static C FromConfig<C>(Config config, Model model, BackendType backend) where C : IModel<T> {
            Type type = typeof(C);
            try {
                return (C)Activator.CreateInstance(type, model, config, backend);
            } catch (Exception e) {
                Debug.LogError($"{e.GetType().Name} when trying to create class of type '{type.Name}'");
                throw;
            }
        }

        /// <summary>
        /// Loads the model of a pipeline part, for example <c>unet</c>, and its optional config file through AI Model Hub.
        /// Its weights stay in its file until a worker needs them, unless <paramref name="inMemory"/> is set for a part
        /// that changes its model.
        /// </summary>
        internal static async Task<C> FromPretrainedAsync<C>(ModelRepository files, string part, BackendType backend, bool inMemory = false) where C : IModel<T> {
            Config config = await files.ReadOptionalJsonAsync<Config>($"{part}/config.json");
            string repoPath = $"{part}/model.onnx";
            Model model = inMemory ? await files.LoadModelAsync(repoPath) : await files.LoadModelFromFileAsync(repoPath);
            return FromConfig<C>(config, model, backend);
        }
    }
}
