using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Diffusers {

    public interface IModel<T> : IConfigurable<T> where T : Config {

        /// <param name="model">The <see cref="Model"/> or <see cref="ModelFile"/>.</param>
        private static C FromConfig<C>(Config config, object model, BackendType backend) where C : IModel<T> {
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
        /// that changes its model. On the Web, where a bundled model is not a file, it loads the whole model.
        /// The model is <c>{part}/model.sentis</c> when the repository has one, else <c>{part}/model.onnx</c>.
        /// </summary>
        internal static async Task<C> FromPretrainedAsync<C>(ModelRepository files, string part, BackendType backend, bool inMemory = false) where C : IModel<T> {
            Config config = await files.ReadOptionalJsonAsync<Config>($"{part}/config.json");
            string repoPath = files.Has($"{part}/model.sentis") ? $"{part}/model.sentis" : $"{part}/model.onnx";
            if (inMemory || UnityEngine.Application.platform == UnityEngine.RuntimePlatform.WebGLPlayer) {
                return FromConfig<C>(config, await files.LoadModelAsync(repoPath), backend);
            }
            ModelFile file = await files.OpenModelAsync(repoPath);
            try {
                return FromConfig<C>(config, file, backend);
            } catch {
                file.Dispose();
                throw;
            }
        }
    }
}
