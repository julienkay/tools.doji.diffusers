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
        /// Loads a model and its optional config file through AI Model Hub.
        /// </summary>
        internal static async Task<C> FromPretrainedAsync<C>(ModelRepository files, string modelPath, string configPath, BackendType backend) where C : IModel<T> {
            Config config = await files.ReadOptionalJsonAsync<Config>(configPath);
            Model model = await files.LoadModelAsync(modelPath);
            return FromConfig<C>(config, model, backend);
        }
    }
}
