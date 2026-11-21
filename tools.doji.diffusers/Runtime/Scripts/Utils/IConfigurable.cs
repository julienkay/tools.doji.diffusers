using System;
using System.Threading.Tasks;
using UnityEngine;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// All configuration parameters are stored under <see cref="IConfigurable{T}.Config"/>.
    /// Also provides a FromPretrained method for loading classes that inherit from <see cref="IConfigurable{T}"/>.
    /// </summary>
    public interface IConfigurable<T> where T : Config {

        public T Config { get; }

        private static C FromConfig<C>(Config config, BackendType backend) where C : IConfigurable<T> {
            Type type = Type.GetType("Doji.AI.Diffusers." + config.ClassName) ?? throw new Exception($"Unknown class type in config: {config.ClassName}");
            try {
                return (C)Activator.CreateInstance(type, config, backend);
            } catch (Exception e) {
                Debug.LogError($"{e.GetType().Name} when trying to create class of type '{type.Name}'");
                throw;
            }
        }

        /// <summary>
        /// Loads a config file through AI Model Hub and creates the class it names.
        /// </summary>
        internal static async Task<C> FromPretrainedAsync<C>(ModelRepository files, string configPath, BackendType backend) where C : IConfigurable<T> {
            var config = await files.ReadJsonAsync<Config>(configPath)
                ?? throw new Exception($"Config file '{configPath}' of '{files.ModelId}' for '{typeof(T).Name}' is empty.");
            return FromConfig<C>(config, backend);
        }
    }
}
