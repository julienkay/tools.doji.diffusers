using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System;
using System.Reflection;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// What made an output: the model, the pipeline, the scheduler, the package version and the parameters of the run,
    /// with the defaults of the pipeline and the seed filled in. <see cref="ImagePipelineOutput.SaveAsPng"/> writes it
    /// into the PNG file, and <see cref="PngMetadata.Read(string)"/> reads it back.
    /// </summary>
    [JsonObject(ItemNullValueHandling = NullValueHandling.Ignore)]
    public class Metadata {

        /// <summary>The version of this package, from its assembly.</summary>
        public static readonly string CurrentPackageVersion =
            typeof(Metadata).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;

        [JsonProperty("comment")]
        public string Comment { get; set; } = "This image was generated using https://github.com/julienkay/tools.doji.diffusers";

        [JsonProperty("package_version")]
        public string PackageVersion { get; set; } = CurrentPackageVersion;

        /// <summary>The repo id of the model, for example <c>julienkay/sd-turbo</c>.</summary>
        [JsonProperty("model")]
        public string Model { get; set; }

        /// <summary>The class name of the pipeline, for example <c>StableDiffusionPipeline</c>.</summary>
        [JsonProperty("pipeline")]
        public string Pipeline { get; set; }

        /// <summary>The class name of the scheduler, for example <c>EulerDiscreteScheduler</c>.</summary>
        [JsonProperty("scheduler")]
        public string Scheduler { get; set; }

        /// <summary>The parameters of the run, of the parameters class of <see cref="Pipeline"/>.</summary>
        [JsonProperty("parameters")]
        public PipelineParameters Parameters { get; set; }

        public string Serialize() {
            return JsonConvert.SerializeObject(this);
        }

        /// <summary>
        /// Reads metadata from JSON. The parameters get the parameters class of the pipeline, or
        /// <see cref="Text2ImageParameters"/> for a pipeline this package does not know.
        /// </summary>
        public static Metadata Deserialize(string data) {
            JObject json = JObject.Parse(data);
            JToken parameters = json["parameters"];
            json.Remove("parameters");
            Metadata metadata = json.ToObject<Metadata>();
            if (parameters != null && parameters.Type == JTokenType.Object) {
                metadata.Parameters = (PipelineParameters)parameters.ToObject(ParametersType(metadata.Pipeline));
            }
            return metadata;
        }

        /// <summary>
        /// The parameters class of the pipeline class <paramref name="pipeline"/>.
        /// </summary>
        internal static Type ParametersType(string pipeline) {
            Type type = pipeline == null ? null : typeof(Metadata).Assembly.GetType($"{typeof(Metadata).Namespace}.{pipeline}");
            for (; type != null; type = type.BaseType) {
                if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(DiffusionPipeline<,>)) {
                    return type.GetGenericArguments()[0];
                }
            }
            return typeof(Text2ImageParameters);
        }
    }
}
