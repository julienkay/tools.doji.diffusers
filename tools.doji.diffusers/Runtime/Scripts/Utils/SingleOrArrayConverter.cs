using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Reads a config value that diffusers allows as a single value or as one value per block,
    /// for example <c>"transformer_layers_per_block": 1</c> or <c>[1, 2]</c>.
    /// A single value becomes an array with one element.
    /// </summary>
    public class SingleOrArrayConverter<T> : JsonConverter<T[]> {

        public override T[] ReadJson(JsonReader reader, Type objectType, T[] existingValue, bool hasExistingValue, JsonSerializer serializer) {
            JToken token = JToken.Load(reader);
            return token.Type switch {
                JTokenType.Null => null,
                JTokenType.Array => token.ToObject<T[]>(serializer),
                _ => new[] { token.ToObject<T>(serializer) },
            };
        }

        public override void WriteJson(JsonWriter writer, T[] value, JsonSerializer serializer) {
            if (value != null && value.Length == 1) {
                serializer.Serialize(writer, value[0]);
            } else {
                serializer.Serialize(writer, value);
            }
        }
    }
}
