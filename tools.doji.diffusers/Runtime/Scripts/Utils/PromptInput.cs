using Doji.AI.Transformers;
using Newtonsoft.Json;
using System;
using System.Collections.Generic;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The prompt of a run: one text, or a batch of texts with one image each, like the <c>str</c> or
    /// <c>List[str]</c> prompt of diffusers. A <c>string</c>, a <c>List&lt;string&gt;</c> and a <c>string[]</c>
    /// convert to it implicitly.
    /// </summary>
    /// <remarks>
    /// A single prompt allocates nothing. A batch keeps a reference to the list, so the same list can be filled
    /// again for the next run. Do not change the list while a run reads it.
    /// </remarks>
    [JsonConverter(typeof(PromptInputConverter))]
    public readonly struct PromptInput : IEquatable<PromptInput> {

        private readonly string _text;
        private readonly IReadOnlyList<string> _texts;

        /// <summary>One prompt.</summary>
        public PromptInput(string text) {
            _text = text ?? throw new ArgumentNullException(nameof(text));
            _texts = null;
        }

        /// <summary>A batch of prompts: the run makes images for each of them.</summary>
        public PromptInput(IReadOnlyList<string> texts) {
            _text = null;
            _texts = texts ?? throw new ArgumentNullException(nameof(texts));
        }

        /// <summary>The number of prompts. 0 means no prompt: the default of the pipeline.</summary>
        public int Count => _texts?.Count ?? (_text != null ? 1 : 0);

        /// <summary>Whether this is a batch, which gives an image per prompt even with one prompt.</summary>
        internal bool IsBatch => _texts != null;

        /// <summary>Whether this holds no prompt.</summary>
        public bool IsEmpty => Count == 0;

        /// <summary>Prompt <paramref name="index"/>.</summary>
        public string this[int index] {
            get {
                if (_texts != null) {
                    return _texts[index];
                }
                if (_text == null || index != 0) {
                    throw new ArgumentOutOfRangeException(nameof(index), $"The prompt input has {Count} prompts.");
                }
                return _text;
            }
        }

        public static implicit operator PromptInput(string text) => text == null ? default : new PromptInput(text);

        public static implicit operator PromptInput(string[] texts) => texts == null ? default : new PromptInput(texts);

        public static implicit operator PromptInput(List<string> texts) => texts == null ? default : new PromptInput(texts);

        /// <summary>A copy that does not change when the list of the caller changes.</summary>
        internal PromptInput Snapshot() {
            if (_texts == null) {
                return this;
            }
            var copy = new string[_texts.Count];
            for (int i = 0; i < copy.Length; i++) {
                copy[i] = _texts[i];
            }
            return new PromptInput(copy);
        }

        /// <summary>The prompts as the tokenizers take them, or null without a prompt.</summary>
        internal Input ToInput() {
            if (_texts == null) {
                return _text == null ? null : new SingleInput(_text);
            }
            var list = new List<string>(_texts.Count);
            for (int i = 0; i < _texts.Count; i++) {
                list.Add(_texts[i]);
            }
            return new BatchInput(list);
        }

        public bool Equals(PromptInput other) {
            if (Count != other.Count) {
                return false;
            }
            for (int i = 0; i < Count; i++) {
                if (this[i] != other[i]) {
                    return false;
                }
            }
            return true;
        }

        public override bool Equals(object obj) => obj is PromptInput other && Equals(other);

        public override int GetHashCode() => Count == 0 ? 0 : HashCode.Combine(Count, this[0]);

        public static bool operator ==(PromptInput a, PromptInput b) => a.Equals(b);

        public static bool operator !=(PromptInput a, PromptInput b) => !a.Equals(b);

        /// <summary>The prompt, or the prompts separated by line breaks.</summary>
        public override string ToString() => _texts == null ? _text ?? "" : string.Join("\n", _texts);
    }

    /// <summary>
    /// A prompt in JSON as diffusers has it: a string, or an array of strings for a batch. Also reads the
    /// <c>{"Type", "Value"}</c> objects that metadata of version 0.3 has.
    /// </summary>
    internal sealed class PromptInputConverter : JsonConverter<PromptInput> {

        public override void WriteJson(JsonWriter writer, PromptInput value, JsonSerializer serializer) {
            if (value.IsEmpty) {
                writer.WriteNull();
                return;
            }
            if (!value.IsBatch) {
                writer.WriteValue(value[0]);
                return;
            }
            writer.WriteStartArray();
            for (int i = 0; i < value.Count; i++) {
                writer.WriteValue(value[i]);
            }
            writer.WriteEndArray();
        }

        public override PromptInput ReadJson(JsonReader reader, Type objectType, PromptInput existingValue, bool hasExistingValue, JsonSerializer serializer) {
            switch (reader.TokenType) {
                case JsonToken.Null:
                    return default;
                case JsonToken.String:
                    return new PromptInput((string)reader.Value);
                case JsonToken.StartArray:
                    return new PromptInput(serializer.Deserialize<List<string>>(reader));
                default:
                    return new InputConverter().ReadJson(reader, typeof(Input), null, serializer) switch {
                        SingleInput single => new PromptInput(single.Text),
                        BatchInput batch => new PromptInput((List<string>)batch),
                        _ => throw new JsonSerializationException("A prompt is a string or an array of strings."),
                    };
            }
        }
    }
}
