using Newtonsoft.Json.Linq;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The byte-level BPE tokenizer of Qwen2 and Qwen3 (transformers' <c>Qwen2TokenizerFast</c>), read from the
    /// <c>tokenizer.json</c> of the Hugging Face tokenizers library. It splits out the added tokens, applies NFC,
    /// splits with the pre-tokenizer regex, maps the bytes to unicode and merges by rank.
    /// </summary>
    public class Qwen2Tokenizer {

        /// <summary>
        /// The id that pads a sequence to its maximum length.
        /// </summary>
        public int PadTokenId { get; }

        /// <summary>
        /// Whether padding goes before the tokens (<c>padding_side</c> "left") instead of after them.
        /// </summary>
        public bool PadLeft { get; }

        private readonly Dictionary<string, int> _vocab;
        private readonly Dictionary<(string, string), int> _mergeRanks;
        private readonly Dictionary<string, int> _addedTokens;
        private readonly Regex _addedTokenPattern;
        private readonly Regex _pattern;
        private readonly Dictionary<string, int[]> _cache = new();
        private static readonly char[] ByteToChar = BytesToUnicode();

        /// <param name="tokenizerJson">The content of <c>tokenizer.json</c>.</param>
        /// <param name="tokenizerConfigJson">The content of <c>tokenizer_config.json</c>, for the pad token and the padding side.</param>
        public Qwen2Tokenizer(string tokenizerJson, string tokenizerConfigJson) {
            JObject tokenizer = JObject.Parse(tokenizerJson);
            JObject model = (JObject)tokenizer["model"];
            if ((string)model["type"] != "BPE") {
                throw new ArgumentException($"Expected a BPE tokenizer, got '{model["type"]}'.");
            }
            _vocab = model["vocab"].ToObject<Dictionary<string, int>>();

            // tokenizers writes a merge as "a b" or, since 0.20, as ["a", "b"].
            JArray merges = (JArray)model["merges"];
            _mergeRanks = new Dictionary<(string, string), int>(merges.Count);
            for (int i = 0; i < merges.Count; i++) {
                (string, string) pair;
                if (merges[i] is JArray parts) {
                    pair = ((string)parts[0], (string)parts[1]);
                } else {
                    string merge = (string)merges[i];
                    int space = merge.IndexOf(' ');
                    pair = (merge[..space], merge[(space + 1)..]);
                }
                _mergeRanks.TryAdd(pair, i);
            }

            _addedTokens = tokenizer["added_tokens"].ToDictionary(t => (string)t["content"], t => (int)t["id"]);
            string alternatives = string.Join("|", _addedTokens.Keys.OrderByDescending(t => t.Length).Select(Regex.Escape));
            _addedTokenPattern = new Regex($"({alternatives})", RegexOptions.Compiled);

            string split = tokenizer.SelectTokens("$..pretokenizers[?(@.type == 'Split')].pattern.Regex").FirstOrDefault()?.ToString()
                ?? tokenizer.SelectToken("pre_tokenizer.pattern.Regex")?.ToString()
                ?? throw new ArgumentException("The tokenizer has no Split pre-tokenizer.");
            _pattern = new Regex(split, RegexOptions.Compiled);

            JObject config = JObject.Parse(tokenizerConfigJson);
            JToken pad = config["pad_token"];
            string padToken = pad is JObject padObject ? (string)padObject["content"] : (string)pad;
            PadTokenId = padToken != null && _addedTokens.TryGetValue(padToken, out int padId) ? padId
                : throw new ArgumentException($"The tokenizer has no pad token '{padToken}'.");
            PadLeft = (string)config["padding_side"] == "left";
        }

        /// <summary>
        /// Encodes <paramref name="text"/> into token ids, without padding or truncation.
        /// </summary>
        public int[] Encode(string text) {
            var ids = new List<int>();
            foreach (string segment in _addedTokenPattern.Split(text)) {
                if (segment.Length == 0) {
                    continue;
                }
                if (_addedTokens.TryGetValue(segment, out int id)) {
                    ids.Add(id);
                    continue;
                }
                foreach (Match word in _pattern.Matches(segment.Normalize(NormalizationForm.FormC))) {
                    ids.AddRange(EncodeWord(word.Value));
                }
            }
            return ids.ToArray();
        }

        /// <summary>
        /// Encodes <paramref name="text"/> to exactly <paramref name="maxLength"/> ids, truncated at the end and
        /// padded on the padding side, as <c>padding="max_length", truncation=True</c> does.
        /// </summary>
        /// <returns>The ids and the attention mask: 1 for a token, 0 for padding.</returns>
        public (int[] inputIds, int[] attentionMask) Encode(string text, int maxLength) {
            int[] tokens = Encode(text);
            int length = Math.Min(tokens.Length, maxLength);
            int offset = PadLeft ? maxLength - length : 0;
            int[] ids = Enumerable.Repeat(PadTokenId, maxLength).ToArray();
            int[] mask = new int[maxLength];
            for (int i = 0; i < length; i++) {
                ids[offset + i] = tokens[i];
                mask[offset + i] = 1;
            }
            return (ids, mask);
        }

        /// <summary>
        /// The ids of one pre-tokenized word: its UTF-8 bytes mapped to unicode, then merged by rank.
        /// </summary>
        private int[] EncodeWord(string word) {
            if (_cache.TryGetValue(word, out int[] cached)) {
                return cached;
            }
            byte[] bytes = Encoding.UTF8.GetBytes(word);
            var symbols = new List<string>(bytes.Length);
            foreach (byte b in bytes) {
                symbols.Add(ByteToChar[b].ToString());
            }

            while (symbols.Count > 1) {
                int best = -1, bestRank = int.MaxValue;
                for (int i = 0; i < symbols.Count - 1; i++) {
                    if (_mergeRanks.TryGetValue((symbols[i], symbols[i + 1]), out int rank) && rank < bestRank) {
                        best = i;
                        bestRank = rank;
                    }
                }
                if (best < 0) {
                    break;
                }
                // Merge every occurrence of the best pair, left to right, as the reference BPE does.
                string first = symbols[best], second = symbols[best + 1];
                var merged = new List<string>(symbols.Count);
                for (int i = 0; i < symbols.Count; i++) {
                    if (i < symbols.Count - 1 && symbols[i] == first && symbols[i + 1] == second) {
                        merged.Add(first + second);
                        i++;
                    } else {
                        merged.Add(symbols[i]);
                    }
                }
                symbols = merged;
            }

            int[] ids = symbols.Select(s => _vocab[s]).ToArray();
            _cache[word] = ids;
            return ids;
        }

        /// <summary>
        /// GPT-2's map from bytes to printable unicode characters, which keeps whitespace and control bytes out of the vocabulary.
        /// </summary>
        private static char[] BytesToUnicode() {
            var map = new char[256];
            int n = 0;
            for (int b = 0; b < 256; b++) {
                bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
                map[b] = printable ? (char)b : (char)(256 + n++);
            }
            return map;
        }
    }
}
