using Doji.AI.Transformers;
using NUnit.Framework;
using System.Collections.Generic;
using System.Linq;
using static Doji.AI.Diffusers.DiffusionPipeline;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Tests the CLIP tokenizer of the tiny SD pipeline (hf-internal-testing/tiny-random-clip vocabulary,
    /// bos 0, eos and pad 1). The expected values come from transformers' CLIPTokenizer.
    /// </summary>
    public class CLIPTokenizerTest {

        private static ClipTokenizer GetTokenizer() {
            return PretrainedFiles.Complete(LoadTokenizerAsync(PretrainedFiles.Open(TinyModels.SD)));
        }

        /// <summary>
        /// Tests clip encoding without any padding and truncation.
        /// </summary>
        [Test]
        public void TestCLIPEncodeSimple() {
            ClipTokenizer tokenizer = GetTokenizer();
            var inputIds = tokenizer.Encode(TinyModels.Prompt).InputIds;
            var expected = new List<int>() { 0, 197, 81, 568, 676, 80, 209, 197, 84, 546, 453, 367, 201, 70, 922, 197, 67, 413, 72, 374, 1 };
            CollectionAssert.AreEqual(expected, inputIds);
        }

        [Test]
        public void TestCLIPTokenize() {
            ClipTokenizer tokenizer = GetTokenizer();
            List<string> tokens = tokenizer.Tokenize(TinyModels.Prompt);
            var expected = new List<string>() {
                "a</w>", "p", "ain", "ting</w>", "o", "f</w>", "a</w>", "s", "qu", "ir", "re", "l</w>",
                "e", "ating</w>", "a</w>", "b", "ur", "g", "er</w>"
            };
            CollectionAssert.AreEqual(expected, tokens);
        }

        /// <summary>
        /// Tests clip encoding of an empty input with the padding and truncation of the Stable Diffusion pipelines.
        /// </summary>
        [Test]
        public void TestCLIPEncodeEmpty() {
            ClipTokenizer tokenizer = GetTokenizer();
            var inputIds = tokenizer.Encode(
                "",
                padding: Padding.MaxLength,
                maxLength: tokenizer.ModelMaxLength,
                truncation: Truncation.LongestFirst
            ).InputIds;
            var expected = new[] { 0 }.Concat(Enumerable.Repeat(1, 76)).ToList();
            CollectionAssert.AreEqual(expected, inputIds);
        }
    }
}
