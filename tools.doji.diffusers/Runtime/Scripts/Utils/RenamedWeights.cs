using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The weights of a file under the tensor names of diffusers, for example the tensors of an original Stability AI
    /// checkpoint (<see cref="StabilityNames"/>). A model builder asks for diffusers names; this gives the tensors of
    /// the file.
    /// </summary>
    internal sealed class RenamedWeights : IWeights {

        private readonly IWeights _weights;
        private readonly Func<string, string> _fileName;
        private readonly ISet<string> _transposed;

        /// <param name="fileName">The name in the file of a diffusers name.</param>
        /// <param name="transposed">Diffusers names whose tensor the file holds transposed, as [in, out]. For example
        /// the <c>text_projection</c> of OpenCLIP, which multiplies as <c>x @ P</c>.</param>
        public RenamedWeights(IWeights weights, Func<string, string> fileName, ISet<string> transposed = null) {
            _weights = weights;
            _fileName = fileName;
            _transposed = transposed ?? new HashSet<string>();
        }

        public bool Has(string name) => _weights.Has(_fileName(name));

        public int[] Shape(string name) {
            int[] shape = _weights.Shape(_fileName(name));
            return _transposed.Contains(name) ? new[] { shape[1], shape[0] } : shape;
        }

        public FunctionalTensor Weight(string name, params int[] shape) {
            if (!_transposed.Contains(name)) {
                return _weights.Weight(_fileName(name), shape);
            }
            var weight = _weights.Weight(_fileName(name)).Transpose(0, 1);
            return shape is { Length: > 0 } ? weight.Reshape(shape) : weight;
        }

        public FunctionalTensor MatMul(FunctionalTensor x, string name) {
            return _transposed.Contains(name) ? F.MatMul(x, _weights.Weight(_fileName(name))) : _weights.MatMul(x, _fileName(name));
        }

        public FunctionalTensor Embedding(string name, FunctionalTensor ids) => _weights.Embedding(_fileName(name), ids);

        public ModelFile Compile() => _weights.Compile();
    }
}
