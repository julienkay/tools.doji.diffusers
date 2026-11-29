using Doji.Safetensors;
using Unity.Collections;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The tensors of a <c>.safetensors</c> file (<see cref="SafetensorsFile"/> of tools.doji.formats.safetensors) as
    /// external weights of a <see cref="FunctionalGraph"/>: each tensor stays in the file until the worker needs it,
    /// and becomes float32. F32, F16 and BF16 tensors are supported.
    /// </summary>
    internal sealed class SafetensorsWeights : IWeights {

        private const string Transposed = "|T";

        private readonly ExternalWeights _weights;

        public SafetensorsFile File { get; }

        public SafetensorsWeights(string path, FunctionalGraph graph) {
            File = SafetensorsFile.Open(path);
            _weights = new ExternalWeights(graph, new Source(File));
        }

        public bool Has(string name) => File.ContainsTensor(name);

        public int[] Shape(string name) => System.Array.ConvertAll(File.GetTensor(name).Shape, d => checked((int)d));

        /// <summary>The tensor <paramref name="name"/> as float32, in its shape or in <paramref name="shape"/>.</summary>
        public FunctionalTensor Weight(string name, params int[] shape) {
            Check(name);
            return _weights.Add(name, DataType.Float, new TensorShape(shape is { Length: > 0 } ? shape : Shape(name)));
        }

        /// <summary><c>x @ Wᵀ</c>. The weight is transposed when it is read, so the graph has no transpose.</summary>
        public FunctionalTensor MatMul(FunctionalTensor x, string name) {
            Check(name);
            int[] shape = Shape(name);
            return F.MatMul(x, _weights.Add(name + Transposed, DataType.Float, new TensorShape(shape[1], shape[0])));
        }

        public FunctionalTensor Embedding(string name, FunctionalTensor ids) => Weight(name).IndexSelect(0, ids);

        public ModelFile Compile() => _weights.Compile();

        private void Check(string name) {
            var tensor = File.GetTensor(name);
            if (!SafetensorsConvert.IsSupported(tensor.Dtype)) {
                throw new System.NotSupportedException($"Tensor {tensor} of {File.Path} is {tensor.DtypeName}, which is not supported.");
            }
        }

        private sealed class Source : IWeightSource {

            private readonly SafetensorsFile _file;

            public Source(SafetensorsFile file) => _file = file;

            public void Read(string key, NativeArray<byte> destination) {
                bool transpose = key.EndsWith(Transposed, System.StringComparison.Ordinal);
                string name = transpose ? key.Substring(0, key.Length - Transposed.Length) : key;
                _file.ReadTensorAsFloat32(_file.GetTensor(name), destination, transpose);
            }
        }
    }
}
