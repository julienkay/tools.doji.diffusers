using Doji.Safetensors;
using Unity.Collections;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The tensors of a <c>.safetensors</c> file (<see cref="SafetensorsFile"/> of tools.doji.formats.safetensors) as
    /// external weights of a <see cref="FunctionalGraph"/>: each tensor stays in the file until the worker needs it,
    /// and becomes float32. F32, F16 and BF16 tensors are supported.
    /// </summary>
    internal sealed class SafetensorsWeights {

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
            var tensor = File.GetTensor(name);
            if (!SafetensorsConvert.IsSupported(tensor.Dtype)) {
                throw new System.NotSupportedException($"Tensor {tensor} of {File.Path} is {tensor.DtypeName}, which is not supported.");
            }
            return _weights.Add(name, DataType.Float, new TensorShape(shape is { Length: > 0 } ? shape : Shape(name)));
        }

        public ModelFile Compile() => _weights.Compile();

        private sealed class Source : IWeightSource {

            private readonly SafetensorsFile _file;

            public Source(SafetensorsFile file) => _file = file;

            public void Read(string key, NativeArray<byte> destination) => _file.ReadTensorAsFloat32(_file.GetTensor(key), destination);
        }
    }
}
