using System.Collections.Generic;
using Doji.Safetensors;
using Unity.Collections;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The tensors of a <c>.safetensors</c> file (<see cref="SafetensorsFile"/> of tools.doji.formats.safetensors) as
    /// external weights of a <see cref="FunctionalGraph"/>: each tensor stays in the file until the worker needs it.
    /// F32, F16 and BF16 tensors are supported.
    /// </summary>
    /// <remarks>
    /// As in <see cref="GgufWeights"/> of tools.doji.sentis-utils: F32 tensors stay float32. F16 and BF16 tensors become
    /// float16 on the device. Linear and embedding weights are in the F16 format of <see cref="BlockQuant"/>, whose
    /// layers read the float16 values directly; other tensors are cast to float32 in the graph where a layer reads
    /// them. BF16 values round to the nearest float16.
    /// </remarks>
    internal sealed class SafetensorsWeights : IWeights {

        private readonly ExternalWeights _weights;
        private readonly Source _source;
        private readonly Dictionary<string, FunctionalTensor> _added = new();

        public SafetensorsFile File { get; }

        public SafetensorsWeights(string path, FunctionalGraph graph) {
            File = SafetensorsFile.Open(path);
            _source = new Source(File);
            _weights = new ExternalWeights(graph, _source);
        }

        public bool Has(string name) => File.ContainsTensor(name);

        public int[] Shape(string name) => System.Array.ConvertAll(File.GetTensor(name).Shape, d => checked((int)d));

        /// <summary>The tensor <paramref name="name"/> as float, in its shape or in <paramref name="shape"/>.</summary>
        public FunctionalTensor Weight(string name, params int[] shape) => Add(name, false, shape is { Length: > 0 } ? shape : Shape(name));

        /// <summary><c>x @ Wᵀ</c>. A float32 weight is transposed when it is read, so the graph has no transpose.</summary>
        public FunctionalTensor MatMul(FunctionalTensor x, string name) {
            var (rows, columns) = Matrix(name);
            if (TryPacked(name, out var weight)) {
                return BlockQuant.MatMul(x, weight, BlockQuantFormat.F16, columns, rows);
            }
            return F.MatMul(x, Add(name, true, new[] { columns, rows }));
        }

        public FunctionalTensor Embedding(string name, FunctionalTensor ids) {
            var (rows, columns) = Matrix(name);
            if (TryPacked(name, out var weight)) {
                return BlockQuant.Gather(weight, ids, BlockQuantFormat.F16, columns, rows);
            }
            return Weight(name, rows, columns).IndexSelect(0, ids);
        }

        /// <summary>A weight [out, ...] as the matrix [out, in], for example a 1x1 convolution [out, in, 1, 1].</summary>
        private (int Rows, int Columns) Matrix(string name) {
            var tensor = Get(name);
            if (tensor.Shape.Length < 2) {
                throw new System.ArgumentException($"Tensor {tensor} of {File.Path} is not a matrix.");
            }
            return (checked((int)tensor.Shape[0]), checked((int)(tensor.ElementCount / tensor.Shape[0])));
        }

        public ModelFile Compile() => _weights.Compile();

        private SafetensorsTensorInfo Get(string name) {
            var tensor = File.GetTensor(name);
            if (!SafetensorsConvert.IsSupported(tensor.Dtype)) {
                throw new System.NotSupportedException($"Tensor {tensor} of {File.Path} is {tensor.DtypeName}, which is not supported.");
            }
            return tensor;
        }

        /// <summary>A float16 matrix in the F16 format of BlockQuant: its float16 values, row-major.</summary>
        private bool TryPacked(string name, out FunctionalTensor weight) {
            weight = null;
            var tensor = Get(name);
            if (tensor.Dtype == SafetensorsDtype.F32) {
                return false;
            }
            var (rows, columns) = Matrix(name);
            if (!BlockQuant.Fits(BlockQuantFormat.F16, columns)) {
                return false;
            }
            string key = name + "|F16";
            if (!_added.TryGetValue(key, out weight)) {
                _source.Specs[key] = new Spec { Tensor = tensor, Output = SafetensorsOutput.Float16 };
                weight = _weights.Add(key, DataType.Int, BlockQuant.PackedShape(BlockQuantFormat.F16, columns, rows));
                _added[key] = weight;
            }
            return true;
        }

        private FunctionalTensor Add(string name, bool transpose, int[] shape) {
            var tensor = Get(name);
            var output = tensor.Dtype == SafetensorsDtype.F32 ? SafetensorsOutput.Float32 : SafetensorsOutput.Float16;
            string key = $"{name}{(transpose ? "|T" : "")}|{string.Join(",", shape)}";
            if (_added.TryGetValue(key, out var added)) {
                return added;
            }
            _source.Specs[key] = new Spec { Tensor = tensor, Output = output, Transpose = transpose };
            var weight = _weights.Add(key, output == SafetensorsOutput.Float32 ? DataType.Float : DataType.Short, new TensorShape(shape));
            // One cast for all the layers that read the weight.
            added = output == SafetensorsOutput.Float32 ? weight : weight.Type(DataType.Float);
            _added[key] = added;
            return added;
        }

        private sealed class Spec {
            public SafetensorsTensorInfo Tensor;
            public SafetensorsOutput Output;
            public bool Transpose;
        }

        private sealed class Source : IWeightSource {

            private readonly SafetensorsFile _file;
            public readonly Dictionary<string, Spec> Specs = new();

            public Source(SafetensorsFile file) => _file = file;

            public void Read(string key, NativeArray<byte> destination) {
                var spec = Specs[key];
                _file.ReadTensor(spec.Tensor, spec.Output, spec.Transpose, destination);
            }
        }
    }
}
