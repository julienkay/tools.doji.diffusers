using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using Newtonsoft.Json.Linq;
using Unity.Collections;
using Unity.InferenceEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The weights of a <c>.safetensors</c> file as external weights of a <see cref="FunctionalGraph"/>: each tensor
    /// stays in the file until the worker needs it, and becomes float32. F32, F16 and BF16 tensors are supported.
    /// </summary>
    internal sealed class SafetensorsWeights {

        private sealed class Info {
            public string DataType;
            public int[] Shape;
            public long Offset, Length;
        }

        private readonly Dictionary<string, Info> _tensors = new();
        private readonly ExternalWeights _weights;
        private readonly Source _source;

        public string Path { get; }

        public SafetensorsWeights(string path, FunctionalGraph graph) {
            Path = path;
            using (var stream = File.OpenRead(path)) {
                var lengthBytes = new byte[8];
                ReadFully(stream, lengthBytes);
                long headerLength = BitConverter.ToInt64(lengthBytes, 0);
                var header = new byte[checked((int)headerLength)];
                ReadFully(stream, header);
                long dataStart = 8 + headerLength;
                foreach (var (name, value) in JObject.Parse(Encoding.UTF8.GetString(header))) {
                    if (name == "__metadata__") {
                        continue;
                    }
                    var offsets = (JArray)value["data_offsets"];
                    long begin = (long)offsets[0], end = (long)offsets[1];
                    _tensors[name] = new Info {
                        DataType = (string)value["dtype"],
                        Shape = ((JArray)value["shape"]).ToObject<int[]>(),
                        Offset = dataStart + begin,
                        Length = end - begin,
                    };
                }
            }
            _source = new Source(path, _tensors);
            _weights = new ExternalWeights(graph, _source);
        }

        public bool Has(string name) => _tensors.ContainsKey(name);

        public int[] Shape(string name) => Get(name).Shape;

        /// <summary>The tensor <paramref name="name"/> as float32, in its shape or in <paramref name="shape"/>.</summary>
        public FunctionalTensor Weight(string name, params int[] shape) {
            var info = Get(name);
            if (info.DataType is not ("F32" or "F16" or "BF16")) {
                throw new NotSupportedException($"Tensor {name} of {Path} is {info.DataType}, which is not supported.");
            }
            return _weights.Add(name, DataType.Float, new TensorShape(shape is { Length: > 0 } ? shape : info.Shape));
        }

        public ModelFile Compile() => _weights.Compile();

        private static void ReadFully(Stream stream, byte[] buffer) {
            int read = 0;
            while (read < buffer.Length) {
                int n = stream.Read(buffer, read, buffer.Length - read);
                if (n == 0) {
                    throw new EndOfStreamException();
                }
                read += n;
            }
        }

        private Info Get(string name) => _tensors.TryGetValue(name, out var info) ? info
            : throw new KeyNotFoundException($"{Path} has no tensor {name}.");

        private sealed class Source : IWeightSource {

            private readonly string _path;
            private readonly Dictionary<string, Info> _tensors;

            public Source(string path, Dictionary<string, Info> tensors) => (_path, _tensors) = (path, tensors);

            public void Read(string key, NativeArray<byte> destination) {
                var info = _tensors[key];
                var bytes = new byte[checked((int)info.Length)];
                using (var stream = File.OpenRead(_path)) {
                    stream.Seek(info.Offset, SeekOrigin.Begin);
                    ReadFully(stream, bytes);
                }
                if (info.DataType == "F32") {
                    NativeArray<byte>.Copy(bytes, destination, bytes.Length);
                    return;
                }
                var values = new float[bytes.Length / 2];
                for (int i = 0; i < values.Length; i++) {
                    ushort bits = BitConverter.ToUInt16(bytes, 2 * i);
                    values[i] = info.DataType == "BF16" ? BitConverter.Int32BitsToSingle(bits << 16) : UnityEngine.Mathf.HalfToFloat(bits);
                }
                destination.Reinterpret<float>(1).CopyFrom(values);
            }
        }
    }
}
