using NUnit.Framework;
using System;
using System.IO;
using System.Linq;
using System.Text;
using Unity.InferenceEngine;
using Unity.Mathematics;

namespace Doji.AI.Diffusers.Editor.Tests {

    /// <summary>
    /// Verifies <see cref="SafetensorsWeights"/> gives the values of F32, F16 and BF16 tensors: F16 and BF16 tensors
    /// load as float16, linear and embedding weights in the F16 format of BlockQuant.
    /// </summary>
    public class SafetensorsWeightsTest {

        private static float Value(int i) => i * 0.25f - 1f;

        private string _path;

        [SetUp]
        public void WriteFile() {
            _path = Path.Combine(Path.GetTempPath(), $"safetensors_weights_{Guid.NewGuid():N}.safetensors");
            // Each tensor is [3, 4] of Value(i), exact in every type.
            var tensors = new (string Name, string Dtype, byte[] Data)[] {
                ("f32", "F32", Enumerable.Range(0, 12).SelectMany(i => BitConverter.GetBytes(Value(i))).ToArray()),
                ("f16", "F16", Enumerable.Range(0, 12).SelectMany(i => BitConverter.GetBytes((ushort)math.f32tof16(Value(i)))).ToArray()),
                ("bf16", "BF16", Enumerable.Range(0, 12).SelectMany(i => BitConverter.GetBytes((ushort)(math.asuint(Value(i)) >> 16))).ToArray()),
            };
            var header = new StringBuilder("{");
            long offset = 0;
            foreach (var (name, dtype, data) in tensors) {
                header.Append($"\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[3,4],\"data_offsets\":[{offset},{offset + data.Length}]}},");
                offset += data.Length;
            }
            header.Length--;
            header.Append('}');
            using var stream = File.Create(_path);
            byte[] json = Encoding.UTF8.GetBytes(header.ToString());
            stream.Write(BitConverter.GetBytes((ulong)json.Length));
            stream.Write(json);
            foreach (var (_, _, data) in tensors) {
                stream.Write(data);
            }
        }

        [TearDown]
        public void DeleteFile() => File.Delete(_path);

        [TestCase("f32")]
        [TestCase("f16")]
        [TestCase("bf16")]
        public void Weights_GiveTheValues(string name) {
            var graph = new FunctionalGraph();
            var w = new SafetensorsWeights(_path, graph);
            var x = graph.AddInput<float>(new TensorShape(1, 4), "x");
            var ids = graph.AddInput<int>(new TensorShape(2), "ids");
            graph.AddOutput(w.Weight(name), "weight");
            graph.AddOutput(w.MatMul(x, name), "matmul");
            graph.AddOutput(w.Embedding(name, ids), "embedding");
            using var file = w.Compile();
            using var worker = file.CreateWorker(BackendType.CPU);
            using var input = new Tensor<float>(new TensorShape(1, 4), new[] { 1f, 2f, 3f, 4f });
            using var rows = new Tensor<int>(new TensorShape(2), new[] { 2, 0 });
            worker.SetInput("x", input);
            worker.SetInput("ids", rows);
            worker.Schedule();

            float[] weight = Enumerable.Range(0, 12).Select(Value).ToArray();
            float[] matmul = Enumerable.Range(0, 3).Select(r => Enumerable.Range(0, 4).Sum(c => (c + 1) * weight[r * 4 + c])).ToArray();
            float[] embedding = weight.Skip(8).Take(4).Concat(weight.Take(4)).ToArray();
            Assert.That((worker.PeekOutput("weight") as Tensor<float>).DownloadToArray(), Is.EqualTo(weight));
            Assert.That((worker.PeekOutput("matmul") as Tensor<float>).DownloadToArray(), Is.EqualTo(matmul).Within(1e-5f));
            Assert.That((worker.PeekOutput("embedding") as Tensor<float>).DownloadToArray(), Is.EqualTo(embedding));
        }
    }
}
