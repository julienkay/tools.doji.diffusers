using System.Collections.Generic;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Keeps one model of a pipeline on the GPU at a time, like diffusers' model CPU offload. A model that runs
    /// frees the GPU memory of the models that ran before it, except its partner (see <see cref="KeepTogether"/>).
    /// </summary>
    internal class ModelOffload {

        private readonly List<ModelRunner> _onGpu = new();
        private readonly Dictionary<ModelRunner, ModelRunner> _partners = new();

        /// <summary>
        /// Keeps two models that take turns at each step on the GPU together, as diffusers does with the UNet and the
        /// ControlNet: the hook of the ControlNet does not offload the UNet. Otherwise each step would move both.
        /// </summary>
        public void KeepTogether(ModelRunner a, ModelRunner b) {
            _partners[a] = b;
            _partners[b] = a;
        }

        public void MoveToGpu(ModelRunner model) {
            _partners.TryGetValue(model, out ModelRunner partner);
            for (int i = _onGpu.Count - 1; i >= 0; i--) {
                ModelRunner other = _onGpu[i];
                if (other != model && other != partner) {
                    other.MoveToCpu();
                    _onGpu.RemoveAt(i);
                }
            }
            if (!_onGpu.Contains(model)) {
                _onGpu.Add(model);
            }
        }
    }
}
