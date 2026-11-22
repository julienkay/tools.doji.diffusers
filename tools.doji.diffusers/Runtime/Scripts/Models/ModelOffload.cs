namespace Doji.AI.Diffusers {

    /// <summary>
    /// Keeps one model of a pipeline on the GPU at a time, like diffusers' model CPU offload. A model that runs
    /// frees the GPU memory of the model that ran before it. The weights of every model stay in RAM.
    /// </summary>
    internal class ModelOffload {

        private ModelRunner _onGpu;

        public void MoveToGpu(ModelRunner model) {
            if (_onGpu != model) {
                _onGpu?.MoveToCpu();
            }
            _onGpu = model;
        }
    }
}
