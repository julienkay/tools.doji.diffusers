using NUnit.Framework;

namespace Doji.AI.Diffusers.Editor.Tests {

    public class IConfigurableTest {

        /// <summary>
        /// Loads a scheduler from its config file through AI Model Hub.
        /// </summary>
        [Test]
        public void SchedulerFromPretrained() {
            var files = PretrainedFiles.Open(TinyModels.SD);
            using Scheduler scheduler = PretrainedFiles.Complete(Scheduler.FromPretrainedAsync(files, Unity.InferenceEngine.BackendType.CPU));
            Assert.That(scheduler, Is.Not.Null);
        }
    }
}