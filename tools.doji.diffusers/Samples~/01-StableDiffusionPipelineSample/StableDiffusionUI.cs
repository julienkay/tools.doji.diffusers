using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using TMPro;
using UnityEngine;

namespace Doji.AI.Diffusers.Samples.BasicStableDiffusion {

    public class StableDiffusionUI : MonoBehaviour {

        public TMP_Dropdown ModelDropdown;
        public TMP_Text ModelInfo;

        public Model Model = Model.SD_TURBO;
        public string CustomModel = "";
        public int Resolution = 512;
        public int Steps = 20;
        public float GuidanceScale = 7.5f;
        public Texture2D InputImage;

        /// <summary>The last generated image.</summary>
        public Texture Result;
        private Texture2D _result;

        private IImage2ImagePipeline _img2Img;
        private IText2ImagePipeline _txt2Img;

        private const string _negativePrompts = "worst quality, normal quality, low quality, low res, blurry, text, watermark, logo, banner, extra digits, cropped, jpeg artifacts, signature, username, error, sketch ,duplicate, ugly, monochrome, horror, geometry, mutation, disgusting";

        private async void Start() {
            await LoadModelAsync(Model.GetModelId(CustomModel));

            List<TMP_Dropdown.OptionData> options = new List<TMP_Dropdown.OptionData>();
            for (int i = 0; i < Enum.GetNames(typeof(Model)).Length; i++) {
                options.Add(new TMP_Dropdown.OptionData(((Model)i).GetDescription(CustomModel)));
            }
            ModelDropdown.options = options;
            ModelDropdown.onValueChanged.AddListener(OnModelChanged);
            ModelDropdown.value = (int)Model;
        }

        private async void OnModelChanged(int modelIndex) {
            var model = ((Model)modelIndex).GetModelId(CustomModel);
            if (_img2Img?.ModelId != model) {
                await LoadModelAsync(model);
            }
        }

        /// <summary>
        /// Loads a model through AI Model Hub. Models other than SD-Turbo must be listed in the project's
        /// model-hub manifest (Project Settings > Doji > AI > AI Model Hub) and downloaded first.
        /// The text-to-image pipeline shares the models of the image-to-image pipeline.
        /// </summary>
        private async Task LoadModelAsync(string model) {
            DisposePipelines();
            if (ModelInfo != null) {
                ModelInfo.text = $"Loading {model}...";
            }
            try {
                _img2Img = await AutoPipelineForImage2Image.FromPretrainedAsync(model);
                _txt2Img = AutoPipelineForText2Image.FromPipe(_img2Img);
                if (ModelInfo != null) {
                    ModelInfo.text = model;
                }
            } catch (Exception e) {
                Debug.LogException(e);
                if (ModelInfo != null) {
                    ModelInfo.text = $"Could not load {model}. See the Console.";
                }
            }
        }

        public async Task Txt2ImgAsync(string prompt) {
            using var output = await _txt2Img.GenerateAsync(new Text2ImageParameters {
                Prompt = prompt,
                NegativePrompt = _negativePrompts,
                Width = Resolution,
                Height = Resolution,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
            });
            Show(output);
        }

        public async Task Img2ImgAsync(string prompt, float strength) {
            using var output = await _img2Img.GenerateAsync(new Image2ImageParameters {
                Prompt = prompt,
                NegativePrompt = _negativePrompts,
                Image = InputImage,
                NumInferenceSteps = Steps,
                GuidanceScale = GuidanceScale,
                Strength = strength,
            });
            Show(output);
        }

        /// <summary>
        /// Shows the image and saves it with its generation parameters as a PNG file.
        /// </summary>
        private void Show(ImagePipelineOutput output) {
            Destroy(_result);
            _result = output.ToTexture();
            Result = _result;
            output.SaveAsPng($"{DateTime.Now:yyyyMMdd-HHmmss}-{output.Metadata.Parameters.Seed}.png");
        }

        private void DisposePipelines() {
            if (_txt2Img != _img2Img) {
                _txt2Img?.Dispose();
            }
            _img2Img?.Dispose();
            _txt2Img = null;
            _img2Img = null;
        }

        private void OnDestroy() {
            DisposePipelines();
            Destroy(_result);
        }

#if UNITY_EDITOR
        private void OnValidate() {
            if (_img2Img == null)
                return;

            string model = Model.GetModelId(CustomModel);
            if (_img2Img.ModelId != model) {
                ModelDropdown.value = (int)Model;
            }
        }
#endif
    }

    /// <summary>
    /// Enum whose values map to certain known diffusion models
    /// </summary>
    public enum Model { SD_1_5, SD_2_1, SD_XL, SD_TURBO, SD_XL_TURBO, Custom }

    public static class ValidatedModelExtensions {
        public static string GetModelId(this Model model, string customModel) {
            return model switch {
                Model.SD_1_5      => "julienkay/stable-diffusion-v1-5",
                Model.SD_2_1      => "julienkay/stable-diffusion-2-1",
                Model.SD_XL       => "stabilityai/stable-diffusion-xl-base-1.0",
                Model.SD_TURBO    => "julienkay/sd-turbo",
                Model.SD_XL_TURBO => "stabilityai/sdxl-turbo",
                Model.Custom      => customModel,
                _                 => throw new ArgumentException($"Unknown model '{model}'"),
            };
        }
        public static string GetDescription(this Model model, string customModel) {
            return model switch {
                Model.SD_1_5      => "Stable Diffusion 1.5",
                Model.SD_2_1      => "Stable Diffusion 2.1",
                Model.SD_XL       => "Stable Diffusion XL",
                Model.SD_TURBO    => "Stable Diffusion Turbo",
                Model.SD_XL_TURBO => "Stable Diffusion XL Turbo",
                Model.Custom      => customModel,
                _                 => throw new ArgumentException($"Unknown model '{model}'"),
            };
        }
    }
}
