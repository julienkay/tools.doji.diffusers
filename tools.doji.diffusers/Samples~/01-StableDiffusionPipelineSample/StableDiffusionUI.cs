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

        public RenderTexture Result;
        private StableDiffusion _stableDiffusion;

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
            if (_stableDiffusion?.ModelId != model) {
                await LoadModelAsync(model);
            }
        }

        /// <summary>
        /// Loads a model through AI Model Hub. Models other than SD-Turbo must be listed in the project's
        /// model-hub manifest (Project Settings > Doji > AI > AI Model Hub) and downloaded first.
        /// </summary>
        private async Task LoadModelAsync(string model) {
            _stableDiffusion?.Dispose();
            _stableDiffusion = null;
            if (ModelInfo != null) {
                ModelInfo.text = $"Loading {model}...";
            }
            try {
                _stableDiffusion = await StableDiffusion.FromPretrainedAsync(model);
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

        public void Txt2Img(string prompt) {
            Result = _stableDiffusion.Result;
            Metadata m = _stableDiffusion.Imagine(prompt, Resolution, Resolution, Steps, GuidanceScale, _negativePrompts);
            PNGUtils.SaveToDisk(Result, ".", m);
        }

        public async Task Txt2ImgAsync(string prompt) {
            Result = _stableDiffusion.Result;
            Metadata m = await _stableDiffusion.ImagineAsync(prompt, Resolution, Resolution, Steps, GuidanceScale, _negativePrompts);
            PNGUtils.SaveToDisk(Result, ".", m);
        }

        public void Img2Img(string prompt, float strength) {
            Result = _stableDiffusion.Result;
            Metadata m = _stableDiffusion.Imagine(prompt, InputImage, Steps, GuidanceScale, _negativePrompts, strength: strength);
            PNGUtils.SaveToDisk(Result, ".", m);
        }

        private void OnDestroy() {
            _stableDiffusion?.Dispose();
        }

#if UNITY_EDITOR
        private void OnValidate() {
            if (_stableDiffusion == null)
                return;

            string model = Model.GetModelId(CustomModel);
            if (_stableDiffusion.ModelId != model) {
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
