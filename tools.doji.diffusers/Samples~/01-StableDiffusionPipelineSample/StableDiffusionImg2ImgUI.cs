using System;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Doji.AI.Diffusers.Samples.BasicStableDiffusion {

    public class StableDiffusionImg2ImgUI : MonoBehaviour {

        public StableDiffusionUI UI { get; private set; }

        public TMP_InputField PromptField;
        public Button GenerateButton;
        public Texture2D Input;
        public RawImage InputImage;
        public RawImage ResultImage;

        public float Strength = 0.8f;

        private void Awake() {
            UI = GetComponentInParent<StableDiffusionUI>();
            GenerateButton.onClick.AddListener(OnGenerateClicked);
            InputImage.texture = Input;
            UI.InputImage = Input;
        }

        private async void OnGenerateClicked() {
            GenerateButton.interactable = false;
            try {
                await UI.Img2ImgAsync(PromptField.text, Strength);
                ResultImage.texture = UI.Result;
            } catch (Exception e) {
                Debug.LogException(e);
            } finally {
                GenerateButton.interactable = true;
            }
        }

#if UNITY_EDITOR
        private void OnValidate() {
            if (InputImage.texture != InputImage) {
                InputImage.texture = Input;
                if (UI != null) {
                    UI.InputImage = Input;
                }
            }
        }
#endif
    }
}