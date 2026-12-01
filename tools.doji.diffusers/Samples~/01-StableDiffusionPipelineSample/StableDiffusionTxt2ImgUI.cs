using System;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Doji.AI.Diffusers.Samples.BasicStableDiffusion {

    public class StableDiffusionTxt2ImgUI : MonoBehaviour {

        public StableDiffusionUI UI { get; private set; }

        public TMP_InputField PromptField;
        public Button GenerateButton;
        public RawImage ResultImage;

        private void Awake() {
            UI = GetComponentInParent<StableDiffusionUI>();
            GenerateButton.onClick.AddListener(OnGenerateClicked);
        }

        private async void OnGenerateClicked() {
            GenerateButton.interactable = false;
            try {
                await UI.Txt2ImgAsync(PromptField.text);
                ResultImage.texture = UI.Result;
            } catch (Exception e) {
                Debug.LogException(e);
            } finally {
                GenerateButton.interactable = true;
            }
        }
    }
}