using Doji.AI.Diffusers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System;
using System.IO;
using System.Reflection;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEngine;

/// <summary>
/// Custom Texture Importer Editor that displays generation parameters
/// for pngs that were generated using this package.
/// </summary>
/// <remarks>
/// https://forum.unity.com/threads/how-to-add-custom-editor-to-assetpostprocessor.1161476/
/// </remarks>
[CustomEditor(typeof(TextureImporter))]
public class TextureImporterExtension : Editor {

    AssetImporterEditor _defaultEditor;

    void OnEnable() {
        if (_defaultEditor == null) {
            _defaultEditor = (AssetImporterEditor)AssetImporterEditor.CreateEditor(targets,
                Type.GetType("UnityEditor.TextureImporterInspector, UnityEditor"));
            MethodInfo dynMethod = Type.GetType("UnityEditor.TextureImporterInspector, UnityEditor")
                .GetMethod("InternalSetAssetImporterTargetEditor", BindingFlags.NonPublic | BindingFlags.Instance);
            dynMethod.Invoke(_defaultEditor, new object[] { this });
        }
    }

    void OnDisable() {
        _defaultEditor.OnDisable();
    }

    void OnDestroy() {
        _defaultEditor.OnEnable();
        DestroyImmediate(_defaultEditor);
    }

    public override void OnInspectorGUI() {
        _defaultEditor.OnInspectorGUI();

        GUILayout.Space(20);
        string assetPath = (_defaultEditor.target as TextureImporter).assetPath;

        if (GetMetadata(assetPath, out Metadata m)) {
            GUILayout.Label("Generation Parameters", EditorStyles.boldLabel);
            EditorGUI.indentLevel++;

            ReadOnlyTextField("Comment", m.Comment);
            ReadOnlyTextField("Version", m.PackageVersion);
            ReadOnlyTextField("Model", m.Model);
            ReadOnlyTextField("Pipeline", m.Pipeline);
            ReadOnlyTextField("Scheduler", m.Scheduler);
            if (m.Parameters != null) {
                foreach (JProperty p in JObject.FromObject(m.Parameters).Properties()) {
                    if (p.Value.Type == JTokenType.String) {
                        ReadOnlyTextArea(p.Name, p.Value.ToString());
                    } else {
                        ReadOnlyTextField(p.Name, p.Value.ToString(Formatting.None));
                    }
                }
            }
            EditorGUI.indentLevel--;
        }

        serializedObject.ApplyModifiedProperties();

        // Unfortunately we cant hide the 'ImportedObject' section
        // this just moves it out of view
        //GUILayout.Space(2048);
    }

    private void ReadOnlyTextField(string label, string text) {
        EditorGUILayout.BeginHorizontal();
        EditorGUILayout.LabelField(label, GUILayout.Width(EditorGUIUtility.labelWidth - 4));
        EditorGUILayout.SelectableLabel(text, EditorStyles.textField, GUILayout.Height(EditorGUIUtility.singleLineHeight));
        EditorGUILayout.EndHorizontal();
    }

    private void ReadOnlyTextArea(string label, string text) {
        EditorGUILayout.BeginHorizontal();
        EditorGUILayout.LabelField(label, GUILayout.Width(EditorGUIUtility.labelWidth - 4));

        // Calculate the height required for the text
        GUIStyle style = EditorStyles.textArea;
        float height = style.CalcHeight(new GUIContent(text), EditorGUIUtility.currentViewWidth - EditorGUIUtility.labelWidth);

        EditorGUILayout.SelectableLabel(text, style, GUILayout.Height(height));
        EditorGUILayout.EndHorizontal();
    }

    /// <summary>
    /// Returns generation metadata for PNG images created with this package.
    /// Returns false for other file types or PNGs that do not contain
    /// the expected metadata key.
    /// </summary>
    private bool GetMetadata(string filePath, out Metadata metadata) {
        metadata = null;
        if (!Path.GetExtension(filePath).Equals(".png", StringComparison.OrdinalIgnoreCase)) {
            return false;
        }

        metadata = PngMetadata.Read(filePath);
        if (metadata == null) {
            return false;
        }

        return true;
    }
}