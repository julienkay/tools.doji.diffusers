using System;
using System.IO;
using System.Text;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// Reads and writes the <see cref="Metadata"/> of a PNG file: JSON in a text chunk with the keyword
    /// <c>parameters</c>.
    /// </summary>
    public static class PngMetadata {

        /// <summary>The keyword of the text chunk.</summary>
        public const string Keyword = "parameters";

        private static readonly byte[] Signature = { 137, 80, 78, 71, 13, 10, 26, 10 };

        /// <summary>
        /// The metadata of the PNG file at <paramref name="path"/>, or null if it has none.
        /// </summary>
        public static Metadata Read(string path) {
            return Read(File.ReadAllBytes(path));
        }

        /// <summary>
        /// The metadata of the PNG file <paramref name="png"/>, or null if it has none. Reads <c>iTXt</c> chunks and
        /// the <c>tEXt</c> chunks of older files.
        /// </summary>
        public static Metadata Read(byte[] png) {
            string text = ReadText(png, Keyword);
            if (string.IsNullOrEmpty(text)) {
                return null;
            }
            try {
                return Metadata.Deserialize(text);
            } catch (Newtonsoft.Json.JsonException) {
                return null;
            }
        }

        /// <summary>
        /// <paramref name="png"/> with <paramref name="text"/> in an <c>iTXt</c> chunk (UTF-8) after the header.
        /// </summary>
        public static byte[] AddText(byte[] png, string keyword, string text) {
            CheckSignature(png);
            byte[] keywordBytes = Encoding.ASCII.GetBytes(keyword);
            byte[] textBytes = Encoding.UTF8.GetBytes(text);
            // keyword, 0, compression flag 0, compression method 0, empty language tag + 0, empty translated keyword + 0, text
            var data = new byte[keywordBytes.Length + 5 + textBytes.Length];
            keywordBytes.CopyTo(data, 0);
            textBytes.CopyTo(data, keywordBytes.Length + 5);

            // The header chunk (IHDR) is first: signature, then length 13, type, data, CRC.
            int afterHeader = Signature.Length + 4 + 4 + 13 + 4;
            var result = new byte[png.Length + 12 + data.Length];
            Buffer.BlockCopy(png, 0, result, 0, afterHeader);
            int offset = afterHeader;
            WriteUInt32(result, offset, (uint)data.Length);
            Encoding.ASCII.GetBytes("iTXt").CopyTo(result, offset + 4);
            data.CopyTo(result, offset + 8);
            WriteUInt32(result, offset + 8 + data.Length, Crc32(result, offset + 4, 4 + data.Length));
            Buffer.BlockCopy(png, afterHeader, result, offset + 12 + data.Length, png.Length - afterHeader);
            return result;
        }

        /// <summary>
        /// The text of the first <c>iTXt</c> or <c>tEXt</c> chunk with <paramref name="keyword"/>, or null.
        /// </summary>
        public static string ReadText(byte[] png, string keyword) {
            CheckSignature(png);
            int offset = Signature.Length;
            while (offset + 8 <= png.Length) {
                int length = (int)ReadUInt32(png, offset);
                string type = Encoding.ASCII.GetString(png, offset + 4, 4);
                int start = offset + 8;
                if (type == "IEND" || start + length > png.Length) {
                    break;
                }
                if (type == "tEXt" || type == "iTXt") {
                    int keywordEnd = Array.IndexOf(png, (byte)0, start, length);
                    if (keywordEnd > start && Latin1(png, start, keywordEnd - start) == keyword) {
                        if (type == "tEXt") {
                            return Latin1(png, keywordEnd + 1, start + length - keywordEnd - 1);
                        }
                        return ReadInternationalText(png, keywordEnd + 1, start + length);
                    }
                }
                offset = start + length + 4;
            }
            return null;
        }

        /// <summary>The text of an uncompressed <c>iTXt</c> chunk, from after its keyword to <paramref name="end"/>.</summary>
        private static string ReadInternationalText(byte[] png, int position, int end) {
            bool compressed = png[position] != 0;
            position += 2;
            position = Array.IndexOf(png, (byte)0, position, end - position) + 1; // language tag
            position = Array.IndexOf(png, (byte)0, position, end - position) + 1; // translated keyword
            if (compressed || position <= 0) {
                return null;
            }
            return Encoding.UTF8.GetString(png, position, end - position);
        }

        /// <summary>Latin-1 text, the encoding of <c>tEXt</c> chunks.</summary>
        private static string Latin1(byte[] data, int offset, int count) {
            var chars = new char[count];
            for (int i = 0; i < count; i++) {
                chars[i] = (char)data[offset + i];
            }
            return new string(chars);
        }

        private static void CheckSignature(byte[] png) {
            if (png == null || png.Length < Signature.Length + 25) {
                throw new ArgumentException("The data is not a PNG file.", nameof(png));
            }
            for (int i = 0; i < Signature.Length; i++) {
                if (png[i] != Signature[i]) {
                    throw new ArgumentException("The data is not a PNG file.", nameof(png));
                }
            }
        }

        private static uint ReadUInt32(byte[] data, int offset) {
            return (uint)(data[offset] << 24 | data[offset + 1] << 16 | data[offset + 2] << 8 | data[offset + 3]);
        }

        private static void WriteUInt32(byte[] data, int offset, uint value) {
            data[offset] = (byte)(value >> 24);
            data[offset + 1] = (byte)(value >> 16);
            data[offset + 2] = (byte)(value >> 8);
            data[offset + 3] = (byte)value;
        }

        private static uint[] _crcTable;

        /// <summary>The CRC-32 of a PNG chunk.</summary>
        private static uint Crc32(byte[] data, int offset, int count) {
            if (_crcTable == null) {
                var table = new uint[256];
                for (uint n = 0; n < 256; n++) {
                    uint c = n;
                    for (int k = 0; k < 8; k++) {
                        c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                    }
                    table[n] = c;
                }
                _crcTable = table;
            }
            uint crc = 0xFFFFFFFFu;
            for (int i = offset; i < offset + count; i++) {
                crc = _crcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
            }
            return crc ^ 0xFFFFFFFFu;
        }
    }
}
