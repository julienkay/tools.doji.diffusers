using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// The colour math of rdflow: sRGB and OKLab, the model space of the pixels, the shading ramps of a palette, and the
    /// palette that rdflow extracts from the model's own guess (rdflow's flow.py, palette.py and ramps.py).
    /// </summary>
    internal static class RDFlowPalette {

        /// <summary>OKLab a and b (about ±0.3 for sRGB) times this are about ±1 in the model space.</summary>
        private const float AbScale = 3f;
        /// <summary>The palette slots of rdflow.</summary>
        public const int MaxColours = 256;
        private static readonly int[] Buckets = { 32, 64, 128, 256 };

        // ramps.py
        private const double NeutralChroma = 0.035;
        private static readonly double HueGap = 28 * Math.PI / 180;
        private static readonly double HueSpan = 75 * Math.PI / 180;
        private const int MaxRamps = 15;
        // palette.py
        private const double AchromaticChroma = 0.04;
        private const int HueFamilies = 12;

        /// <summary>rdflow's ColourEmbed.oklab, in float as torch computes it.</summary>
        public static Vector3 Oklab(Color32 c) {
            static float Linear(byte v) {
                float x = v / 255f;
                return x <= 0.04045f ? x / 12.92f : MathF.Pow((x + 0.055f) / 1.055f, 2.4f);
            }
            float r = Linear(c.r), g = Linear(c.g), b = Linear(c.b);
            float l = MathF.Pow(MathF.Max(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 0f), 1f / 3f);
            float m = MathF.Pow(MathF.Max(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 0f), 1f / 3f);
            float s = MathF.Pow(MathF.Max(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 0f), 1f / 3f);
            return new Vector3(
                0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
                1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
                0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s);
        }

        /// <summary>palette.py's srgb_to_oklab, in double, rounded to float.</summary>
        private static Vector3 OklabDouble(Color32 c) {
            static double Linear(byte v) {
                double x = v / 255.0;
                return x <= 0.04045 ? x / 12.92 : Math.Pow((x + 0.055) / 1.055, 2.4);
            }
            double r = Linear(c.r), g = Linear(c.g), b = Linear(c.b);
            double l = Math.Cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
            double m = Math.Cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
            double s = Math.Cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
            return new Vector3(
                (float)(0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s),
                (float)(1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s),
                (float)(0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s));
        }

        /// <summary>flow.py's oklab_to_srgb: OKLab to sRGB, clamped and rounded half to even, in float.</summary>
        public static Color32 ToSrgb(float L, float a, float b) {
            float l = Cube(L + 0.3963377774f * a + 0.2158037573f * b);
            float m = Cube(L - 0.1055613458f * a - 0.0638541728f * b);
            float s = Cube(L - 0.0894841775f * a - 1.2914855480f * b);
            static float Cube(float x) => x * x * x;
            static byte Encode(float x) {
                x = Math.Clamp(x, 0f, 1f);
                x = x <= 0.0031308f ? x * 12.92f : 1.055f * MathF.Pow(MathF.Max(x, 1e-12f), 1f / 2.4f) - 0.055f;
                return (byte)MathF.Round(x * 255f, MidpointRounding.ToEven);
            }
            return new Color32(
                Encode(4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s),
                Encode(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s),
                Encode(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s),
                255);
        }

        /// <summary>
        /// The input of rdflow's ColourEmbed MLP for a colour: its OKLab, then sin and cos of each OKLab value at the
        /// frequencies 2^k π, k &lt; <paramref name="freqs"/>, value by value. 3 + 6 freqs floats.
        /// </summary>
        public static void Features(Color32 colour, int freqs, float[] destination, int offset) {
            Vector3 lab = Oklab(colour);
            destination[offset] = lab.x;
            destination[offset + 1] = lab.y;
            destination[offset + 2] = lab.z;
            for (int c = 0; c < 3; c++) {
                for (int k = 0; k < freqs; k++) {
                    float angle = lab[c] * ((1 << k) * MathF.PI);
                    destination[offset + 3 + c * freqs + k] = MathF.Sin(angle);
                    destination[offset + 3 + 3 * freqs + c * freqs + k] = MathF.Cos(angle);
                }
            }
        }

        /// <summary>flow.py's palette_model_space for one colour: (2 L - 1, 3 a, 3 b, 1).</summary>
        public static void ModelSpace(Color32 colour, float[] destination, int offset) {
            Vector3 lab = Oklab(colour);
            destination[offset] = 2 * lab.x - 1;
            destination[offset + 1] = lab.y * AbScale;
            destination[offset + 2] = lab.z * AbScale;
            destination[offset + 3] = 1f;
        }

        /// <summary>
        /// flow.py's bucket_palette: the smallest of 32, 64, 128 and 256 slots that holds <paramref name="count"/> colours.
        /// </summary>
        public static int Bucket(int count) => Buckets.FirstOrDefault(b => b >= count) is int b && b > 0 ? b : MaxColours;

        /// <summary>
        /// ramps.py's ramps: the shading ramp of each colour (0 for greys; chromatic colours grouped by hue) and its
        /// level on the ramp, 0 to 1 from dark to light.
        /// </summary>
        public static (int[] ramp, float[] level) Ramps(IReadOnlyList<Color32> palette) {
            int n = palette.Count;
            var ramp = new int[n];
            var level = Enumerable.Repeat(0.5f, n).ToArray();
            var lab = palette.Select(OklabDouble).ToArray();
            var chroma = lab.Select(c => (double)MathF.Sqrt(c.y * c.y + c.z * c.z)).ToArray();
            var hue = lab.Select(c => Mod(Math.Atan2(c.z, c.y), 2 * Math.PI)).ToArray();
            var groups = new List<List<int>>();
            var chromatic = Enumerable.Range(0, n).Where(i => chroma[i] >= NeutralChroma).ToArray();
            if (chromatic.Length > 0) {
                var order = chromatic.OrderBy(i => hue[i]).ToList();
                var h = order.Select(i => hue[i]).ToArray();
                int widest = 0;
                double widestGap = double.NegativeInfinity;
                for (int i = 0; i < h.Length; i++) {
                    double gap = (i + 1 < h.Length ? h[i + 1] : h[0] + 2 * Math.PI) - h[i];
                    if (gap > widestGap) {
                        (widest, widestGap) = (i, gap);
                    }
                }
                int start = (widest + 1) % order.Count;  // cut the circle at its widest gap
                order = order.Skip(start).Concat(order.Take(start)).ToList();
                var u = Unwrap(order.Select(i => hue[i]).ToArray());
                var current = new List<int> { order[0] };
                for (int i = 1; i < order.Count; i++) {
                    if (u[i] - u[i - 1] > HueGap) {
                        groups.Add(current);
                        current = new List<int>();
                    }
                    current.Add(order[i]);
                }
                groups.Add(current);
                var split = new List<List<int>>();
                foreach (var group in groups) {
                    var g = group;
                    while (g.Count > 2) {
                        var hg = Unwrap(g.Select(i => hue[i]).ToArray());
                        if (hg[^1] - hg[0] <= HueSpan) {
                            break;
                        }
                        int k = 0;
                        for (int i = 1; i < hg.Length - 1; i++) {
                            if (hg[i + 1] - hg[i] > hg[k + 1] - hg[k]) {
                                k = i;
                            }
                        }
                        split.Add(g.Take(k + 1).ToList());
                        g = g.Skip(k + 1).ToList();
                    }
                    split.Add(g);
                }
                groups = split;
            }
            var all = new List<(int id, List<int> members)> { (0, Enumerable.Range(0, n).Where(i => chroma[i] < NeutralChroma).ToList()) };
            all.AddRange(groups.Select((g, i) => (Math.Min(i + 1, MaxRamps), g)));
            foreach (var (id, members) in all) {
                if (members.Count == 0) {
                    continue;
                }
                foreach (int i in members) {
                    ramp[i] = id;
                }
                if (members.Count > 1) {
                    var byLightness = members.OrderBy(i => lab[i].x).ToList();
                    for (int rank = 0; rank < byLightness.Count; rank++) {
                        level[byLightness[rank]] = (float)rank / (members.Count - 1);
                    }
                }
            }
            return (ramp, level);
        }

        /// <summary>
        /// palette.py's ramp_order: the colours by hue family (0 for greys), then by lightness, then by r, g and b.
        /// </summary>
        public static Color32[] RampOrder(IEnumerable<Color32> colours) {
            return colours.Select(c => (c, lab: OklabDouble(c))).OrderBy(x => Family(x.lab)).ThenBy(x => x.lab.x)
                .ThenBy(x => x.c.r).ThenBy(x => x.c.g).ThenBy(x => x.c.b).Select(x => x.c).ToArray();
            static int Family(Vector3 lab) {
                double chroma = Math.Sqrt((double)lab.y * lab.y + (double)lab.z * lab.z);
                double degrees = Mod(Math.Atan2(lab.z, lab.y) * 180 / Math.PI, 360);
                return chroma < AchromaticChroma ? 0 : 1 + Math.Min((int)Math.Floor(degrees / (360.0 / HueFamilies)), HueFamilies - 1);
            }
        }

        /// <summary>
        /// flow.py's extract_palette: the palette of one image from the model's continuous guess (n n 4 values in the
        /// model space, from <paramref name="offset"/>). Bins the OKLab of the opaque pixels, keeps the most common bin
        /// means that are not within <paramref name="merge"/> of one already kept, refines them with a few k-means
        /// passes, and returns the distinct sRGB colours, sorted.
        /// </summary>
        public static Color32[] Extract(float[] x, int offset, int pixels, int maxColours = 64, double merge = 0.05,
            double binSize = 0.015, int iterations = 4) {
            var points = new List<double[]>();
            for (int p = 0; p < pixels; p++) {
                int i = offset + 4 * p;
                if (x[i + 3] > 0) {
                    points.Add(new[] { (double)((x[i] + 1f) / 2f), (double)(x[i + 1] / AbScale), (double)(x[i + 2] / AbScale) });
                }
            }
            if (points.Count == 0) {
                return Array.Empty<Color32>();
            }
            // np.unique over the bin keys: sorted, with the sum and the count of each bin.
            var bins = new SortedDictionary<(long, long, long), (double[] sum, int count)>();
            foreach (var pt in points) {
                var key = (Bin(pt[0]), Bin(pt[1]), Bin(pt[2]));
                if (!bins.TryGetValue(key, out var bin)) {
                    bin = (new double[3], 0);
                }
                for (int c = 0; c < 3; c++) {
                    bin.sum[c] += pt[c];
                }
                bins[key] = (bin.sum, bin.count + 1);
            }
            long Bin(double v) => (long)Math.Round(v / binSize, MidpointRounding.ToEven);
            // The most common bins first; equal counts in the order of their keys (a stable sort).
            var centres = new List<double[]>();
            foreach (var (sum, count) in bins.Values.OrderByDescending(b => b.count)) {
                var mean = sum.Select(s => s / count).ToArray();
                if (centres.Count == 0 || centres.Min(c => Distance(c, mean)) > merge) {
                    centres.Add(mean);
                    if (centres.Count >= maxColours) {
                        break;
                    }
                }
            }
            for (int iteration = 0; iteration < iterations; iteration++) {
                var sums = centres.Select(_ => new double[3]).ToArray();
                var counts = new int[centres.Count];
                foreach (var pt in points) {
                    int nearest = 0;
                    double best = double.PositiveInfinity;
                    for (int k = 0; k < centres.Count; k++) {
                        double d = 0;
                        for (int c = 0; c < 3; c++) {
                            d += (pt[c] - centres[k][c]) * (pt[c] - centres[k][c]);
                        }
                        if (d < best) {
                            (best, nearest) = (d, k);
                        }
                    }
                    counts[nearest]++;
                    for (int c = 0; c < 3; c++) {
                        sums[nearest][c] += pt[c];
                    }
                }
                centres = Enumerable.Range(0, centres.Count).Where(k => counts[k] > 0)
                    .Select(k => sums[k].Select(s => s / counts[k]).ToArray()).ToList();
            }
            return centres.Select(c => ToSrgb((float)c[0], (float)c[1], (float)c[2]))
                .Distinct().OrderBy(c => c.r).ThenBy(c => c.g).ThenBy(c => c.b).ToArray();
        }

        private static double Distance(double[] a, double[] b) {
            double d = 0;
            for (int c = 0; c < 3; c++) {
                d += (a[c] - b[c]) * (a[c] - b[c]);
            }
            return Math.Sqrt(d);
        }

        private static double Mod(double x, double m) => ((x % m) + m) % m;

        /// <summary>np.unwrap: removes the jumps of more than π between neighbours.</summary>
        private static double[] Unwrap(double[] p) {
            var result = new double[p.Length];
            double correction = 0;
            for (int i = 0; i < p.Length; i++) {
                if (i > 0) {
                    double d = p[i] - p[i - 1];
                    double wrapped = Mod(d + Math.PI, 2 * Math.PI) - Math.PI;
                    if (wrapped == -Math.PI && d > 0) {
                        wrapped = Math.PI;
                    }
                    if (Math.Abs(d) >= Math.PI) {
                        correction += wrapped - d;
                    }
                }
                result[i] = p[i] + correction;
            }
            return result;
        }
    }
}
