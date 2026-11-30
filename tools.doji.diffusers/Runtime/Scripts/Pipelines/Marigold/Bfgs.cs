using System;

namespace Doji.AI.Diffusers {

    /// <summary>
    /// <c>scipy.optimize.minimize(fun, x0, method="BFGS", tol=gtol, options={"maxiter": maxIter})</c> without a
    /// gradient function: BFGS with 2-point finite differences and the line search of MINPACK-2 (<c>dcsrch</c>), as
    /// scipy 1.18 implements them. Marigold's ensembling uses it.
    /// </summary>
    /// <remarks>
    /// When the MINPACK line search fails, scipy tries a second line search (<c>line_search_wolfe2</c>) before it
    /// stops. This port stops at once, with the parameters it has.
    /// </remarks>
    internal static class Bfgs {

        /// <summary>The absolute step of scipy's finite differences, <c>sqrt(np.finfo(float).eps)</c>.</summary>
        private static readonly double Epsilon = Math.Sqrt(Math.Pow(2, -52));

        public static double[] Minimize(Func<double[], double> function, double[] x0, double gtol, int maxIter) {
            // Like scipy's ScalarFunction, reuse the value at the last point.
            double[] lastX = null;
            double lastF = 0.0;
            double fun(double[] x) {
                if (lastX == null || !System.Linq.Enumerable.SequenceEqual(lastX, x)) {
                    lastF = function(x);
                    lastX = (double[])x.Clone();
                }
                return lastF;
            }

            int n = x0.Length;
            double[] xk = (double[])x0.Clone();
            double oldFval = fun(xk);
            double[] gfk = Gradient(fun, xk, oldFval);
            var hk = new double[n, n];
            for (int i = 0; i < n; i++) {
                hk[i, i] = 1.0;
            }
            double oldOldFval = oldFval + Norm2(gfk) / 2;
            double gnorm = NormInf(gfk);
            int k = 0;
            while (gnorm > gtol && k < maxIter) {
                double[] pk = new double[n];
                for (int i = 0; i < n; i++) {
                    double sum = 0.0;
                    for (int j = 0; j < n; j++) {
                        sum += hk[i, j] * gfk[j];
                    }
                    pk[i] = -sum;
                }

                var search = LineSearchWolfe1(fun, xk, pk, gfk, oldFval, oldOldFval);
                if (search == null) {
                    break;
                }
                var (alpha, fval, phi0, gfkp1) = search.Value;
                oldOldFval = phi0;
                oldFval = fval;

                double[] sk = new double[n];
                double[] yk = new double[n];
                for (int i = 0; i < n; i++) {
                    sk[i] = alpha * pk[i];
                    xk[i] += sk[i];
                    yk[i] = gfkp1[i] - gfk[i];
                }
                gfk = gfkp1;
                k++;
                gnorm = NormInf(gfk);
                if (gnorm <= gtol) {
                    break;
                }
                if (alpha * Norm2(pk) <= 0.0) {
                    break;
                }
                if (!double.IsFinite(oldFval)) {
                    break;
                }

                double rhokInv = Dot(yk, sk);
                double rhok = rhokInv == 0.0 ? 1000.0 : 1.0 / rhokInv;
                // Hk = A1 Hk A2 + rhok sk sk^T with A1 = I - rhok sk yk^T and A2 = I - rhok yk sk^T.
                var a1 = new double[n, n];
                var a2 = new double[n, n];
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        double id = i == j ? 1.0 : 0.0;
                        a1[i, j] = id - sk[i] * yk[j] * rhok;
                        a2[i, j] = id - yk[i] * sk[j] * rhok;
                    }
                }
                var hk2 = MatMul(a1, MatMul(hk, a2));
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        hk2[i, j] += rhok * sk[i] * sk[j];
                    }
                }
                hk = hk2;
            }
            return xk;
        }

        /// <summary>scipy's 2-point finite differences with absolute step <see cref="Epsilon"/>.</summary>
        private static double[] Gradient(Func<double[], double> fun, double[] x0, double f0) {
            var grad = new double[x0.Length];
            var x1 = (double[])x0.Clone();
            for (int i = 0; i < x0.Length; i++) {
                double h = Epsilon;
                if ((x0[i] + h) - x0[i] == 0.0) {
                    double sign = x0[i] >= 0 ? 1.0 : -1.0;
                    h = Epsilon * sign * Math.Max(1.0, Math.Abs(x0[i]));
                }
                x1[i] = x0[i] + h;
                double df = fun(x1) - f0;
                x1[i] = x0[i];
                grad[i] = df / ((x0[i] + h) - x0[i]);
            }
            return grad;
        }

        /// <summary>
        /// <c>line_search_wolfe1</c> with BFGS' arguments (c1 1e-4, c2 0.9, amin 1e-100, amax 1e100, xtol 1e-14).
        /// Null when it fails.
        /// </summary>
        private static (double alpha, double fval, double phi0, double[] grad)? LineSearchWolfe1(
            Func<double[], double> fun, double[] xk, double[] pk, double[] gfk, double phi0, double oldPhi0)
        {
            double[] gval = gfk;
            double[] At(double s) {
                var x = new double[xk.Length];
                for (int i = 0; i < x.Length; i++) {
                    x[i] = xk[i] + s * pk[i];
                }
                return x;
            }
            double Phi(double s) => fun(At(s));
            double DerPhi(double s) {
                double[] x = At(s);
                gval = Gradient(fun, x, fun(x));
                return Dot(gval, pk);
            }

            double derphi0 = Dot(gfk, pk);
            double alpha1 = 1.0;
            if (derphi0 != 0.0) {
                alpha1 = Math.Min(1.0, 1.01 * 2 * (phi0 - oldPhi0) / derphi0);
                if (alpha1 < 0) {
                    alpha1 = 1.0;
                }
            }

            var search = new Dcsrch(ftol: 1e-4, gtol: 0.9, xtol: 1e-14, stpmin: 1e-100, stpmax: 1e100);
            double phi1 = phi0, derphi1 = derphi0;
            string task = "START";
            for (int i = 0; i < 100; i++) {
                double stp;
                (stp, task) = search.Iterate(alpha1, phi1, derphi1, task);
                if (!double.IsFinite(stp)) {
                    return null;
                }
                if (task != "FG") {
                    if (task == "CONVERGENCE") {
                        return (stp, phi1, phi0, gval);
                    }
                    return null;
                }
                alpha1 = stp;
                phi1 = Phi(stp);
                derphi1 = DerPhi(stp);
            }
            return null;
        }

        /// <summary>MINPACK-2's <c>dcsrch</c> (More and Thuente), as scipy ports it.</summary>
        private sealed class Dcsrch {

            private readonly double _ftol, _gtol, _xtol, _stpmin, _stpmax;
            private bool _brackt;
            private int _stage;
            private double _ginit, _gtest, _gx, _gy, _finit, _fx, _fy, _stx, _sty, _stmin, _stmax, _width, _width1;

            public Dcsrch(double ftol, double gtol, double xtol, double stpmin, double stpmax) {
                _ftol = ftol; _gtol = gtol; _xtol = xtol; _stpmin = stpmin; _stpmax = stpmax;
            }

            public (double stp, string task) Iterate(double stp, double f, double g, string task) {
                const double p5 = 0.5, p66 = 0.66, xtrapl = 1.1, xtrapu = 4.0;
                if (task == "START") {
                    if (stp < _stpmin || stp > _stpmax || g >= 0) {
                        return (stp, "ERROR");
                    }
                    _brackt = false;
                    _stage = 1;
                    _finit = f;
                    _ginit = g;
                    _gtest = _ftol * _ginit;
                    _width = _stpmax - _stpmin;
                    _width1 = _width / p5;
                    _stx = 0.0; _fx = _finit; _gx = _ginit;
                    _sty = 0.0; _fy = _finit; _gy = _ginit;
                    _stmin = 0;
                    _stmax = stp + xtrapu * stp;
                    return (stp, "FG");
                }

                double ftest = _finit + stp * _gtest;
                if (_stage == 1 && f <= ftest && g >= 0) {
                    _stage = 2;
                }
                string warn = null;
                if (_brackt && (stp <= _stmin || stp >= _stmax)) warn = "WARNING";
                if (_brackt && _stmax - _stmin <= _xtol * _stmax) warn = "WARNING";
                if (stp == _stpmax && f <= ftest && g <= _gtest) warn = "WARNING";
                if (stp == _stpmin && (f > ftest || g >= _gtest)) warn = "WARNING";
                if (f <= ftest && Math.Abs(g) <= _gtol * -_ginit) warn = "CONVERGENCE";
                if (warn != null) {
                    return (stp, warn);
                }

                if (_stage == 1 && f <= _fx && f > ftest) {
                    double fm = f - stp * _gtest;
                    double fxm = _fx - _stx * _gtest;
                    double fym = _fy - _sty * _gtest;
                    double gm = g - _gtest;
                    double gxm = _gx - _gtest;
                    double gym = _gy - _gtest;
                    Dcstep(ref _stx, ref fxm, ref gxm, ref _sty, ref fym, ref gym, ref stp, fm, gm, ref _brackt, _stmin, _stmax);
                    _fx = fxm + _stx * _gtest;
                    _fy = fym + _sty * _gtest;
                    _gx = gxm + _gtest;
                    _gy = gym + _gtest;
                } else {
                    Dcstep(ref _stx, ref _fx, ref _gx, ref _sty, ref _fy, ref _gy, ref stp, f, g, ref _brackt, _stmin, _stmax);
                }

                if (_brackt) {
                    if (Math.Abs(_sty - _stx) >= p66 * _width1) {
                        stp = _stx + p5 * (_sty - _stx);
                    }
                    _width1 = _width;
                    _width = Math.Abs(_sty - _stx);
                    _stmin = Math.Min(_stx, _sty);
                    _stmax = Math.Max(_stx, _sty);
                } else {
                    _stmin = stp + xtrapl * (stp - _stx);
                    _stmax = stp + xtrapu * (stp - _stx);
                }
                stp = Math.Clamp(stp, _stpmin, _stpmax);
                if (_brackt && (stp <= _stmin || stp >= _stmax) || _brackt && _stmax - _stmin <= _xtol * _stmax) {
                    stp = _stx;
                }
                return (stp, "FG");
            }

            private static void Dcstep(ref double stx, ref double fx, ref double dx, ref double sty, ref double fy, ref double dy,
                ref double stp, double fp, double dp, ref bool brackt, double stpmin, double stpmax)
            {
                double sgnd = Math.Sign(dp) * Math.Sign(dx);
                double stpf;
                if (fp > fx) {
                    double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
                    double s = Max3(Math.Abs(theta), Math.Abs(dx), Math.Abs(dp));
                    double gamma = s * Math.Sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
                    if (stp < stx) gamma = -gamma;
                    double p = (gamma - dx) + theta;
                    double q = ((gamma - dx) + gamma) + dp;
                    double r = p / q;
                    double stpc = stx + r * (stp - stx);
                    double stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
                    stpf = Math.Abs(stpc - stx) <= Math.Abs(stpq - stx) ? stpc : stpc + (stpq - stpc) / 2.0;
                    brackt = true;
                } else if (sgnd < 0.0) {
                    double theta = 3 * (fx - fp) / (stp - stx) + dx + dp;
                    double s = Max3(Math.Abs(theta), Math.Abs(dx), Math.Abs(dp));
                    double gamma = s * Math.Sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
                    if (stp > stx) gamma = -gamma;
                    double p = (gamma - dp) + theta;
                    double q = ((gamma - dp) + gamma) + dx;
                    double r = p / q;
                    double stpc = stp + r * (stx - stp);
                    double stpq = stp + (dp / (dp - dx)) * (stx - stp);
                    stpf = Math.Abs(stpc - stp) > Math.Abs(stpq - stp) ? stpc : stpq;
                    brackt = true;
                } else if (Math.Abs(dp) < Math.Abs(dx)) {
                    double theta = 3 * (fx - fp) / (stp - stx) + dx + dp;
                    double s = Max3(Math.Abs(theta), Math.Abs(dx), Math.Abs(dp));
                    double gamma = s * Math.Sqrt(Math.Max(0, (theta / s) * (theta / s) - (dx / s) * (dp / s)));
                    if (stp > stx) gamma = -gamma;
                    double p = (gamma - dp) + theta;
                    double q = (gamma + (dx - dp)) + gamma;
                    double r = p / q;
                    double stpc;
                    if (r < 0 && gamma != 0) {
                        stpc = stp + r * (stx - stp);
                    } else if (stp > stx) {
                        stpc = stpmax;
                    } else {
                        stpc = stpmin;
                    }
                    double stpq = stp + (dp / (dp - dx)) * (stx - stp);
                    if (brackt) {
                        stpf = Math.Abs(stpc - stp) < Math.Abs(stpq - stp) ? stpc : stpq;
                        stpf = stp > stx ? Math.Min(stp + 0.66 * (sty - stp), stpf) : Math.Max(stp + 0.66 * (sty - stp), stpf);
                    } else {
                        stpf = Math.Abs(stpc - stp) > Math.Abs(stpq - stp) ? stpc : stpq;
                        stpf = Math.Clamp(stpf, stpmin, stpmax);
                    }
                } else {
                    if (brackt) {
                        double theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
                        double s = Max3(Math.Abs(theta), Math.Abs(dy), Math.Abs(dp));
                        double gamma = s * Math.Sqrt((theta / s) * (theta / s) - (dy / s) * (dp / s));
                        if (stp > sty) gamma = -gamma;
                        double p = (gamma - dp) + theta;
                        double q = ((gamma - dp) + gamma) + dy;
                        double r = p / q;
                        stpf = stp + r * (sty - stp);
                    } else if (stp > stx) {
                        stpf = stpmax;
                    } else {
                        stpf = stpmin;
                    }
                }

                if (fp > fx) {
                    sty = stp; fy = fp; dy = dp;
                } else {
                    if (sgnd < 0) {
                        sty = stx; fy = fx; dy = dx;
                    }
                    stx = stp; fx = fp; dx = dp;
                }
                stp = stpf;
            }

            private static double Max3(double a, double b, double c) => Math.Max(a, Math.Max(b, c));
        }

        private static double Dot(double[] a, double[] b) {
            double sum = 0.0;
            for (int i = 0; i < a.Length; i++) {
                sum += a[i] * b[i];
            }
            return sum;
        }

        private static double Norm2(double[] a) => Math.Sqrt(Dot(a, a));

        private static double NormInf(double[] a) {
            double max = 0.0;
            foreach (double v in a) {
                max = Math.Max(max, Math.Abs(v));
            }
            return max;
        }

        private static double[,] MatMul(double[,] a, double[,] b) {
            int n = a.GetLength(0);
            var c = new double[n, n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    double sum = 0.0;
                    for (int k = 0; k < n; k++) {
                        sum += a[i, k] * b[k, j];
                    }
                    c[i, j] = sum;
                }
            }
            return c;
        }
    }
}
