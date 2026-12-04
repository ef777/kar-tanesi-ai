package tr.kartanesi.studyo;

import java.util.Random;

/**
 * Gökyüzünün fiziği (Colab'daki TurbulentWind + SnowSystem karşılığı).
 * Rüzgâr: ortalama akış + Ornstein–Uhlenbeck esinti + Kraichnan rastgele Fourier modları
 * (von Kármán spektrumu → Kolmogorov k^(-5/3); A_n ⟂ k_n olduğundan ∇·u = 0; Taylor donmuş türbülans).
 * Tane: dv/dt = g + (u + v_fl − v)/τ_p, üstel (kesin) entegratör; flutter salınımı; 3B yönelim.
 */
final class Fizik {
    static final float G = 9.81f;

    // ---------------------------------------------------------------- rüzgâr
    static final class Ruzgar {
        final int M;
        final float[] kx, ky, kz, ax, ay, az, bx, by, bz, om;
        final float[] gust0, gust1;
        final float dtg = 0.05f, Ttop;
        float Ux = 0.6f, Uy = 0f, Uz = 0.15f, turb = 0.45f;

        Ruzgar(long seed, int M, float Ttop) {
            this.M = M; this.Ttop = Ttop;
            Random r = new Random(seed);
            kx = new float[M]; ky = new float[M]; kz = new float[M];
            ax = new float[M]; ay = new float[M]; az = new float[M];
            bx = new float[M]; by = new float[M]; bz = new float[M]; om = new float[M];
            double L = 1.2, k0 = 1 / L, kmax = 2 * Math.PI / 0.03, kmin = 0.15 * k0;
            double ratio = Math.pow(kmax / kmin, 1.0 / (M - 1));
            double ms = 0;
            double[] ks = new double[M];
            for (int n = 0; n < M; n++) {
                double k = kmin * Math.pow(ratio, n); ks[n] = k;
                double dk = k * Math.log(ratio);
                double E = Math.pow(k / k0, 4) / Math.pow(1 + Math.pow(k / k0, 2), 17.0 / 6.0);
                double[] kh = birim(r);
                kx[n] = (float) (kh[0] * k); ky[n] = (float) (kh[1] * k); kz[n] = (float) (kh[2] * k);
                double amp = Math.sqrt(E * dk);
                double[] p1 = dik(kh, r), p2 = dik(kh, r);
                ax[n] = (float) (p1[0] * amp); ay[n] = (float) (p1[1] * amp); az[n] = (float) (p1[2] * amp);
                bx[n] = (float) (p2[0] * amp); by[n] = (float) (p2[1] * amp); bz[n] = (float) (p2[2] * amp);
                ms += 0.5 * (amp * amp * 2);
            }
            double sc = Math.sqrt(3.0 / ms);           // u_rms = 1 (turb ile ölçeklenir)
            for (int n = 0; n < M; n++) { ax[n] *= sc; ay[n] *= sc; az[n] *= sc; bx[n] *= sc; by[n] *= sc; bz[n] *= sc; }
            double eps = Math.pow(0.45, 3) / L;
            for (int n = 0; n < M; n++)
                om[n] = (float) (0.6 * Math.cbrt(eps) * Math.pow(ks[n], 2.0 / 3.0) * (r.nextBoolean() ? 1 : -1));
            int ng = (int) (Ttop / dtg) + 2;
            gust0 = new float[ng]; gust1 = new float[ng];
            double tau = 3.0, sg = 0.45;
            for (int i = 1; i < ng; i++) {
                gust0[i] = (float) (gust0[i - 1] * (1 - dtg / tau) + sg * Math.sqrt(2 * dtg / tau) * r.nextGaussian());
                gust1[i] = (float) (gust1[i - 1] * (1 - dtg / tau) + sg * Math.sqrt(2 * dtg / tau) * r.nextGaussian());
            }
        }

        private static double[] birim(Random r) {
            double x = r.nextGaussian(), y = r.nextGaussian(), z = r.nextGaussian(), l = Math.sqrt(x * x + y * y + z * z);
            return new double[]{x / l, y / l, z / l};
        }

        private static double[] dik(double[] k, Random r) {
            double[] v = birim(r);
            double cx = k[1] * v[2] - k[2] * v[1], cy = k[2] * v[0] - k[0] * v[2], cz = k[0] * v[1] - k[1] * v[0];
            double l = Math.sqrt(cx * cx + cy * cy + cz * cz);
            return new double[]{cx / l, cy / l, cz / l};
        }

        /** ortalama + esinti (t), out[0..2] */
        void ortalama(float t, float[] o) {
            float tt = t % (Ttop - 1f);
            int i = (int) (tt / dtg); float f = tt / dtg - i;
            float g0 = gust0[i] * (1 - f) + gust0[i + 1] * f, g1 = gust1[i] * (1 - f) + gust1[i + 1] * f;
            o[0] = Ux * (1 + g0); o[1] = Uy * (1 + g0) + 0.15f * g1 * Math.min(1f, Ux + 0.2f); o[2] = Uz * (1 + g0) + 0.3f * g1 * Math.min(1f, Ux + 0.2f);
        }

        /** u(x,t): ilk `mod` kadar mod (uzak tanelerde yalnızca büyük girdaplar) */
        void hiz(float x, float y, float z, float t, int mod, float[] mean, float[] o) {
            float xs = x - Ux * t, ys = y - Uy * t, zs = z - Uz * t;
            float sx = 0, sy = 0, sz = 0;
            for (int n = 0; n < mod; n++) {
                float ph = xs * kx[n] + ys * ky[n] + zs * kz[n] + om[n] * t;
                float c = (float) Math.cos(ph), s = (float) Math.sin(ph);
                sx += ax[n] * c + bx[n] * s; sy += ay[n] * c + by[n] * s; sz += az[n] * c + bz[n] * s;
            }
            o[0] = turb * sx + mean[0]; o[1] = turb * sy + mean[1]; o[2] = turb * sz + mean[2];
        }
    }

    // ---------------------------------------------------------------- kar taneleri
    static final class Kar {
        final int cap;
        final float[] X, Y, Z, VX, VY, VZ, D, fill, vt, tau, psi, wpsi, phi0, ffl, ph, chi, wchi;
        final int[] katman;
        final float kg = 0.45f;

        Kar(int cap, Random r, float dlo, float dhi) {
            this.cap = cap;
            X = new float[cap]; Y = new float[cap]; Z = new float[cap];
            VX = new float[cap]; VY = new float[cap]; VZ = new float[cap];
            D = new float[cap]; fill = new float[cap]; vt = new float[cap]; tau = new float[cap];
            psi = new float[cap]; wpsi = new float[cap]; phi0 = new float[cap]; ffl = new float[cap]; ph = new float[cap];
            chi = new float[cap]; wchi = new float[cap]; katman = new int[cap];
            for (int i = 0; i < cap; i++) {
                D[i] = (float) Math.min(dhi, Math.max(dlo, Math.exp(Math.log(3.0) + 0.35 * r.nextGaussian())));
                psi[i] = (float) (r.nextDouble() * 2 * Math.PI); wpsi[i] = (float) (r.nextGaussian() * 0.9);
                phi0[i] = (float) (0.15 + 0.6 * r.nextDouble());
                ph[i] = (float) (r.nextDouble() * 2 * Math.PI);
                chi[i] = (float) (r.nextDouble() * 2 * Math.PI); wchi[i] = (float) (r.nextGaussian() * 0.4);
                tane(i, 0, 0.6f);
            }
        }

        /** Tek düzlemsel kristaller ~0.3–0.7 m/s düşer (Nakaya 1954; Kajikawa 1972): V_t ≈ 0.30 D^0.25 (0.9 + 0.6 φ) */
        void tane(int i, int kat, float f) {
            katman[i] = kat; fill[i] = f;
            vt[i] = 0.30f * (float) Math.pow(D[i], 0.25) * (0.9f + 0.6f * f);
            tau[i] = vt[i] / G;
            float St = 0.12f;
            ffl[i] = Math.min(3f, Math.max(0.6f, St * vt[i] / (D[i] * 1e-3f) / 25f));
        }

        float egim(int i, float t) { return phi0[i] * (float) Math.sin(2 * Math.PI * ffl[i] * t + ph[i]); }

        void adim(int n, float t, float dt, Ruzgar w, int mod) {
            float[] mean = new float[3], u = new float[3];
            w.ortalama(t, mean);
            for (int i = 0; i < n; i++) {
                w.hiz(X[i], Y[i], Z[i], t, mod, mean, u);
                float phi = egim(i, t);
                float sl = kg * vt[i] * (float) Math.sin(phi);
                float tx = u[0] + sl * (float) Math.cos(chi[i]);
                float ty = u[1] - vt[i];
                float tz = u[2] + sl * (float) Math.sin(chi[i]);
                float dec = (float) Math.exp(-dt / tau[i]);
                VX[i] = tx + (VX[i] - tx) * dec; VY[i] = ty + (VY[i] - ty) * dec; VZ[i] = tz + (VZ[i] - tz) * dec;
                X[i] += VX[i] * dt; Y[i] += VY[i] * dt; Z[i] += VZ[i] * dt;
                psi[i] += wpsi[i] * dt; chi[i] += wchi[i] * dt;
            }
        }

        /** Yönelim: e1,e2 (kristal düzlemi) ve normal; out 9 float */
        void yonelim(int i, float t, float[] o) {
            float cp = (float) Math.cos(psi[i]), sp = (float) Math.sin(psi[i]);
            float e1x = cp, e1y = 0, e1z = sp, e2x = -sp, e2y = 0, e2z = cp;
            float axx = -(float) Math.sin(chi[i]), axy = 0, axz = (float) Math.cos(chi[i]);
            float th = egim(i, t), c = (float) Math.cos(th), s = (float) Math.sin(th);
            float[] r1 = rod(e1x, e1y, e1z, axx, axy, axz, c, s), r2 = rod(e2x, e2y, e2z, axx, axy, axz, c, s);
            o[0] = r1[0]; o[1] = r1[1]; o[2] = r1[2]; o[3] = r2[0]; o[4] = r2[1]; o[5] = r2[2];
            o[6] = r1[1] * r2[2] - r1[2] * r2[1]; o[7] = r1[2] * r2[0] - r1[0] * r2[2]; o[8] = r1[0] * r2[1] - r1[1] * r2[0];
        }

        private static float[] rod(float vx, float vy, float vz, float ax, float ay, float az, float c, float s) {
            float cx = ay * vz - az * vy, cy = az * vx - ax * vz, cz = ax * vy - ay * vx;
            float d = ax * vx + ay * vy + az * vz;
            return new float[]{vx * c + cx * s + ax * d * (1 - c), vy * c + cy * s + ay * d * (1 - c), vz * c + cz * s + az * d * (1 - c)};
        }
    }
}
