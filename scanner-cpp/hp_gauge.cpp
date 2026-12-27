#include "hp_gauge.h"
#include "hud_offset.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

using namespace cv;
using namespace std;

namespace st6
{
    namespace
    {
        // キャリブレーション済みパラメータ（P1 / P2 個別に初期化時に自動最適化）
        struct GaugeCalibParams
        {
            bool calibrated = false;
            float skew_slope = 0.58f;      // 自動探索された平行四辺形の傾き
            double full_start_x = 0.0;     // 満タン時の左端枠線中心（サブピクセル）
            double full_end_x = 0.0;       // 満タン時の右端枠線中心（サブピクセル）
            double calib_scale = 1.0;      // 満タン出力を厳密に 1.0 に合わせる反復補正係数
        };

        GaugeCalibParams g_p1_calib;
        GaugeCalibParams g_p2_calib;

        // 指定した傾き slope でグレースケール画像のシアリング縦平均プロファイルを作成
        // out_std を渡すと各列の縦方向輝度ばらつき（標準偏差）も返す。
        // ゲージ塗りつぶし部分は縦方向に一様（ばらつきが小さい）で、キャラクター等の
        // 遮蔽が重なるとこの値が大きくなるため、検出結果の妥当性判定に使用する。
        std::vector<float> compute_sheared_profile(const cv::Mat &gray, float slope,
                                                   std::vector<float> *out_std = nullptr)
        {
            int h = gray.rows;
            int w = gray.cols;
            int max_shift = static_cast<int>(h * slope) + 2;
            int prof_w = w - max_shift;
            if (prof_w <= 20) return {};

            std::vector<float> lum(prof_w, 0.0f);
            if (out_std)
                out_std->assign(prof_w, 0.0f);
            for (int x = 0; x < prof_w; ++x)
            {
                float sum = 0.0f;
                float sum_sq = 0.0f;
                for (int y = 0; y < h; ++y)
                {
                    int sx = x + static_cast<int>(y * slope + 0.5f);
                    float v = static_cast<float>(gray.at<uchar>(y, sx));
                    sum += v;
                    sum_sq += v * v;
                }
                float mean = sum / static_cast<float>(h);
                lum[x] = mean;
                if (out_std)
                {
                    float var = sum_sq / static_cast<float>(h) - mean * mean;
                    (*out_std)[x] = std::sqrt(std::max(0.0f, var));
                }
            }
            return lum;
        }

        // 現在HP（回復不能な残量）として表示される塗りつぶし色か判定する。
        // P1: 通常のマゼンタ系、P2: 青/紫系、両者共通で低体力時の明るい黄色。
        // リカバラブルダメージ（暗い黄色/オリーブ色）や枠線、背景は除外する。
        bool is_current_hp_fill_pixel(int B, int G, int R, bool is_p1)
        {
            // 入力は 0..255 の整数で float でも正確に表現できるため、整数比較と等価。
            // 低体力時（25%以下）は明るい黄色になる。枠線の薄い黄色は B が高く
            // なるため B<=118 で区別する。
            const bool yellow = (R >= 240 && G >= 220 && B <= 118 &&
                                 (R - G) >= -8 && (G - B) >= 105);
            if (is_p1)
            {
                const bool magenta = (R >= 100 && G <= 70 &&
                                      (R - G) >= 60 && (R - B) >= 25);
                return magenta || yellow;
            }
            const bool purple = (B >= 100 && (B - G) >= 45 &&
                                 (R - G) >= 20 && R >= 75);
            const bool blue = (B >= 100 && (B - R) >= 50 &&
                               G >= 40 && R <= 125);
            return purple || blue || yellow;
        }

        // 現在HPの塗りつぶし色プロファイルと、シアリング縦平均/ばらつきプロファイルを
        // 1回の行優先パスで同時に計算する。
        void compute_hp_profiles(const cv::Mat &gray,
                                 const cv::Mat &roi_bgr,
                                 float slope,
                                 bool is_p1,
                                 bool mirrored,
                                 HpGaugeScratch &scratch)
        {
            if (gray.empty() || roi_bgr.empty())
            {
                scratch.lum.clear();
                scratch.lum_std.clear();
                scratch.fill_frac.clear();
                return;
            }

            const int h = gray.rows;
            const int w = gray.cols;
            const int max_shift = static_cast<int>(h * slope) + 2;
            const int prof_w = w - max_shift;
            if (prof_w <= 20 || roi_bgr.rows != h || roi_bgr.cols != w)
            {
                scratch.lum.clear();
                scratch.lum_std.clear();
                scratch.fill_frac.clear();
                return;
            }

            scratch.lum.resize(prof_w);
            scratch.lum_std.resize(prof_w);
            scratch.fill_frac.resize(prof_w);
            scratch.sum.assign(prof_w, 0.0f);
            scratch.sum_sq.assign(prof_w, 0.0f);
            scratch.fill_count.assign(prof_w, 0);

            std::vector<float> &sum = scratch.sum;
            std::vector<float> &sum_sq = scratch.sum_sq;
            std::vector<int> &fill_count = scratch.fill_count;

            for (int y = 0; y < h; ++y)
            {
                const int shift = static_cast<int>(y * slope + 0.5f);
                const uchar *grow = gray.ptr<uchar>(y);
                const uchar *brow = roi_bgr.ptr<uchar>(y);
                if (!mirrored)
                {
                    for (int x = 0; x < prof_w; ++x)
                    {
                        const int sx = x + shift;
                        const float v = static_cast<float>(grow[sx]);
                        sum[x] += v;
                        sum_sq[x] += v * v;

                        const uchar *px = brow + sx * 3;
                        if (is_current_hp_fill_pixel(px[0], px[1], px[2], is_p1))
                            ++fill_count[x];
                    }
                }
                else
                {
                    for (int x = 0; x < prof_w; ++x)
                    {
                        // 左右反転画像の列 (x + shift) は元画像のこの列に対応する。
                        const int sx = w - 1 - (x + shift);
                        const float v = static_cast<float>(grow[sx]);
                        sum[x] += v;
                        sum_sq[x] += v * v;

                        const uchar *px = brow + sx * 3;
                        if (is_current_hp_fill_pixel(px[0], px[1], px[2], is_p1))
                            ++fill_count[x];
                    }
                }
            }

            const float hf = static_cast<float>(h);
            for (int x = 0; x < prof_w; ++x)
            {
                const float mean = sum[x] / hf;
                const float var = sum_sq[x] / hf - mean * mean;
                scratch.lum[x] = mean;
                scratch.lum_std[x] = std::sqrt(std::max(0.0f, var));
                scratch.fill_frac[x] = static_cast<float>(fill_count[x]) / hf;
            }
        }

        // ピーク付近のサブピクセル重心位置（放物線/重み付き平均）を算出
        double refine_peak_subpixel(const std::vector<float> &lum, int peak_x)
        {
            if (peak_x <= 1 || peak_x >= static_cast<int>(lum.size()) - 2)
                return static_cast<double>(peak_x);

            double num = 0.0;
            double den = 0.0;
            float base = std::min(lum[peak_x - 2], lum[peak_x + 2]);
            for (int dx = -2; dx <= 2; ++dx)
            {
                double w = std::max(0.0f, lum[peak_x + dx] - base);
                num += (peak_x + dx) * w;
                den += w;
            }
            return (den > 1e-5) ? (num / den) : static_cast<double>(peak_x);
        }

        // HPゲージ本体（白い上枠・下枠を持つ帯）が画面に表示されているかを判定する。
        // KO演出やカメラワークでHUDのHPバーだけが消えるフレームでは、背景や
        // エフェクトを誤ってゲージとして解釈してしまうため、上下の白枠が見える
        // 列が一定幅以上連続することを確認する。残りHPが少ないと白枠はゲージの
        // 片側（アンカー側）に偏るため、全幅の平均ではなく列ごとに判定する。
        // 戻り値は上下両方の白枠が背景より明るい列の最大連続幅（px）。
        int gauge_frame_border_run(const cv::Mat &full_gray, HpGaugeScratch &scratch)
        {
            if (full_gray.empty() || full_gray.rows < 8 || full_gray.cols < 30)
                return 0;

            const int h = full_gray.rows;
            const int w = full_gray.cols;
            const int top_end = std::max(1, h / 6);
            const int bottom_start = h - std::max(1, h / 6);
            const int mid_begin = h / 4;
            const int mid_end = h - h / 4;
            if (mid_end <= mid_begin || bottom_start <= top_end)
                return 0;

            const int interior_count = mid_end - mid_begin;
            const int required_count = interior_count / 2 + 1;

            scratch.top_peak.assign(w, 0);
            scratch.bottom_peak.assign(w, 0);
            std::vector<int> &top_peak = scratch.top_peak;
            std::vector<int> &bottom_peak = scratch.bottom_peak;

            for (int y = 0; y < top_end; ++y)
            {
                const uchar *row = full_gray.ptr<uchar>(y);
                for (int x = 0; x < w; ++x)
                {
                    const int v = row[x];
                    if (v > top_peak[x]) top_peak[x] = v;
                }
            }
            for (int y = bottom_start; y < h; ++y)
            {
                const uchar *row = full_gray.ptr<uchar>(y);
                for (int x = 0; x < w; ++x)
                {
                    const int v = row[x];
                    if (v > bottom_peak[x]) bottom_peak[x] = v;
                }
            }

            // 中央値 baseline に対する contrast >= 28 判定は、
            // baseline <= min(top_peak, bottom_peak) - 28 と等価。
            // 中央値（nth_element の size/2 位置）が閾値以下になるのは、
            // 閾値以下の要素が size/2 + 1 個以上ある場合と同値。
            constexpr int kBorderColumnContrast = 28;
            int best_run = 0;
            int current_run = 0;
            for (int x = 0; x < w; ++x)
            {
                const int threshold = std::min(top_peak[x], bottom_peak[x]) - kBorderColumnContrast;
                int count = 0;
                for (int y = mid_begin; y < mid_end; ++y)
                {
                    if (full_gray.ptr<uchar>(y)[x] <= threshold)
                    {
                        if (++count >= required_count)
                            break;
                    }
                }

                if (count >= required_count)
                {
                    ++current_run;
                    best_run = std::max(best_run, current_run);
                }
                else
                {
                    current_run = 0;
                }
            }
            return best_run;
        }

        // 満タンマスター画像から最適な傾き・枠線位置・補正係数を反復探索してキャリブレーションする
        GaugeCalibParams calibrate_from_master(const cv::Mat &master_bgr, bool flip_horizontal)
        {
            GaugeCalibParams params;
            if (master_bgr.empty()) return params;

            cv::Mat work = master_bgr;
            if (flip_horizontal)
            {
                cv::flip(master_bgr, work, 1);
            }

            int hp_h = work.rows;
            int border_pad_y = std::max(3, hp_h / 5);
            int inner_h = std::max(1, hp_h - 2 * border_pad_y);
            cv::Mat roi = work(cv::Rect(0, border_pad_y, work.cols, inner_h));

            cv::Mat gray;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);

            // 1. 傾き slope の全探索（0.40 〜 0.85 を 0.002 刻みで探索）
            //    左端と右端の白い外枠線が最も鋭く高いピークになる角度を見つける
            float best_slope = 0.58f;
            float best_edge_sharpness = -1.0f;

            for (float s = 0.40f; s <= 0.85f; s += 0.002f)
            {
                auto lum = compute_sheared_profile(gray, s);
                if (lum.empty()) continue;

                int pw = static_cast<int>(lum.size());
                float left_peak = 0.0f;
                for (int x = 0; x < pw / 5; ++x)
                    left_peak = std::max(left_peak, lum[x]);

                float right_peak = 0.0f;
                for (int x = pw * 4 / 5; x < pw; ++x)
                    right_peak = std::max(right_peak, lum[x]);

                float score = left_peak + right_peak;
                if (score > best_edge_sharpness)
                {
                    best_edge_sharpness = score;
                    best_slope = s;
                }
            }

            params.skew_slope = best_slope;
            auto lum = compute_sheared_profile(gray, best_slope);
            if (lum.empty()) return params;

            int pw = static_cast<int>(lum.size());

            // 2. 満タン時の左端枠線ピーク・右端枠線ピークをサブピクセル精度で取得
            int left_idx = 0;
            for (int x = 1; x < pw / 5; ++x)
            {
                if (lum[x] > lum[left_idx]) left_idx = x;
            }
            int right_idx = pw - 1;
            for (int x = pw * 4 / 5; x < pw; ++x)
            {
                if (lum[x] > lum[right_idx]) right_idx = x;
            }

            params.full_start_x = refine_peak_subpixel(lum, left_idx);
            params.full_end_x = refine_peak_subpixel(lum, right_idx);

            // 3. マスター画像自身に対して評価を行い、出力が 1.000000 になるまで補正係数を反復収束
            double raw_span = params.full_end_x - params.full_start_x;
            if (raw_span > 20.0)
            {
                params.calib_scale = 1.0;
                for (int iter = 0; iter < 50; ++iter)
                {
                    double measured = ((params.full_end_x - params.full_start_x) / raw_span) * params.calib_scale;
                    double err = 1.0 - measured;
                    if (std::abs(err) < 1e-7) break;
                    params.calib_scale += err * 0.5;
                }
                params.calibrated = true;
            }

            return params;
        }
    } // namespace

    HpGaugeDetector::HpGaugeDetector()
    {
        p1_gauge_size_ = cv::Size(0, 0);
        p2_gauge_size_ = cv::Size(0, 0);
        p1_prev_value_ = -1.0;
        p2_prev_value_ = -1.0;
    }

    HpGaugeDetector::~HpGaugeDetector() {}

    void HpGaugeDetector::set_config(const HpGaugeConfig &cfg)
    {
        config_ = cfg;
    }

    void HpGaugeDetector::reset()
    {
        // 前フレームのHP保持値を未検出状態(-1.0)に戻し、
        // ラウンド切り替わり等でHPが全回復した際に増加抑制フィルタでブロックされないようにする
        p1_prev_value_ = -1.0;
        p2_prev_value_ = -1.0;
        roi_cache_valid_ = false;
    }

    namespace
    {
        // 2枚のグレースケールROIの平均絶対差をSSE2のSADで計算する。
        double gray_mean_abs_diff(const cv::Mat &a, const cv::Mat &b)
        {
            if (a.empty() || b.empty() || a.size() != b.size() ||
                a.type() != CV_8UC1 || b.type() != CV_8UC1)
                return 1e9;
            const int rows = a.rows;
            const int cols = a.cols;
            uint64_t total = 0;
            for (int y = 0; y < rows; ++y)
            {
                const uchar *pa = a.ptr<uchar>(y);
                const uchar *pb = b.ptr<uchar>(y);
                int x = 0;
#if defined(_M_X64) || defined(__SSE2__)
                __m128i acc = _mm_setzero_si128();
                for (; x + 15 < cols; x += 16)
                {
                    const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pa + x));
                    const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + x));
                    acc = _mm_add_epi64(acc, _mm_sad_epu8(va, vb));
                }
                alignas(16) uint64_t lanes[2];
                _mm_store_si128(reinterpret_cast<__m128i *>(lanes), acc);
                total += lanes[0] + lanes[1];
#endif
                for (; x < cols; ++x)
                {
                    const int d = static_cast<int>(pa[x]) - static_cast<int>(pb[x]);
                    total += static_cast<uint64_t>(d < 0 ? -d : d);
                }
            }
            return static_cast<double>(total) / static_cast<double>(rows * cols);
        }
    }

    bool HpGaugeDetector::initialize(const std::string &template_pack_path)
    {
        roi_cache_valid_ = false;
        // P1 マスター画像読み込み（サイズ取得用）
        std::string p1_path = template_pack_path + "/anchor/upper_p1_full_hp.png";
        cv::Mat p1_master = cv::imread(p1_path, cv::IMREAD_COLOR);
        if (p1_master.empty())
        {
            std::cerr << "[HpGauge] Failed to load P1 master: " << p1_path << std::endl;
            return false;
        }

        // P2 マスター画像読み込み（サイズ取得用）
        std::string p2_path = template_pack_path + "/anchor/upper_p2_full_hp.png";
        cv::Mat p2_master = cv::imread(p2_path, cv::IMREAD_COLOR);
        if (p2_master.empty())
        {
            std::cerr << "[HpGauge] Failed to load P2 master: " << p2_path << std::endl;
            return false;
        }

        p1_gauge_size_ = p1_master.size();
        p2_gauge_size_ = p2_master.size();

        // マスター画像から最適な傾き・枠線基準位置を自動キャリブレーション
        g_p1_calib = calibrate_from_master(p1_master, false);
        g_p2_calib = calibrate_from_master(p2_master, true);

        std::cout << "[HpGauge] Initialized: P1 size=" << p1_gauge_size_
                  << " (slope=" << g_p1_calib.skew_slope
                  << ", span=" << (g_p1_calib.full_end_x - g_p1_calib.full_start_x) << ")"
                  << " P2 size=" << p2_gauge_size_
                  << " (slope=" << g_p2_calib.skew_slope
                  << ", span=" << (g_p2_calib.full_end_x - g_p2_calib.full_start_x) << ")"
                  << std::endl;

        return true;
    }

    void HpGaugeDetector::detect(const cv::Mat &normalized_frame,
                                 int top_y,
                                 HpGaugeReading &out_p1,
                                 HpGaugeReading &out_p2)
    {
        // 結果を初期化
        out_p1 = HpGaugeReading{};
        out_p2 = HpGaugeReading{};

        int p1_x = hud_offset::TIMER_TOP_X + hud_offset::HP_GAUGE_P1;
        int p2_x = hud_offset::TIMER_TOP_X + hud_offset::HP_GAUGE_P2;
        int hp_y = top_y + hud_offset::HP_GAUGE_Y;
        int p1_hp_w = p1_gauge_size_.width;
        int p1_hp_h = p1_gauge_size_.height;
        int p2_hp_w = p2_gauge_size_.width;
        int p2_hp_h = p2_gauge_size_.height;

        // フレーム境界チェック
        if (p1_x < 0 || p1_x + p1_hp_w > normalized_frame.cols ||
            p2_x < 0 || p2_x + p2_hp_w > normalized_frame.cols ||
            hp_y < 0 ||
            hp_y + p1_hp_h > normalized_frame.rows ||
            hp_y + p2_hp_h > normalized_frame.rows)
        {
            std::cerr << "[HpGauge] ROI out of bounds: p1_x=" << p1_x
                      << " p2_x=" << p2_x << " hp_y=" << hp_y << std::endl;
            return;
        }

        // 上下の白枠線を除外するために上下だけパディングを入れる
        // 左右は平行四辺形の傾き分を考慮してそのまま取得する
        int border_pad_y = std::max(3, p1_hp_h / 5);
        int p1_inner_h = std::max(1, p1_hp_h - 2 * border_pad_y);
        int p2_inner_h = std::max(1, p2_hp_h - 2 * border_pad_y);

        cv::Mat p1_full_roi = normalized_frame(cv::Rect(p1_x, hp_y, p1_hp_w, p1_hp_h));
        cv::Mat p2_full_roi = normalized_frame(cv::Rect(p2_x, hp_y, p2_hp_w, p2_hp_h));
        cv::Mat p1_roi = p1_full_roi.rowRange(border_pad_y, border_pad_y + p1_inner_h);
        cv::Mat p2_roi = p2_full_roi.rowRange(border_pad_y, border_pad_y + p2_inner_h);

        cv::Mat p1_full_gray, p2_full_gray;
        cv::cvtColor(p1_full_roi, p1_full_gray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(p2_full_roi, p2_full_gray, cv::COLOR_BGR2GRAY);

        if (roi_cache_valid_ && cached_top_y_ == top_y &&
            p1_prev_gray_.size() == p1_full_gray.size() &&
            p2_prev_gray_.size() == p2_full_gray.size())
        {
            constexpr double kMaxMeanAbsDiff = 1.5;
            const double d1 = gray_mean_abs_diff(p1_full_gray, p1_prev_gray_);
            const double d2 = gray_mean_abs_diff(p2_full_gray, p2_prev_gray_);
            if (d1 <= kMaxMeanAbsDiff && d2 <= kMaxMeanAbsDiff)
            {
                out_p1 = p1_cached_;
                out_p2 = p2_cached_;
                return;
            }
        }

        // Verify that the HP gauge frame itself is actually displayed. During KO
        // cinematics the HP bars fade out while the rest of the HUD remains, and
        // the background/effects can otherwise be misread as gauge values.
        const int p1_border_run = gauge_frame_border_run(p1_full_gray, scratch_);
        const int p2_border_run = gauge_frame_border_run(p2_full_gray, scratch_);
        // Border-run is still used for gauge_present (KO winner hint), but HP
        // value detection must also handle low-health yellow gauges whose
        // white border has low luminance contrast against the fill.
        // Looser threshold per player for winner hints (which gauge remains
        // visible after a KO even in dimmed KO effects).
        constexpr int kGaugeHintMinBorderRunPx = 8;
        const bool p1_present = p1_border_run >= kGaugeHintMinBorderRunPx;
        const bool p2_present = p2_border_run >= kGaugeHintMinBorderRunPx;

        // 色を使わないグレースケール＋傾き補正（シアリング）エッジ検出ロジック
        // 初期化時にマスター画像から自動探索した斜め傾き(skew_slope)と枠線基準位置(full_start_x, full_end_x)を使用
        auto process_roi = [&](const cv::Mat& gray_roi, const cv::Mat& roi, bool mirrored,
                               const GaugeCalibParams& calib,
                               int border_run, bool is_p1) -> double {
            if (gray_roi.empty() || roi.empty() || roi.cols < 20 || roi.rows < 3) return -1.0;

            // 2. キャリブレーション済み傾きで縦方向の平均輝度プロファイル lum[x] と
            //    各列の縦方向輝度ばらつき(std)、現在HPの塗りつぶし色プロファイルを同時に作成
            compute_hp_profiles(gray_roi, roi, calib.skew_slope, is_p1, mirrored, scratch_);
            const std::vector<float> &lum = scratch_.lum;
            const std::vector<float> &lum_std = scratch_.lum_std;
            const std::vector<float> &fill_frac = scratch_.fill_frac;
            int prof_w = static_cast<int>(lum.size());
            if (prof_w <= 20 || static_cast<int>(lum_std.size()) != prof_w) return -1.0;
            if (static_cast<int>(fill_frac.size()) != prof_w) return -1.0;

            // 3. 基準となる左右端位置の決定（キャリブレーション済みならそのサブピクセル位置を使用）
            double base_start_x = 0.0;
            double base_end_x = static_cast<double>(prof_w - 1);

            if (calib.calibrated && calib.full_end_x < prof_w)
            {
                base_start_x = calib.full_start_x;
                base_end_x = calib.full_end_x;
            }
            else
            {
                int vs = 0;
                while (vs < prof_w / 4 && lum[vs] > 140.0f) vs++;
                int ve = prof_w - 1;
                while (ve > prof_w * 3 / 4 && lum[ve] > 140.0f) ve--;
                base_start_x = static_cast<double>(vs);
                base_end_x = static_cast<double>(ve);
            }

            double effective_w = base_end_x - base_start_x;
            if (effective_w <= 20.0) return -1.0;

            // ゲージの左右外枠線が遮蔽されていないか確認する。
            // 外枠線は常に白線で描画されるため、ここにキャラクターが重なると
            // 枠線が暗くなり HP の検出結果が信頼できなくなる。
            // 両端の枠線が著しく暗い場合は「取得不能」として -1.0 を返し、
            // 呼び出し側で前回値をフォールバックさせる。
            auto border_peak = [&](double cx) {
                int xi = static_cast<int>(cx);
                if (xi < 0) xi = 0;
                if (xi > prof_w - 1) xi = prof_w - 1;
                float peak = 0.0f;
                for (int d = -3; d <= 3; ++d)
                {
                    int xj = xi + d;
                    if (xj < 0) xj = 0;
                    if (xj > prof_w - 1) xj = prof_w - 1;
                    if (lum[xj] > peak) peak = lum[xj];
                }
                return peak;
            };
            const float border_occlude_thresh = 120.0f;
            if (border_peak(base_start_x) < border_occlude_thresh &&
                border_peak(base_end_x) < border_occlude_thresh)
            {
                return -1.0;  // キャラクター等による枠線遮蔽
            }

            // 指定列範囲の縦方向輝度ばらつきが小さいか（ゲージ塗りつぶしが一様か）を評価
            auto region_vertical_std = [&](int begin_x, int end_x,
                                           double &out_mean_std,
                                           double &out_noisy_fraction) -> bool {
                begin_x = std::max(0, begin_x);
                end_x = std::min(prof_w - 1, end_x);
                if (end_x <= begin_x) return false;
                double sum_std = 0.0;
                int count = 0;
                int noisy = 0;
                for (int x = begin_x; x <= end_x; ++x)
                {
                    sum_std += static_cast<double>(lum_std[x]);
                    if (lum_std[x] > 25.0f) ++noisy;
                    ++count;
                }
                out_mean_std = sum_std / static_cast<double>(count);
                out_noisy_fraction = static_cast<double>(noisy) / static_cast<double>(count);
                return true;
            };

            // 4. ゲージ内部の「白い斜め境界線」を探索
            //    満タン時の左端枠線(base_start_x)と区別するため、枠線幅ぶん内側(+6px)から探索開始。
            //    右端は固定枠線の肩を避けつつ、残量が極小のときの境界線も拾える位置まで見る。
            //    リカバラブルダメージ区間がある場合は外側と内側の2本の境界線が現れるため、
            //    右側に現在HPの塗りつぶし色が続く境界線を右から順に採用する。
            int search_begin = static_cast<int>(base_start_x + 6.0);
            int search_end = std::min(prof_w - 2, static_cast<int>(base_end_x - 5.0));

            struct PeakGroup
            {
                int best_x = -1;
                float best_prominence = 0.0f;
                int last_x = -1;
            };
            std::vector<PeakGroup> groups;
            for (int x = search_begin; x <= search_end; ++x)
            {
                if (x + 1 >= prof_w) continue;
                if (lum[x] < 135.0f) continue;
                if (lum[x] < lum[x + 1]) continue;

                int l_idx = std::max(0, x - 8);
                int r_idx = std::min(prof_w - 1, x + 8);
                float base_lum = 0.5f * (lum[l_idx] + lum[r_idx]);
                float prominence = lum[x] - base_lum;
                int near_l = std::max(0, x - 4);
                float sharp = lum[x] - lum[near_l];
                if (prominence <= 40.0f || sharp <= 25.0f)
                    continue;

                if (groups.empty() || x - groups.back().last_x > 5)
                {
                    PeakGroup g;
                    g.best_x = x;
                    g.best_prominence = prominence;
                    g.last_x = x;
                    groups.push_back(g);
                }
                else
                {
                    PeakGroup &g = groups.back();
                    g.last_x = x;
                    if (prominence > g.best_prominence)
                    {
                        g.best_x = x;
                        g.best_prominence = prominence;
                    }
                }
            }

            for (int gi = static_cast<int>(groups.size()) - 1; gi >= 0; --gi)
            {
                double subpixel_peak = refine_peak_subpixel(lum, groups[gi].best_x);

                // 境界線の直後から現在HPの塗りつぶし色が始まることを確認する。
                int first_x = static_cast<int>(std::ceil(subpixel_peak));
                int last_x = std::min(prof_w - 1, first_x + 8);
                bool has_fill_after = false;
                for (int cx = std::max(0, first_x); cx <= last_x; ++cx)
                {
                    if (fill_frac[cx] >= 0.75f &&
                        (static_cast<double>(cx) - subpixel_peak) <= 5.0)
                    {
                        has_fill_after = true;
                        break;
                    }
                }
                if (!has_fill_after)
                    continue;

                // 境界線の左側が現在HPの塗りつぶし色で埋まっていないこと
                // （塗りつぶし内部の輝線を境界と誤認しない）
                int left_cf_begin = std::max(0, static_cast<int>(std::ceil(subpixel_peak - 10.0)));
                int left_cf_end = std::min(prof_w - 1, static_cast<int>(std::floor(subpixel_peak - 3.0)));
                if (left_cf_end >= left_cf_begin)
                {
                    double sum = 0.0;
                    int cnt = 0;
                    for (int cx = left_cf_begin; cx <= left_cf_end; ++cx)
                    {
                        sum += static_cast<double>(fill_frac[cx]);
                        ++cnt;
                    }
                    if (cnt > 0 && (sum / static_cast<double>(cnt)) > 0.5)
                        continue;
                }

                // 境界より左の広い範囲に現在HPの塗りつぶし色が広がっている場合、
                // 満タンのゲージにキャラクター等が重なった縁を境界と誤認している。
                int left_fill_begin = static_cast<int>(std::ceil(base_start_x + 10.0));
                int left_fill_end = static_cast<int>(std::floor(subpixel_peak - 12.0));
                if (left_fill_end > left_fill_begin)
                {
                    double sum = 0.0;
                    int cnt = 0;
                    for (int cx = left_fill_begin; cx <= left_fill_end; ++cx)
                    {
                        sum += static_cast<double>(fill_frac[cx]);
                        ++cnt;
                    }
                    if (cnt > 0 && (sum / static_cast<double>(cnt)) > 0.30)
                        continue;
                }

                // 境界より右（残量側）の塗りつぶしが一様か確認する。
                double mean_std = 0.0;
                double noisy_fraction = 0.0;
                int fill_begin = static_cast<int>(std::ceil(subpixel_peak + 12.0));
                int fill_end = static_cast<int>(std::floor(base_end_x - 10.0));
                if (region_vertical_std(fill_begin, fill_end, mean_std, noisy_fraction))
                {
                    if (mean_std > 4.5 || noisy_fraction > 0.05)
                        continue;
                }

                // 境界より左にキャラクター等の複雑な模様が重なっている場合、
                // その輪郭を境界線と誤認している可能性が高い。
                int left_begin = static_cast<int>(std::ceil(base_start_x + 10.0));
                int left_end = static_cast<int>(std::floor(subpixel_peak - 12.0));
                if (region_vertical_std(left_begin, left_end, mean_std, noisy_fraction))
                {
                    if (mean_std > 20.0)
                        continue;
                }

                double fill_ratio = ((base_end_x - subpixel_peak) / effective_w) * calib.calib_scale;
                return std::clamp(fill_ratio, 0.0, 1.0);
            }

            // 5. 途中に境界線がない場合：満タン（100%）か 0%（または遮蔽）を輝度分布で判定
            int vs_i = std::max(0, static_cast<int>(base_start_x + 4.0));
            int ve_i = std::min(prof_w - 1, static_cast<int>(base_end_x - 4.0));
            int inner_w = std::max(1, ve_i - vs_i);
            int side_w = std::max(8, inner_w / 6);

            float left_avg = 0.0f, right_avg = 0.0f, total_avg = 0.0f;
            for (int x = vs_i; x < std::min(prof_w, vs_i + side_w); ++x) left_avg += lum[x];
            left_avg /= side_w;

            for (int x = std::max(0, ve_i - side_w + 1); x <= ve_i; ++x) right_avg += lum[x];
            right_avg /= side_w;

            for (int x = vs_i; x <= ve_i; ++x) total_avg += lum[x];
            total_avg /= inner_w;

            // 画面暗転・演出遮蔽チェック
            if (total_avg < 15.0f) {
                return -1.0;
            }

            // 枠線遮蔽チェック：終端が隠れていると満タン/0% 誤判定になるため、
            // 両端の枠線が明るいことを確認する。どちらかが暗い場合は取得不能として -1.0 を返す。
            if (border_peak(base_start_x) < border_occlude_thresh ||
                border_peak(base_end_x) < border_occlude_thresh)
            {
                return -1.0;  // 枠線遮蔽（終端隠れ等）
            }

            // ゲージ内部の輝度分布が非均一な場合、キャラクター等が重なっていると判断し
            // 取得不能（-1.0）として前回値をフォールバックさせる。
            // 満タン（赤い塗りつぶしが均一）や 0%（黒が均一）のときは分散が小さく、
            // キャラクターが被っているときは輝度がバラつき分散が大きくなる。
            float interior_var = 0.0f;
            for (int x = vs_i; x <= ve_i; ++x)
            {
                float d = lum[x] - total_avg;
                interior_var += d * d;
            }
            interior_var /= static_cast<float>(inner_w);
            if (interior_var > 1600.0f)  // 標準偏差 40 以上
            {
                return -1.0;  // キャラクター等による内部遮蔽
            }

            // 満タン時（P1/P2問わず）は途中に境界線がなく、右端側（タイマー側）が明るい
            if (right_avg > 55.0f)
            {
                if (right_avg <= left_avg + 10.0f)
                {
                    // 右端（残量側）は明るいのに左側の方が明るい/同等なのは
                    // キャラクター等がゲージに重なっているため。0% とは判定しない。
                    return -1.0;
                }

                // 枠線の可視幅が満タン時の幅と大きく異なる場合は遮蔽と判断
                if (border_run < 0.90 * effective_w)
                    return -1.0;

                // ゲージ内部全体の縦方向ばらつきが小さいことを確認
                double mean_std = 0.0;
                double noisy_fraction = 0.0;
                int fill_begin = static_cast<int>(std::ceil(base_start_x + 12.0));
                int fill_end = static_cast<int>(std::floor(base_end_x - 10.0));
                if (region_vertical_std(fill_begin, fill_end, mean_std, noisy_fraction))
                {
                    if (mean_std > 4.5 || noisy_fraction > 0.05)
                        return -1.0;
                }

                return std::clamp(1.0 * calib.calib_scale, 0.0, 1.0);
            }

            // 境界線がなく右端も暗い場合でも、左側が明るければキャラクター等の
            // 遮蔽を 0% と誤認しないよう取得不能扱いにする。
            if (left_avg > 55.0f)
                return -1.0;

            // ゲージが 0% と判定できるのは、満タン時と同じ位置に枠線が
            // 全体に渡って見えており、かつ内部が実際に暗い場合のみとする。
            // 枠線が短い・内部が明るい場合は演出やキャラクターによる部分遮蔽と
            // 判断し、前回の有効値を保持させる。
            if (border_run < 0.90 * effective_w)
                return -1.0;
            if (total_avg > 45.0f)
                return -1.0;

            // 境界線がなく右端も暗い場合は HP 0%
            return 0.0;
        };

        // P1処理（左から右へ充填、右から左へ減少）
        cv::Mat p1_inner_gray = p1_full_gray.rowRange(border_pad_y, border_pad_y + p1_inner_h);
        double p1_value = process_roi(p1_inner_gray, p1_roi, false, g_p1_calib, p1_border_run, true);

        // P2処理（右から左へ充填、左から右へ減少） - 元画像の鏡像座標で同じロジックを適用
        cv::Mat p2_inner_gray = p2_full_gray.rowRange(border_pad_y, border_pad_y + p2_inner_h);
        double p2_value = process_roi(p2_inner_gray, p2_roi, true, g_p2_calib, p2_border_run, false);

        // 検出結果を生データとしてそのまま出力（後段のデータ分析で平滑化・補正を行う前提）
        // 検出不能（暗転・遮蔽など）のときのみ前回値をフォールバックとして使用
        if (p1_value < 0.0) {
            out_p1.value = (p1_prev_value_ >= 0.0) ? p1_prev_value_ : 1.0;
            out_p1.confidence = 0.0;
        } else {
            out_p1.value = p1_value;
            out_p1.confidence = 1.0;
            p1_prev_value_ = p1_value;
        }

        if (p2_value < 0.0) {
            out_p2.value = (p2_prev_value_ >= 0.0) ? p2_prev_value_ : 1.0;
            out_p2.confidence = 0.0;
        } else {
            out_p2.value = p2_value;
            out_p2.confidence = 1.0;
            p2_prev_value_ = p2_value;
        }

        // 遮蔽判定
        out_p1.occluded = (out_p1.confidence < config_.min_confidence);
        out_p2.occluded = (out_p2.confidence < config_.min_confidence);

        // 個別のゲージ表示状態（KO時に残っている側を勝者判定へ渡すため）
        out_p1.gauge_present = p1_present;
        out_p2.gauge_present = p2_present;

        p1_prev_gray_ = p1_full_gray.clone();
        p2_prev_gray_ = p2_full_gray.clone();
        p1_cached_ = out_p1;
        p2_cached_ = out_p2;
        cached_top_y_ = top_y;
        roi_cache_valid_ = true;
    }

} // namespace st6