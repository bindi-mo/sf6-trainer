#include "drive_gauge.h"
#include "hud_offset.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace st6
{
    namespace
    {
        constexpr int NUM_DRIVE_BLOCKS = 6;
        constexpr int BURNOUT_EFFECT_FRAMES = 34;
        constexpr float MASTER_BINARY_THRESH = 110.0f;
        constexpr float BORDER_LIT_THRESH = 95.0f;
        constexpr float INNER_LIT_THRESH = 70.0f;
        constexpr float CENTER_BAR_LIT_THRESH = 100.0f;
        constexpr double OCCLUDED_BORDER_THRESH = 0.20;
        constexpr double BURNOUT_BORDER_THRESH = 0.65;
        constexpr double BURNOUT_TRIGGER_EDGE_STD = 0.20;
        constexpr double BURNOUT_TRIGGER_BORDER_MAX = 0.20;
        constexpr double BURNOUT_RECOVERY_BORDER_MAX = 0.20;

        struct EmptyDetection
        {
            bool detected = false;
            int yellow_pixels = 0;
            float span_x_norm = 0.0f;
        };

        struct BurnoutWindowState
        {
            int remaining_frames = 0;
            int cooldown_frames = 0;
            int hit_streak = 0;

            bool active() const { return remaining_frames > 0; }

            bool update(bool border_lost,
                        const EmptyDetection &det,
                        bool is_currently_burnout,
                        double last_gauge,
                        const char *player_tag,
                        int frame,
                        int burnout_effect_frames_left)
            {
                // ゲージが0.5本以上残っている間はバーンアウトウィンドウを開始しない
                if (last_gauge > 0.5)
                {
                    border_lost = false;
                }

                if (cooldown_frames > 0)
                {
                    --cooldown_frames;
                }

                const bool can_arm = (cooldown_frames == 0 && burnout_effect_frames_left == 0);

                if (can_arm && border_lost)
                {
                    ++hit_streak;
                }
                else
                {
                    hit_streak = 0;
                }

                bool started = false;
                if (hit_streak >= 2 && remaining_frames <= 0)
                {
                    remaining_frames = BURNOUT_EFFECT_FRAMES;
                    cooldown_frames = BURNOUT_EFFECT_FRAMES;
                    hit_streak = 0;
                    started = true;
                    std::cout << "[BO_WINDOW_START] " << player_tag
                              << " frame=" << frame
                              << " px=" << det.yellow_pixels
                              << " span=" << det.span_x_norm
                              << " last_g=" << last_gauge
                              << " bo=" << is_currently_burnout
                              << std::endl;
                }

                if (remaining_frames > 0)
                {
                    --remaining_frames;
                }

                return started;
            }
        };

        EmptyDetection detect_empty_roi(const cv::Mat &roi_bgr, bool is_p2)
        {
            EmptyDetection out{};
            if (roi_bgr.empty())
            {
                return out;
            }

            cv::Mat roi = roi_bgr;
            if (roi.channels() == 4)
            {
                cv::cvtColor(roi_bgr, roi, cv::COLOR_BGRA2BGR);
            }

            int min_x = roi.cols;
            int max_x = -1;

            for (int y = 0; y < roi.rows; ++y)
            {
                const cv::Vec3b *row = roi.ptr<cv::Vec3b>(y);
                for (int x = 0; x < roi.cols; ++x)
                {
                    const int b = row[x][0];
                    const int g = row[x][1];
                    const int r = row[x][2];
                    // High-luminance yellow/amber mask to separate EMPTY from white flash.
                    if (r >= 200 && g >= 150 && b <= 90 && (r - b) >= 120)
                    {
                        ++out.yellow_pixels;
                        if (x < min_x)
                            min_x = x;
                        if (x > max_x)
                            max_x = x;
                    }
                }
            }

            if (max_x >= min_x && roi.cols > 0)
            {
                const int span = max_x - min_x + 1;
                out.span_x_norm = static_cast<float>(span) / static_cast<float>(roi.cols);
                // Mirror X coordinates for P2 if needed by downstream logging.
                (void)is_p2;
            }

            out.detected = (out.yellow_pixels >= 100 && out.span_x_norm >= 0.15f);
            return out;
        }

        struct GaugeMaskSet
        {
            bool valid = false;
            cv::Size size;
            cv::Mat border_mask;
            cv::Mat inner_mask;
            std::array<cv::Mat, NUM_DRIVE_BLOCKS> block_outer_masks; // 外枠マスク（デバッグ描画用・実際の枠線に合わせる）
            std::array<cv::Mat, NUM_DRIVE_BLOCKS> block_inner_masks;
            std::array<int, NUM_DRIVE_BLOCKS> block_max_pixels{};
            int border_pixels = 0;
            int total_max_pixels = 0;
        };

        struct ImplExtraState
        {
            GaugeMaskSet masks;
            std::vector<double> gauge_history;
            BurnoutWindowState burnout_window;
        };

        std::mutex g_state_mutex;
        std::unordered_map<const DriveGaugeDetectorImpl *, ImplExtraState> g_impl_states;

        ImplExtraState &get_extra_state(const DriveGaugeDetectorImpl *impl)
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            return g_impl_states[impl];
        }

        void attach_masks(const DriveGaugeDetectorImpl *impl, const GaugeMaskSet &masks)
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            g_impl_states[impl].masks = masks;
            g_impl_states[impl].gauge_history.clear();
        }

        GaugeMaskSet build_masks_from_master(const cv::Mat &master_bgr, bool flip_horizontal)
        {
            GaugeMaskSet masks;
            if (master_bgr.empty())
            {
                return masks;
            }

            cv::Mat work = master_bgr;
            if (flip_horizontal)
            {
                cv::flip(master_bgr, work, 1);
            }

            cv::Mat gray;
            cv::cvtColor(work, gray, cv::COLOR_BGR2GRAY);
            cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0);

            cv::Mat binary;
            cv::threshold(gray, binary, MASTER_BINARY_THRESH, 255, cv::THRESH_BINARY);

            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

            struct BlockContour
            {
                double x = 0.0;
                std::vector<cv::Point> contour;
            };
            std::vector<BlockContour> blocks;
            for (const auto &c : contours)
            {
                cv::Rect box = cv::boundingRect(c);
                if (box.width >= 8 && box.height >= 8)
                {
                    blocks.push_back({static_cast<double>(box.x), c});
                }
            }

            std::sort(blocks.begin(), blocks.end(),
                      [](const BlockContour &a, const BlockContour &b)
                      { return a.x < b.x; });

            if (static_cast<int>(blocks.size()) != NUM_DRIVE_BLOCKS)
            {
                return masks;
            }

            masks.size = work.size();
            masks.border_mask = cv::Mat::zeros(work.size(), CV_8UC1);
            masks.inner_mask = cv::Mat::zeros(work.size(), CV_8UC1);

            const int border_px = std::max(2, static_cast<int>(std::round(work.rows * 0.08)));

            for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
            {
                std::vector<std::vector<cv::Point>> single{blocks[i].contour};
                cv::Mat blk_outer = cv::Mat::zeros(work.size(), CV_8UC1);
                cv::drawContours(blk_outer, single, -1, cv::Scalar(255), cv::FILLED);

                cv::Mat kernel = cv::getStructuringElement(
                    cv::MORPH_RECT, cv::Size(border_px * 2 + 1, border_px * 2 + 1));
                cv::Mat blk_inner;
                cv::erode(blk_outer, blk_inner, kernel);

                cv::Mat blk_border;
                cv::subtract(blk_outer, blk_inner, blk_border);
                cv::bitwise_or(masks.border_mask, blk_border, masks.border_mask);

                int store_idx = (NUM_DRIVE_BLOCKS - 1) - i;
                masks.block_outer_masks[store_idx] = blk_outer.clone();
                masks.block_inner_masks[store_idx] = blk_inner;
                masks.block_max_pixels[store_idx] = cv::countNonZero(blk_inner);
                masks.total_max_pixels += masks.block_max_pixels[store_idx];
                cv::bitwise_or(masks.inner_mask, blk_inner, masks.inner_mask);
            }

            masks.border_pixels = cv::countNonZero(masks.border_mask);
            masks.valid = (masks.border_pixels > 0 && masks.total_max_pixels > 0);
            return masks;
        }

        double compute_masked_ratio(const cv::Mat &gray, const cv::Mat &mask, float thresh, int denom)
        {
            if (gray.empty() || mask.empty() || denom <= 0 || gray.size() != mask.size())
            {
                return 0.0;
            }
            cv::Mat lit;
            cv::threshold(gray, lit, thresh, 255, cv::THRESH_BINARY);
            cv::bitwise_and(lit, mask, lit);
            int count = cv::countNonZero(lit);
            return std::clamp(static_cast<double>(count) / static_cast<double>(denom), 0.0, 1.0);
        }
    } // namespace

    float DriveGaugeDetectorImpl::computePercentile(const cv::Mat &single_channel_float, double percentile) const
    {
        std::vector<float> values;
        values.reserve(static_cast<size_t>(single_channel_float.rows) * single_channel_float.cols);
        for (int r = 0; r < single_channel_float.rows; ++r)
        {
            const float *row_ptr = single_channel_float.ptr<float>(r);
            for (int c = 0; c < single_channel_float.cols; ++c)
            {
                values.push_back(row_ptr[c]);
            }
        }
        if (values.empty())
            return 0.0f;

        size_t idx = static_cast<size_t>((percentile / 100.0) * (values.size() - 1));
        std::nth_element(values.begin(), values.begin() + idx, values.end());
        return values[idx];
    }

    DriveGaugeDetectorImpl::DriveGaugeDetectorImpl(bool is_1p, int num_blocks)
        : is_1p_(is_1p),
          num_blocks_(num_blocks),
          last_valid_gauge_(static_cast<double>(num_blocks)),
          last_valid_ratios_(num_blocks, 1.0),
          last_valid_burnout_(false),
          burnout_effect_frames_left_(0)
    {
        (void)get_extra_state(this);
        debug_frame_start_ = 1200;
        debug_frame_range_ = 200;
    }

    GaugeAnalysisResult DriveGaugeDetectorImpl::analyzeGauge(const cv::Mat &roi_bgr, bool debug, int current_frame)
    {
        if (roi_bgr.empty())
        {
            throw std::invalid_argument("Input ROI is empty.");
        }

        cv::Mat working_bgr;
        if (is_1p_)
        {
            working_bgr = roi_bgr;
        }
        else
        {
            cv::flip(roi_bgr, working_bgr, 1);
        }

        cv::Mat gray;
        cv::cvtColor(working_bgr, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0);

        cv::Mat debug_img = debug ? working_bgr.clone() : cv::Mat();

        ImplExtraState &extra = get_extra_state(this);
        const GaugeMaskSet &masks = extra.masks;
        const EmptyDetection empty_detection = detect_empty_roi(working_bgr, !is_1p_);

        // 枠線の視認性を先に計算（バーンアウト判定の基準に使用）
        double border_vis = compute_masked_ratio(gray, masks.border_mask, BORDER_LIT_THRESH, masks.border_pixels);

        // 6本ゲージ用の中心バー矩形
        cv::Rect center_roi(
            static_cast<int>(gray.cols * 0.10),
            static_cast<int>(gray.rows * 0.42),
            std::max(1, static_cast<int>(gray.cols * 0.80)),
            std::max(1, static_cast<int>(gray.rows * 0.16)));
        cv::Mat center_lit;
        cv::threshold(gray(center_roi), center_lit, CENTER_BAR_LIT_THRESH, 255, cv::THRESH_BINARY);
        double center_bar_ratio = static_cast<double>(cv::countNonZero(center_lit)) /
                                  static_cast<double>(std::max(1, center_roi.area()));

        // バーンアウト中の1本ゲージ用ROI（平行四辺形マスク適用）
        int recovery_roi_w = std::min(322, gray.cols);
        int recovery_roi_h = std::min(14, gray.rows);
        cv::Rect recovery_roi(
            std::max(0, gray.cols - recovery_roi_w - 11),
            std::min(static_cast<int>(gray.rows * 0.85) - 1, gray.rows - recovery_roi_h - 1), // 下付き（y=0.85、範囲外防止）
            recovery_roi_w,
            recovery_roi_h);

        // 平行四辺形マスク（\」向き、左上から右下へ下がる）
        int slant = 9;
        std::vector<cv::Point> parallelogram_mask_pts = {
            cv::Point(0, 0),
            cv::Point(recovery_roi_w, 0),
            cv::Point(recovery_roi_w + slant, recovery_roi_h),
            cv::Point(slant, recovery_roi_h)};
        cv::Mat mask = cv::Mat::zeros(recovery_roi_h, recovery_roi_w, CV_8U);
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{parallelogram_mask_pts}, cv::Scalar(255));

        // ROI内を2値化し、平行四辺形マスクを適用
        // バーンアウトゲージは白枠で中が #7f7f7f（グレー127）のため、127 付近を検出（白枠255を除外）
        cv::Mat recovery_lit;
        cv::inRange(gray(recovery_roi), cv::Scalar(80), cv::Scalar(180), recovery_lit);
        cv::bitwise_and(recovery_lit, mask, recovery_lit);

        // 塗りつぶし率を測定（白ピクセル数 / マスク領域の総ピクセル数）
        int total_white_pixels = 0;
        int total_mask_pixels = 0;
        for (int y = 0; y < recovery_lit.rows; y += 1)
        {
            const uchar *row = recovery_lit.ptr<uchar>(y);
            const uchar *mask_row = mask.ptr<uchar>(y);
            for (int x = 0; x < recovery_lit.cols; x += 1)
            {
                if (mask_row[x] != 0)
                {
                    total_mask_pixels++;
                    if (row[x] != 0)
                    {
                        total_white_pixels++;
                    }
                }
            }
        }
        double recovery_bar_ratio = (total_mask_pixels > 0)
                                        ? static_cast<double>(total_white_pixels) /
                                              static_cast<double>(total_mask_pixels)
                                        : 0.0;

        cv::Mat lap;
        cv::Laplacian(gray, lap, CV_32F);
        cv::Scalar lap_mean, lap_std;
        cv::meanStdDev(lap, lap_mean, lap_std);
        double edge_std = lap_std[0];

        // 枠線が見えなくなっているか（バーンアウト突入の兆候）
        const bool border_lost = border_vis < OCCLUDED_BORDER_THRESH;

        // バーンアウト開始時：34フレームのエフェクト期間を設定
        bool window_started = extra.burnout_window.update(
            border_lost,
            empty_detection,
            last_valid_burnout_,
            last_valid_gauge_,
            is_1p_ ? "P1" : "P2",
            current_frame,
            burnout_effect_frames_left_);

        if (window_started && border_vis >= 0.10)
        {
            burnout_effect_frames_left_ = BURNOUT_EFFECT_FRAMES;
            last_valid_burnout_ = true;
        }

        // border_lost が true の間はバーンアウトモードを維持・再突入する
        // バーンアウト前の移行期間（border_vis < 0.10）では再突入しない
        if (border_lost && !last_valid_burnout_ && border_vis >= 0.10)
        {
            last_valid_burnout_ = true;
        }

        // P1 デバッグログ
        if (debug && !debug_img.empty() && is_1p_)
        {
            bool in_range = (debug_frame_start_ == 0 && debug_frame_range_ == 0) ||
                            (current_frame >= debug_frame_start_ && current_frame <= (debug_frame_start_ + debug_frame_range_));
            if (in_range)
            {
                std::cout << "[DG_DEBUG] P1 (" << (current_frame + 1) << "F)"
                          << " border_vis=" << border_vis
                          << " center_bar=" << center_bar_ratio
                          << " recovery_bar=" << recovery_bar_ratio
                          << " edge_std=" << edge_std
                          << " last_g=" << last_valid_gauge_
                          << " bo=" << last_valid_burnout_
                          << " border_lost=" << border_lost
                          << " detected=" << empty_detection.detected
                          << " yellow_pixels=" << empty_detection.yellow_pixels
                          << std::endl;
            }
        }

        // バーンアウト中の1本ゲージ検出モード（1本連続バー）
        // 1373F〜1801F: 一本のバーンアウトゲージ
        // 1802F〜2084F: スタン期間（1本ゲージとして読み取り）
        // border_vis が極めて小さい（0.05未満）かつゲージ未検出の場合は、
        // バーンアウト前の移行期間として1本ゲージブロックに入らない
        if ((last_valid_burnout_ || burnout_effect_frames_left_ > 0) &&
            !(border_vis < 0.05 && !empty_detection.detected))
        {
            // バーンアウトエフェクト期間中のカウントダウン
            if (burnout_effect_frames_left_ > 0)
            {
                burnout_effect_frames_left_--;
            }

            // 1本ゲージ検出ブロックを抜ける条件（通常ゲージに戻る）
            // バーンアウト中は border_vis < 0.7 && center_bar_ratio < 0.3、
            // 通常時は 0.7 以上と 0.3 以上に跳ね上がる
            // border_lost が true の間はバーンアウトモードを維持するため、!border_lost も条件に入れる
            if (border_vis >= 0.7 && center_bar_ratio >= 0.3 && !border_lost)
            {
                last_valid_burnout_ = false;
                // 通常の6ブロックゲージ読み取りパスへ続く
            }
            else
            {
                // 一本連続バー（バーンアウト中またはスタン期間中）の幅からゲージ量を計算
                double recovery_total = std::clamp(recovery_bar_ratio * 6.0, 0.0, static_cast<double>(num_blocks_));
                recovery_total = std::round(recovery_total * 100.0) / 100.0;

                std::vector<double> ratios(num_blocks_, recovery_total / static_cast<double>(num_blocks_));
                for (int i = 0; i < num_blocks_; ++i)
                {
                    ratios[i] = std::round(ratios[i] * 100.0) / 100.0;
                }

                last_valid_gauge_ = recovery_total;
                last_valid_ratios_ = ratios;
                // last_valid_burnout_ は true のまま（1本ゲージ検出ブロックに入り続ける）
                extra.gauge_history.clear();
                extra.gauge_history.push_back(recovery_total);

                if (debug && !debug_img.empty() && is_1p_)
                {
                    cv::putText(debug_img, "BO_RECOVERY:" + std::to_string(static_cast<int>(recovery_total * 100)),
                                cv::Point(6, gray.rows / 2), cv::FONT_HERSHEY_SIMPLEX, 0.4,
                                cv::Scalar(0, 200, 255), 1, cv::LINE_AA);
                    // 1本ゲージ読み取り範囲（recovery_roi）を黄色い平行四辺形でデバッグ描画
                    // P1 は "\" 向き（左上から右下へ下がる方向）
                    std::vector<cv::Point> parallelogram_points = {
                        cv::Point(recovery_roi.x, recovery_roi.y),
                        cv::Point(recovery_roi.x + recovery_roi.width, recovery_roi.y),
                        cv::Point(recovery_roi.x + recovery_roi.width + slant, recovery_roi.y + recovery_roi.height),
                        cv::Point(recovery_roi.x + slant, recovery_roi.y + recovery_roi.height)};
                    cv::drawContours(debug_img, std::vector<std::vector<cv::Point>>{parallelogram_points}, 0,
                                     cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
                }
                return {recovery_total, ratios, false, false, burnout_effect_frames_left_, debug_img};
            }
        }

        if (!masks.valid || masks.size != gray.size())
        {
            if (debug && !debug_img.empty() && !is_1p_)
            {
                cv::flip(debug_img, debug_img, 1);
            }
            return {last_valid_gauge_, last_valid_ratios_, last_valid_burnout_, true, 0, debug_img};
        }

        // 6本ゲージ読み取り：各ブロックの枠線内の明るさを計算
        std::vector<double> ratios(num_blocks_, 0.0);
        double raw_total = 0.0;
        for (int i = 0; i < num_blocks_; ++i)
        {
            double r = compute_masked_ratio(
                gray, masks.block_inner_masks[i], INNER_LIT_THRESH, masks.block_max_pixels[i]);
            if (r < 0.02)
                r = 0.0;
            else if (r > 0.98)
                r = 1.0;
            ratios[i] = std::round(r * 100.0) / 100.0;
            raw_total += ratios[i];
        }

        extra.gauge_history.push_back(raw_total);
        if (static_cast<int>(extra.gauge_history.size()) > smoothing_window_)
        {
            extra.gauge_history.erase(extra.gauge_history.begin());
        }
        double smoothed_total = std::accumulate(extra.gauge_history.begin(), extra.gauge_history.end(), 0.0) /
                                static_cast<double>(extra.gauge_history.size());
        smoothed_total = std::clamp(smoothed_total, 0.0, static_cast<double>(num_blocks_));

        if (std::abs(smoothed_total - last_valid_gauge_) < gauge_deadband_)
        {
            smoothed_total = last_valid_gauge_;
            ratios = last_valid_ratios_;
        }

        bool is_burnout = false;
        if (smoothed_total >= static_cast<double>(num_blocks_) - 0.05)
        {
            is_burnout = false;
        }
        else if (last_valid_burnout_ && border_vis < BURNOUT_BORDER_THRESH && center_bar_ratio >= 0.15)
        {
            is_burnout = true;
        }

        // バーンアウト解除時は満タン(6.0)にリセット
        if (last_valid_burnout_ && !is_burnout)
        {
            smoothed_total = static_cast<double>(num_blocks_);
            extra.gauge_history.clear();
            extra.gauge_history.push_back(static_cast<double>(num_blocks_));
        }

        last_valid_gauge_ = std::round(smoothed_total * 100.0) / 100.0;
        last_valid_ratios_ = ratios;
        last_valid_burnout_ = is_burnout;

        if (debug && !debug_img.empty() && is_1p_)
        {
            cv::Mat overlay = cv::Mat::zeros(debug_img.size(), CV_8UC3);
            cv::Mat border_bgr, inner_bgr;
            cv::cvtColor(masks.border_mask, border_bgr, cv::COLOR_GRAY2BGR);
            cv::cvtColor(masks.inner_mask, inner_bgr, cv::COLOR_GRAY2BGR);
            cv::addWeighted(border_bgr, 0.4, inner_bgr, 0.2, 0.0, overlay);
            cv::addWeighted(debug_img, 0.7, overlay, 0.3, 0.0, debug_img);

            // 6ブロックの境界に平行四辺形と番号を描画（視覚確認用）
            const cv::Scalar block_colors[6] = {
                cv::Scalar(0, 255, 0),   // ブロック1: 緑
                cv::Scalar(0, 255, 255), // ブロック2: 黄
                cv::Scalar(0, 165, 255), // ブロック3: オレンジ
                cv::Scalar(0, 0, 255),   // ブロック4: 赤
                cv::Scalar(255, 0, 255), // ブロック5: マゼンタ
                cv::Scalar(255, 255, 0), // ブロック6: シアン
            };
            for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
            {
                if (masks.block_outer_masks[i].empty())
                    continue;

                // 外枠マスクから輪郭を抽出（実際の枠線に合わせて描画）
                std::vector<std::vector<cv::Point>> contours;
                cv::findContours(masks.block_outer_masks[i], contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                if (contours.empty())
                    continue;

                // 最大の輪郭を選択
                auto max_contour = std::max_element(contours.begin(), contours.end(),
                                                    [](const std::vector<cv::Point> &a, const std::vector<cv::Point> &b)
                                                    {
                                                        return cv::contourArea(a) < cv::contourArea(b);
                                                    });

                // 平行四辺形の境界線を描画
                cv::drawContours(debug_img, std::vector<std::vector<cv::Point>>{*max_contour}, 0, block_colors[i], 2);

                // 輪郭の重心付近に番号を描画
                cv::Moments mu = cv::moments(*max_contour);
                if (mu.m00 != 0)
                {
                    cv::Point center(static_cast<int>(mu.m10 / mu.m00), static_cast<int>(mu.m01 / mu.m00));
                    cv::putText(debug_img, std::to_string(i + 1),
                                center + cv::Point(-5, 5),
                                cv::FONT_HERSHEY_SIMPLEX, 0.5, block_colors[i], 1, cv::LINE_AA);
                }
            }
        }

        // バーンアウトトリガー：burnout_window.update で管理

        return {last_valid_gauge_, last_valid_ratios_, last_valid_burnout_, false, burnout_effect_frames_left_, debug_img};
    }

    void DriveGaugeDetectorImpl::resetCache(double initial_gauge)
    {
        last_valid_gauge_ = initial_gauge;
        last_valid_ratios_.assign(num_blocks_, initial_gauge / num_blocks_);
        last_valid_burnout_ = false;
        burnout_effect_frames_left_ = 0;
        ImplExtraState &extra = get_extra_state(this);
        extra.gauge_history.clear();
        extra.burnout_window = BurnoutWindowState{};
    }

    DriveGaugeDetector::DriveGaugeDetector()
        : p1_detector_(std::make_unique<DriveGaugeDetectorImpl>(true, NUM_DRIVE_BLOCKS)),
          p2_detector_(std::make_unique<DriveGaugeDetectorImpl>(false, NUM_DRIVE_BLOCKS)),
          config_(DriveGaugeConfig{})
    {
    }

    DriveGaugeDetector::~DriveGaugeDetector() = default;

    void DriveGaugeDetector::set_config(const DriveGaugeConfig &cfg)
    {
        config_ = cfg;
        p1_detector_->set_smoothing_params(cfg.gauge_deadband, cfg.smoothing_window);
        p2_detector_->set_smoothing_params(cfg.gauge_deadband, cfg.smoothing_window);
    }

    void DriveGaugeDetectorImpl::set_smoothing_params(double deadband, int window)
    {
        gauge_deadband_ = deadband;
        smoothing_window_ = window;
    }

    void DriveGaugeDetector::set_save_debug_roi(bool enable)
    {
        save_debug_roi_ = enable;
    }

    void DriveGaugeDetector::reset()
    {
        p1_detector_->resetCache(6.0);
        p2_detector_->resetCache(6.0);
    }

    bool DriveGaugeDetector::initialize(const std::string &template_pack_path)
    {
        std::string p1_path = template_pack_path + "/anchor/upper_p1_full_drive.png";
        std::string p2_path = template_pack_path + "/anchor/upper_p2_full_drive.png";

        cv::Mat p1_master = cv::imread(p1_path, cv::IMREAD_COLOR);
        cv::Mat p2_master = cv::imread(p2_path, cv::IMREAD_COLOR);

        if (p1_master.empty() || p2_master.empty())
        {
            std::cerr << "[DriveGauge] Master images missing under " << template_pack_path << "/anchor/" << std::endl;
            return false;
        }

        config_.gauge_width = p1_master.cols;
        config_.gauge_height = p1_master.rows;

        GaugeMaskSet p1_masks = build_masks_from_master(p1_master, false);
        GaugeMaskSet p2_masks = build_masks_from_master(p2_master, true);

        if (!p1_masks.valid || !p2_masks.valid)
        {
            std::cerr << "[DriveGauge] Failed to extract 6 block masks from master images." << std::endl;
            return false;
        }

        attach_masks(p1_detector_.get(), p1_masks);
        attach_masks(p2_detector_.get(), p2_masks);
        reset();

        std::cout << "[DriveGauge] Initialized mask-based detector: "
                  << config_.gauge_width << "x" << config_.gauge_height
                  << " P1_N_max=" << p1_masks.total_max_pixels
                  << " P2_N_max=" << p2_masks.total_max_pixels << std::endl;
        return true;
    }

    void DriveGaugeDetector::detect(const cv::Mat &normalized_frame,
                                    int current_frame,
                                    int top_y,
                                    DriveGaugeReading &out_p1,
                                    DriveGaugeReading &out_p2)
    {
        (void)current_frame;
        out_p1 = DriveGaugeReading{};
        out_p2 = DriveGaugeReading{};

        int p1_x = hud_offset::TIMER_TOP_X + hud_offset::DRIVE_GAUGE_P1;
        int p2_x = hud_offset::TIMER_TOP_X + hud_offset::DRIVE_GAUGE_P2;
        int drive_y = top_y + hud_offset::DRIVE_GAUGE_Y;
        int drive_w = config_.gauge_width;
        int drive_h = config_.gauge_height;

        if (p1_x < 0 || p1_x + drive_w > normalized_frame.cols ||
            p2_x < 0 || p2_x + drive_w > normalized_frame.cols ||
            drive_y < 0 || drive_y + drive_h > normalized_frame.rows)
        {
            std::cerr << "[DriveGauge] ROI out of bounds: p1_x=" << p1_x
                      << " p2_x=" << p2_x << " drive_y=" << drive_y << std::endl;
            return;
        }

        cv::Mat p1_roi = normalized_frame(cv::Rect(p1_x, drive_y, drive_w, drive_h));
        cv::Mat p2_roi = normalized_frame(cv::Rect(p2_x, drive_y, drive_w, drive_h));

        GaugeAnalysisResult p1_result = p1_detector_->analyzeGauge(p1_roi, true, current_frame);
        GaugeAnalysisResult p2_result = p2_detector_->analyzeGauge(p2_roi, true, current_frame);

        for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
        {
            out_p1.blocks[i].value = (i < static_cast<int>(p1_result.block_ratios.size())) ? p1_result.block_ratios[i] : 0.0;
            out_p1.blocks[i].confidence = out_p1.blocks[i].value > 0.0 ? 1.0 : 0.0;
            out_p1.blocks[i].occluded = p1_result.is_occluded;

            out_p2.blocks[i].value = (i < static_cast<int>(p2_result.block_ratios.size())) ? p2_result.block_ratios[i] : 0.0;
            out_p2.blocks[i].confidence = out_p2.blocks[i].value > 0.0 ? 1.0 : 0.0;
            out_p2.blocks[i].occluded = p2_result.is_occluded;
        }

        out_p1.total_value = p1_result.total_gauge;
        out_p2.total_value = p2_result.total_gauge;

        out_p1.filled_blocks = 0;
        out_p2.filled_blocks = 0;
        for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
        {
            if (out_p1.blocks[i].value > 0.95)
                out_p1.filled_blocks++;
            if (out_p2.blocks[i].value > 0.95)
                out_p2.filled_blocks++;
        }

        out_p1.burnout = p1_result.is_burnout;
        out_p1.burnout_active = p1_result.is_burnout;
        out_p1.burnout_frame_counter = p1_result.burnout_frames_remaining;
        out_p1.burnout_gauge_value = p1_result.total_gauge / NUM_DRIVE_BLOCKS;

        out_p2.burnout = p2_result.is_burnout;
        out_p2.burnout_active = p2_result.is_burnout;
        out_p2.burnout_frame_counter = p2_result.burnout_frames_remaining;
        out_p2.burnout_gauge_value = p2_result.total_gauge / NUM_DRIVE_BLOCKS;

        out_p1.drive_low = (out_p1.filled_blocks <= config_.low_drive_threshold_blocks);
        out_p2.drive_low = (out_p2.filled_blocks <= config_.low_drive_threshold_blocks);

        // デバッグ ROI 画像の保存 (ブロック境界線入り)
        if (save_debug_roi_)
        {
            if (!p1_result.debug_img.empty())
            {
                std::string path = "C:\\Users\\aquab\\AppData\\Local\\Temp\\st6-trainer\\dg_debug_p1_f" +
                                   std::to_string(current_frame) + ".png";
                cv::imwrite(path, p1_result.debug_img);
                last_debug_p1_ = p1_result.debug_img.clone();
            }
            if (!p2_result.debug_img.empty())
            {
                std::string path = "C:\\Users\\aquab\\AppData\\Local\\Temp\\st6-trainer\\dg_debug_p2_f" +
                                   std::to_string(current_frame) + ".png";
                cv::imwrite(path, p2_result.debug_img);
                last_debug_p2_ = p2_result.debug_img.clone();
            }
        }
    }

} // namespace st6
