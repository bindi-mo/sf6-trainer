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
        constexpr float MASTER_BINARY_THRESH = 110.0f;
        constexpr float BORDER_LIT_THRESH = 95.0f;
        constexpr float INNER_LIT_THRESH = 70.0f;
        constexpr float CENTER_BAR_LIT_THRESH = 100.0f;
        constexpr double OCCLUDED_BORDER_THRESH = 0.20;
        // バーストエフェクトは表示フレーム上は進入フレームを含む35フレーム（仕様の34F経過後に回復バー開始）
        constexpr int BURST_DISPLAY_FRAMES = 35;
        // 回復バーは単調増加しかしないため、1フレームあたりの増加を小さく制限して外れ値を抑える
        constexpr double RECOVERY_MAX_STEP_PER_FRAME = 0.0015;
        constexpr double RECOVERY_SMOOTH_ALPHA = 0.25;

        struct EmptyDetection
        {
            bool detected = false;
            int yellow_pixels = 0;
            float span_x_norm = 0.0f;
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
                const uchar *row = roi.ptr<uchar>(y);
                for (int x = 0; x < roi.cols; ++x)
                {
                    const uchar *px = row + x * 3;
                    const int b = px[0];
                    const int g = px[1];
                    const int r = px[2];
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
            // 事前計算した非ゼロ画素オフセット（行優先のフラット番号）
            std::vector<int> border_pixel_offsets;
            std::vector<int> top_border_pixel_offsets;
            int top_border_pixels = 0;
            std::array<std::vector<int>, NUM_DRIVE_BLOCKS> block_inner_pixel_offsets;
        };

        struct ImplExtraState
        {
            GaugeMaskSet masks;
            std::vector<double> gauge_history;
            cv::Mat gray;
            cv::Mat p2_gray_flipped;
            cv::Mat recovery_mask;
            cv::Size recovery_mask_size;
            int recovery_mask_pixels = 0;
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

            auto collect_pixel_offsets = [](const cv::Mat &mask, int max_rows,
                                            std::vector<int> &out) {
                out.clear();
                const int width = mask.cols;
                const int rows = std::min(mask.rows, max_rows);
                for (int y = 0; y < rows; ++y)
                {
                    const uchar *row = mask.ptr<uchar>(y);
                    for (int x = 0; x < width; ++x)
                    {
                        if (row[x] != 0)
                            out.push_back(y * width + x);
                    }
                }
            };

            collect_pixel_offsets(masks.border_mask, masks.border_mask.rows,
                                  masks.border_pixel_offsets);
            const int top_rows = std::max(1, static_cast<int>(work.rows * 0.40));
            collect_pixel_offsets(masks.border_mask, top_rows,
                                  masks.top_border_pixel_offsets);
            masks.top_border_pixels = static_cast<int>(masks.top_border_pixel_offsets.size());
            for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
            {
                collect_pixel_offsets(masks.block_inner_masks[i], masks.block_inner_masks[i].rows,
                                      masks.block_inner_pixel_offsets[i]);
            }
            return masks;
        }

        int count_lit_pixels(const cv::Mat &gray, const std::vector<int> &offsets, int threshold)
        {
            if (gray.empty() || offsets.empty())
                return 0;
            int count = 0;
            if (gray.isContinuous())
            {
                const uchar *base = gray.ptr<uchar>(0);
                for (int idx : offsets)
                {
                    if (base[idx] > threshold)
                        ++count;
                }
            }
            else
            {
                const int width = gray.cols;
                for (int idx : offsets)
                {
                    const int y = idx / width;
                    const int x = idx - y * width;
                    if (gray.ptr<uchar>(y)[x] > threshold)
                        ++count;
                }
            }
            return count;
        }

        double compute_masked_ratio_pixels(const cv::Mat &gray,
                                           const std::vector<int> &offsets,
                                           int denom,
                                           int threshold)
        {
            if (gray.empty() || offsets.empty() || denom <= 0)
                return 0.0;
            const int count = count_lit_pixels(gray, offsets, threshold);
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
          burnout_state_(BurnoutState::NORMAL),
          burnout_effect_frames_left_(0)
    {
        (void)get_extra_state(this);

#ifdef SCANNER_DEBUG
        debug_frame_start_ = 0;
        debug_frame_range_ = 0;
#endif
    }

    GaugeAnalysisResult DriveGaugeDetectorImpl::analyzeGauge(const cv::Mat &roi_bgr, int current_frame)
    {
        if (roi_bgr.empty())
        {
            throw std::invalid_argument("Input ROI is empty.");
        }

        ImplExtraState &extra = get_extra_state(this);
        const GaugeMaskSet &masks = extra.masks;

        cv::Mat gray;
        cv::cvtColor(roi_bgr, extra.gray, cv::COLOR_BGR2GRAY);
        if (is_1p_)
        {
            gray = extra.gray;
        }
        else
        {
            // P2はP1と同じ向きに揃える（マスクも反転済み）
            cv::flip(extra.gray, extra.p2_gray_flipped, 1);
            gray = extra.p2_gray_flipped;
        }
        cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0);

#ifdef SCANNER_DEBUG
        cv::Mat debug_img;
        if (is_1p_)
            debug_img = roi_bgr.clone();
        else
            cv::flip(roi_bgr, debug_img, 1);
#endif

        // 黄色画素数と水平スパンは左右反転で不変のため、元のROIをそのまま走査する
        const EmptyDetection empty_detection = detect_empty_roi(roi_bgr, !is_1p_);

        // 枠線の視認性を先に計算（バーンアウト判定の基準に使用）
        double border_vis = 0.0;
        if (masks.size == gray.size() && !masks.border_pixel_offsets.empty() &&
            masks.border_pixels > 0)
        {
            border_vis = compute_masked_ratio_pixels(
                gray, masks.border_pixel_offsets, masks.border_pixels,
                static_cast<int>(BORDER_LIT_THRESH));
        }

        // 診断用: 上部枠のみの可視率（通常6ブロックは上部まで点灯、回復バーは下部のみ）
        double top_border_vis = 0.0;
        if (masks.size == gray.size() && masks.top_border_pixels > 0)
        {
            const int count = count_lit_pixels(gray, masks.top_border_pixel_offsets,
                                               static_cast<int>(BORDER_LIT_THRESH));
            top_border_vis = static_cast<double>(count) / static_cast<double>(masks.top_border_pixels);
        }

        // 診断用: 通常6ブロックの各充填率
        double diag_blocks[NUM_DRIVE_BLOCKS] = {0, 0, 0, 0, 0, 0};
        if (masks.valid && masks.size == gray.size())
        {
            for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
            {
                diag_blocks[i] = compute_masked_ratio_pixels(
                    gray, masks.block_inner_pixel_offsets[i], masks.block_max_pixels[i],
                    static_cast<int>(INNER_LIT_THRESH));
            }
        }

        // 6本ゲージ用の中心バー矩形
        cv::Rect center_roi(
            static_cast<int>(gray.cols * 0.10),
            static_cast<int>(gray.rows * 0.42),
            std::max(1, static_cast<int>(gray.cols * 0.80)),
            std::max(1, static_cast<int>(gray.rows * 0.16)));
        int center_lit_pixels = 0;
        if (center_roi.x >= 0 && center_roi.y >= 0 &&
            center_roi.x + center_roi.width <= gray.cols &&
            center_roi.y + center_roi.height <= gray.rows)
        {
            const int center_thresh = static_cast<int>(CENTER_BAR_LIT_THRESH);
            for (int y = 0; y < center_roi.height; ++y)
            {
                const uchar *row = gray.ptr<uchar>(center_roi.y + y) + center_roi.x;
                for (int x = 0; x < center_roi.width; ++x)
                {
                    if (row[x] > center_thresh)
                        ++center_lit_pixels;
                }
            }
        }
        double center_bar_ratio = static_cast<double>(center_lit_pixels) /
                                  static_cast<double>(std::max(1, center_roi.area()));

        // バーンアウト中の1本ゲージ用ROI（平行四辺形マスク適用）
        int recovery_roi_w = std::min(322, gray.cols);
        int recovery_roi_h = std::min(14, gray.rows);
        cv::Rect recovery_roi(
            std::max(0, gray.cols - recovery_roi_w - 11),
            std::min(static_cast<int>(gray.rows * 0.85) - 1, gray.rows - recovery_roi_h - 1), // 下付き（y=0.85、範囲外防止）
            recovery_roi_w,
            recovery_roi_h);

        // 平行四辺形マスク（\」向き、左上から右下へ下がる）をサイズごとにキャッシュ
        constexpr int slant = 9;
        if (extra.recovery_mask.empty() ||
            extra.recovery_mask_size != cv::Size(recovery_roi_w, recovery_roi_h))
        {
            std::vector<cv::Point> parallelogram_mask_pts = {
                cv::Point(0, 0),
                cv::Point(recovery_roi_w, 0),
                cv::Point(recovery_roi_w + slant, recovery_roi_h),
                cv::Point(slant, recovery_roi_h)};
            extra.recovery_mask = cv::Mat::zeros(recovery_roi_h, recovery_roi_w, CV_8U);
            cv::fillPoly(extra.recovery_mask,
                         std::vector<std::vector<cv::Point>>{parallelogram_mask_pts},
                         cv::Scalar(255));
            extra.recovery_mask_size = cv::Size(recovery_roi_w, recovery_roi_h);
            extra.recovery_mask_pixels = cv::countNonZero(extra.recovery_mask);
        }
        const cv::Mat &mask = extra.recovery_mask;

        // ROI内を2値化し、平行四辺形マスクを適用
        // バーンアウトゲージは白枠で中が #7f7f7f（グレー127）のため、127 付近を検出（白枠255を除外）
        // 塗りつぶし率を測定（白ピクセル数 / マスク領域の総ピクセル数）
        int total_white_pixels = 0;
        const int total_mask_pixels = extra.recovery_mask_pixels;
        if (recovery_roi.x >= 0 && recovery_roi.y >= 0 &&
            recovery_roi.x + recovery_roi.width <= gray.cols &&
            recovery_roi.y + recovery_roi.height <= gray.rows &&
            mask.cols == recovery_roi.width && mask.rows == recovery_roi.height)
        {
            for (int y = 0; y < recovery_roi_h; ++y)
            {
                const uchar *row = gray.ptr<uchar>(recovery_roi.y + y) + recovery_roi.x;
                const uchar *mask_row = mask.ptr<uchar>(y);
                for (int x = 0; x < recovery_roi_w; ++x)
                {
                    if (mask_row[x] != 0)
                    {
                        const int v = row[x];
                        if (v >= 80 && v <= 180)
                            ++total_white_pixels;
                    }
                }
            }
        }
        double recovery_bar_ratio = (total_mask_pixels > 0)
                                        ? static_cast<double>(total_white_pixels) /
                                              static_cast<double>(total_mask_pixels)
                                        : 0.0;

#ifdef SCANNER_DEBUG
        // 診断/改善用: 右端（中央側）から連続して塗られている幅の比率
        double recov_contig_ratio = 0.0;
        {
            const int w = recovery_roi.width;
            const int h = recovery_roi.height;
            std::vector<double> col_ratio(w, 0.0);
            if (mask.cols == w && mask.rows == h &&
                recovery_roi.x >= 0 && recovery_roi.y >= 0 &&
                recovery_roi.x + w <= gray.cols && recovery_roi.y + h <= gray.rows)
            {
                for (int x = 0; x < w; ++x)
                {
                    int m = 0, l = 0;
                    for (int y = 0; y < h; ++y)
                    {
                        if (mask.at<uchar>(y, x) != 0)
                        {
                            ++m;
                            const int v = gray.at<uchar>(recovery_roi.y + y, recovery_roi.x + x);
                            if (v >= 80 && v <= 180)
                                ++l;
                        }
                    }
                    col_ratio[x] = (m > 0) ? static_cast<double>(l) / static_cast<double>(m) : 0.0;
                }
            }
            int right = w - 1;
            while (right >= 0 && col_ratio[right] < 0.35)
                --right;
            if (right >= 0)
            {
                int left = right;
                int gap = 0;
                for (int x = right; x >= 0; --x)
                {
                    if (col_ratio[x] >= 0.35)
                    {
                        left = x;
                        gap = 0;
                    }
                    else
                    {
                        ++gap;
                        if (gap > 2)
                            break;
                    }
                }
                recov_contig_ratio = static_cast<double>(right - left + 1) / static_cast<double>(w);
            }
        }

        cv::Mat lap;
        cv::Laplacian(gray, lap, CV_32F);
        cv::Scalar lap_mean, lap_std;
        cv::meanStdDev(lap, lap_mean, lap_std);
        double edge_std = lap_std[0];

        // 枠線が見えなくなっているか（デバッグ表示用）
        const bool border_lost = border_vis < OCCLUDED_BORDER_THRESH;
#endif

        // ブロック比率の正規化（構造整合性チェック用）
        auto normalize_block = [](double v) -> double
        {
            if (v < 0.06)
                return 0.0;
            if (v > 0.94)
                return 1.0;
            return v;
        };
        double norm_blocks[NUM_DRIVE_BLOCKS];
        for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
        {
            norm_blocks[i] = normalize_block(diag_blocks[i]);
        }

        // バーンアウト状態マシン：状態遷移
        // 1) NORMAL -> BURNOUT:
        //    バーストエフェクト（全ブロック・枠線が一斉に白く発光し、1本バーが中央付近に現れる）
        //    の特徴的な構造と、直前の低ゲージ履歴を条件にする。
        //    キャラ被りによる枠線・中央バーの一時的な低下だけでは遷移しない。
        const bool prev_border_low_for_burst = prev_border_vis_ < 0.60;
        prev_border_vis_ = border_vis;

        const bool burst_flash =
            border_vis >= 0.90 &&
            top_border_vis >= 0.90 &&
            center_bar_ratio >= 0.90 &&
            recovery_bar_ratio >= 0.15 && recovery_bar_ratio <= 0.55 &&
            empty_detection.yellow_pixels >= 80 &&
            prev_border_low_for_burst &&
            frames_since_low_gauge_ <= 90;

        // 2) BURNOUT -> NORMAL:
        //    バースト終了後の回復バーから通常6ブロックへの復帰は、
        //    右側（中央側）ブロックから一斉に点灯するワイプパターン、または
        //    6ブロック全体＋上部枠の完全復帰で判定する。
        //    回復中のキャラ被りで枠線・中央バーが一時的に上がるだけでは復帰しない。
        const bool right_wipe_restore =
            top_border_vis >= 0.75 &&
            norm_blocks[2] >= 0.85 && norm_blocks[3] >= 0.85 &&
            norm_blocks[4] >= 0.85 && norm_blocks[5] >= 0.85 &&
            norm_blocks[0] <= 0.55 && norm_blocks[1] <= 0.60 &&
            empty_detection.yellow_pixels >= 40;
        const double min_norm_block = *std::min_element(norm_blocks, norm_blocks + NUM_DRIVE_BLOCKS);
        const bool full_restore =
            min_norm_block >= 0.88 &&
            top_border_vis >= 0.85 &&
            border_vis >= 0.80 &&
            center_bar_ratio >= 0.50;

        bool exited_burnout = false;
        if (burnout_state_ == BurnoutState::NORMAL)
        {
            if (burst_flash)
            {
                burnout_state_ = BurnoutState::BURNOUT;
                // 進入フレームを含む35表示フレームをバーストとして扱う
                burnout_effect_frames_left_ = BURST_DISPLAY_FRAMES;
                recovery_estimate_ = -1.0;
                frames_since_low_gauge_ = 1000000;
                occlusion_hold_frames_ = 0;
                extra.gauge_history.clear();
                last_valid_gauge_ = 0.0;
                last_valid_ratios_.assign(num_blocks_, 0.0);
            }
        }
        else if (burnout_state_ == BurnoutState::BURNOUT &&
                 burnout_effect_frames_left_ <= 0 &&
                 (right_wipe_restore || full_restore))
        {
            burnout_state_ = BurnoutState::NORMAL;
            burnout_effect_frames_left_ = 0;
            recovery_estimate_ = -1.0;
            frames_since_low_gauge_ = 1000000;
            occlusion_hold_frames_ = 0;
            extra.gauge_history.clear();
            last_valid_gauge_ = static_cast<double>(num_blocks_);
            last_valid_ratios_.assign(num_blocks_, 1.0);
            exited_burnout = true;
        }

#ifdef SCANNER_DEBUG
        {
            bool in_range = (debug_frame_start_ > 0 && debug_frame_range_ > 0) &&
                            (current_frame >= debug_frame_start_ && current_frame <= (debug_frame_start_ + debug_frame_range_));
            if (in_range)
            {
                const char *tag = is_1p_ ? "P1" : "P2";
                std::cout << "[DG_DEBUG] " << tag << " (" << (current_frame + 1) << "F)"
                          << " border_vis=" << border_vis
                          << " top_border=" << top_border_vis
                          << " center_bar=" << center_bar_ratio
                          << " recovery_bar=" << recovery_bar_ratio
                          << " recov_contig=" << recov_contig_ratio
                          << " edge_std=" << edge_std
                          << " last_g=" << last_valid_gauge_
                          << " bo=" << (burnout_state_ == BurnoutState::BURNOUT ? 1 : 0)
                          << " border_lost=" << border_lost
                          << " detected=" << empty_detection.detected
                          << " yellow_pixels=" << empty_detection.yellow_pixels
                          << " blocks=" << diag_blocks[0] << "," << diag_blocks[1] << "," << diag_blocks[2]
                          << "," << diag_blocks[3] << "," << diag_blocks[4] << "," << diag_blocks[5]
                          << std::endl;
            }
        }
#endif

        // バーンアウト中の1本ゲージ検出モード（1本連続バー）
        if (burnout_state_ == BurnoutState::BURNOUT)
        {
            if (burnout_effect_frames_left_ > 0)
            {
                // バーストエフェクト期間中はゲージ量を0.0として扱う
                burnout_effect_frames_left_--;
                std::vector<double> ratios(num_blocks_, 0.0);
                extra.gauge_history.clear();
                last_valid_gauge_ = 0.0;
                last_valid_ratios_ = ratios;
                return {0.0, ratios, true, false, burnout_effect_frames_left_};
            }

            // 一本連続バー（バーンアウト中またはスタン期間中）の幅からゲージ量を計算。
            // 回復バーは時間とともに単調増加するため、1フレームの小さな変化だけを採用し、
            // キャラ被り等によるスパイクや減少を無視する。
            const double measured = std::clamp(recovery_bar_ratio, 0.0, 1.0);
            if (recovery_estimate_ < 0.0)
            {
                recovery_estimate_ = measured;
            }
            else if (measured > recovery_estimate_ &&
                     (measured - recovery_estimate_) <= 0.05)
            {
                double step = (measured - recovery_estimate_) * RECOVERY_SMOOTH_ALPHA;
                step = std::min(step, RECOVERY_MAX_STEP_PER_FRAME);
                recovery_estimate_ += step;
            }

            double recovery_total = std::clamp(recovery_estimate_ * 6.0, 0.0, static_cast<double>(num_blocks_));
            recovery_total = std::round(recovery_total * 100.0) / 100.0;

            std::vector<double> ratios(num_blocks_, recovery_total / static_cast<double>(num_blocks_));
            for (int i = 0; i < num_blocks_; ++i)
            {
                ratios[i] = std::round(ratios[i] * 100.0) / 100.0;
            }

            last_valid_gauge_ = recovery_total;
            last_valid_ratios_ = ratios;
            // バーンアウト状態を維持（1本ゲージ検出ブロックに入り続ける）
            extra.gauge_history.clear();
            extra.gauge_history.push_back(recovery_total);

#ifdef SCANNER_DEBUG
            if (!is_1p_)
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

            // デバッグ ROI 画像の保存 (ブロック境界線入り)
            if (save_debug_roi_)
            {
                std::string p = is_1p_ ? "p1" : "p2";
                std::string path = "C:\\Users\\aquab\\AppData\\Local\\Temp\\st6-trainer\\dg_" + p + "_f" +
                                   std::to_string(current_frame) + ".png";
                cv::imwrite(path, debug_img);
            }
#endif
            return {recovery_total, ratios, true, false, 0};
        }

        if (exited_burnout)
        {
            return {last_valid_gauge_, last_valid_ratios_, false, false, 0};
        }

        if (!masks.valid || masks.size != gray.size())
        {
#ifdef SCANNER_DEBUG
            if (!is_1p_)
            {
                cv::flip(debug_img, debug_img, 1);
            }
#endif
            return {last_valid_gauge_, last_valid_ratios_, false, true, 0};
        }

        // 6本ゲージ読み取り：各ブロックの枠線内の明るさを計算
        std::vector<double> ratios(num_blocks_, 0.0);
        double raw_total = 0.0;
        for (int i = 0; i < num_blocks_; ++i)
        {
            double r = diag_blocks[i];
            if (r < 0.02)
                r = 0.0;
            else if (r > 0.98)
                r = 1.0;
            ratios[i] = std::round(r * 100.0) / 100.0;
            raw_total += ratios[i];
        }

        // 遮蔽・構造不整合の検出:
        // 正常な6ブロック表示は中心側（index 0）から外側へ単調に減少し、
        // 部分点灯ブロックは最大1個である。キャラ被りでブロックの点灯順が崩れたり
        // 複数ブロックが中途半端に点灯したフレームは信頼できないものとして前回値を保持する。
        bool pattern_violation = false;
        int partial_count = 0;
        for (int i = 0; i < NUM_DRIVE_BLOCKS; ++i)
        {
            if (norm_blocks[i] > 0.12 && norm_blocks[i] < 0.88)
            {
                partial_count++;
            }
            if (i > 0 && norm_blocks[i] > norm_blocks[i - 1] + 0.15)
            {
                pattern_violation = true;
            }
        }
        const bool abrupt_drop =
            (raw_total < last_valid_gauge_ - 1.5) &&
            (border_vis < 0.30 || center_bar_ratio < 0.12);
        const bool unreliable =
            pattern_violation ||
            partial_count >= 2 ||
            (abrupt_drop && occlusion_hold_frames_ < 15);

        if (unreliable)
        {
            occlusion_hold_frames_++;
            if (frames_since_low_gauge_ < 1000000)
            {
                frames_since_low_gauge_++;
            }
            extra.gauge_history.clear();
            return {last_valid_gauge_, last_valid_ratios_, false, true, 0};
        }
        occlusion_hold_frames_ = 0;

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

        // NORMAL 状態では常に is_burnout = false（バーンアウト状態は
        // 1本ゲージブロック側で true を返すため、ここでは常に false）
        bool is_burnout = false;

        last_valid_gauge_ = std::round(smoothed_total * 100.0) / 100.0;
        last_valid_ratios_ = ratios;

        if (last_valid_gauge_ <= 2.0)
        {
            frames_since_low_gauge_ = 0;
        }
        else if (frames_since_low_gauge_ < 1000000)
        {
            frames_since_low_gauge_++;
        }

#ifdef SCANNER_DEBUG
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
#endif
        return {last_valid_gauge_, last_valid_ratios_, false, false, burnout_effect_frames_left_};
    }

    void DriveGaugeDetectorImpl::resetCache(double initial_gauge)
    {
        last_valid_gauge_ = initial_gauge;
        last_valid_ratios_.assign(num_blocks_, initial_gauge / num_blocks_);
        burnout_state_ = BurnoutState::NORMAL;
        burnout_effect_frames_left_ = 0;
        recovery_estimate_ = -1.0;
        frames_since_low_gauge_ = 1000000;
        occlusion_hold_frames_ = 0;
        prev_border_vis_ = 0.0;
        ImplExtraState &extra = get_extra_state(this);
        extra.gauge_history.clear();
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

#ifdef SCANNER_DEBUG
        if (save_debug_roi_)
        {
            p1_detector_->save_debug_roi_ = true;
            p2_detector_->save_debug_roi_ = true;
        }
#endif

        GaugeAnalysisResult p1_result = p1_detector_->analyzeGauge(p1_roi, current_frame);
        GaugeAnalysisResult p2_result = p2_detector_->analyzeGauge(p2_roi, current_frame);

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
    }

} // namespace st6
