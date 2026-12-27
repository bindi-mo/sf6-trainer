#include "sa_gauge.h"
#include "hud_offset.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cfloat>
#include <filesystem>
#include <iostream>
#include <cmath>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

using namespace cv;

namespace sf6
{

    namespace
    {
        // Sum of products of two uint8 rows. The 76x67 SA number templates keep
        // the total below INT_MAX (76*67*255*255 < 2^31).
#if defined(_M_X64) || defined(__SSE2__)
        inline int dot_u8_row(const uchar *a, const uchar *b, int n)
        {
            __m128i acc = _mm_setzero_si128();
            const __m128i zero = _mm_setzero_si128();
            int c = 0;
            for (; c + 16 <= n; c += 16)
            {
                const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + c));
                const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + c));
                const __m128i alo = _mm_unpacklo_epi8(va, zero);
                const __m128i ahi = _mm_unpackhi_epi8(va, zero);
                const __m128i blo = _mm_unpacklo_epi8(vb, zero);
                const __m128i bhi = _mm_unpackhi_epi8(vb, zero);
                acc = _mm_add_epi32(acc, _mm_madd_epi16(alo, blo));
                acc = _mm_add_epi32(acc, _mm_madd_epi16(ahi, bhi));
            }
            for (; c + 8 <= n; c += 8)
            {
                const __m128i va = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(a + c));
                const __m128i vb = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + c));
                const __m128i alo = _mm_unpacklo_epi8(va, zero);
                const __m128i blo = _mm_unpacklo_epi8(vb, zero);
                acc = _mm_add_epi32(acc, _mm_madd_epi16(alo, blo));
            }
            acc = _mm_add_epi32(acc, _mm_srli_si128(acc, 8));
            acc = _mm_add_epi32(acc, _mm_srli_si128(acc, 4));
            int sum = _mm_cvtsi128_si32(acc);
            for (; c < n; ++c)
                sum += static_cast<int>(a[c]) * static_cast<int>(b[c]);
            return sum;
        }
#else
        inline int dot_u8_row(const uchar *a, const uchar *b, int n)
        {
            int sum = 0;
            for (int c = 0; c < n; ++c)
                sum += static_cast<int>(a[c]) * static_cast<int>(b[c]);
            return sum;
        }
#endif

        constexpr int SA_DEFAULT_WIDTH = 259;
        constexpr int SA_DEFAULT_HEIGHT = 50;
        constexpr float SA_SKEW_SLOPE = 0.727f;
        constexpr double SA_INNER_SPAN = 222.0;
        constexpr int SA_PAD_Y = 7;
        constexpr int SA_INNER_H = 21;

        // Minimum gauge ratio change to update value when unoccluded, suppressing sub-0.006 pixel jitter.
        constexpr double SA_VALUE_DEADBAND = 0.006;

        // Minimum positive gauge ratio delta to arm transition hold during level 1 or 2 transitions.
        constexpr double SA_MIN_GAIN_DELTA = 0.0075;

        struct SaGaugeCalib
        {
            bool calibrated = false;
            float skew_slope = SA_SKEW_SLOPE;
            double full_start_x = 0.0;
            cv::Size size = cv::Size(SA_DEFAULT_WIDTH, SA_DEFAULT_HEIGHT);
        };

        SaGaugeCalib g_sa_calib[2];

        const char *number_template_file(int level)
        {
            switch (level)
            {
            case 0:
                return "lower_sa_number_0.png";
            case 1:
                return "lower_sa_number_1.png";
            case 2:
                return "lower_sa_number_2.png";
            case 3:
                return "lower_sa_number_3.png";
            default:
                return "lower_sa_number_CA.png";
            }
        }

        std::vector<float> compute_sa_color_profile(const cv::Mat &bgr_roi, float slope, bool is_p1)
        {
            const int h = SA_INNER_H;
            const int w = bgr_roi.cols;
            if (bgr_roi.rows < SA_PAD_Y + h)
                return {};

            const int max_shift = static_cast<int>(std::ceil(h * std::abs(slope))) + 2;
            const int prof_w = w - max_shift;
            if (prof_w <= 16)
                return {};

            int row_shift[SA_INNER_H];
            for (int y = 0; y < h; ++y)
                row_shift[y] = static_cast<int>(std::lround(y * slope));

            std::vector<int> score_sum(prof_w, 0);
            for (int y = 0; y < h; ++y)
            {
                const cv::Vec3b *row = bgr_roi.ptr<cv::Vec3b>(SA_PAD_Y + y);
                const int shift = row_shift[y];
                if (is_p1)
                {
                    for (int x = 0; x < prof_w; ++x)
                    {
                        const int sx = std::clamp(x + shift, 0, w - 1);
                        const cv::Vec3b &px = row[sx];
                        const int b = px[0];
                        const int g = px[1];
                        const int r = px[2];
                        const int rg = r - g;
                        const bool washed_out = (b >= 150 && b >= r - 10);
                        if (r >= 85 && rg >= 25 && !washed_out)
                            score_sum[x] += rg;
                    }
                }
                else
                {
                    for (int x = 0; x < prof_w; ++x)
                    {
                        const int sx = std::clamp(x + shift, 0, w - 1);
                        // Equivalent to horizontally flipping the ROI first.
                        const cv::Vec3b &px = row[w - 1 - sx];
                        const int b = px[0];
                        const int g = px[1];
                        const int r = px[2];
                        const int br = b - r;
                        const int bg = b - g;
                        const bool washed_out = (r >= 145 && g >= 145);
                        if (b >= 90 && br >= 26 && bg >= 6 && !washed_out)
                            score_sum[x] += br;
                    }
                }
            }

            std::vector<float> score_prof(prof_w, 0.0f);
            for (int x = 0; x < prof_w; ++x)
                score_prof[x] = static_cast<float>(score_sum[x]) / static_cast<float>(h);

            std::vector<float> smoothed(prof_w, 0.0f);
            for (int x = 0; x < prof_w; ++x)
            {
                float s = 0.0f;
                int cnt = 0;
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int nx = x + dx;
                    if (nx >= 0 && nx < prof_w)
                    {
                        s += score_prof[nx];
                        cnt++;
                    }
                }
                smoothed[x] = (cnt > 0) ? (s / static_cast<float>(cnt)) : 0.0f;
            }
            return smoothed;
        }

        SaGaugeCalib calibrate_sa_master(const cv::Mat &master_bgr, bool flip_horizontal)
        {
            SaGaugeCalib calib;
            if (master_bgr.empty())
                return calib;

            cv::Mat work = master_bgr;
            if (flip_horizontal)
            {
                cv::flip(master_bgr, work, 1);
            }

            calib.skew_slope = SA_SKEW_SLOPE;
            calib.full_start_x = 8.0;
            calib.calibrated = true;
            return calib;
        }

        struct SaFillDetection
        {
            double value = 0.0;
            bool left_occluded = false;
        };

        // Detect SA gauge fill ratio in [0.0, 1.0] from BGR ROI.
        SaFillDetection detect_sa_fill_bgr(const cv::Mat &bgr_roi, bool is_p1)
        {
            SaFillDetection result;
            if (bgr_roi.empty() || bgr_roi.cols < 20 || bgr_roi.rows < 5)
                return result;

            const SaGaugeCalib &calib = g_sa_calib[is_p1 ? 0 : 1];
            std::vector<float> scores = compute_sa_color_profile(bgr_roi, calib.skew_slope, is_p1);

            // Guard against an empty profile before indexing start and end columns.
            int prof_w = static_cast<int>(scores.size());
            if (prof_w < 16)
                return result;

            double start_x = calib.calibrated ? calib.full_start_x : 4.0;
            if (!is_p1)
            {
                start_x += 2.0;
            }

            int s_idx = std::clamp(static_cast<int>(std::lround(start_x)), 0, prof_w - 2);
            int end_offset = is_p1 ? 0 : 2;
            int e_idx = std::clamp(
                s_idx + static_cast<int>(std::lround(SA_INNER_SPAN)) - 1 + end_offset,
                s_idx + 1,
                prof_w - 1);

            // Use a slightly higher threshold for P2 to cut faint blue tail pixels.
            const float active_thresh = is_p1 ? 45.0f : 50.0f;

            // The gauge fills from the anchor side (left for P1, right for P2
            // before mirroring). If fill color only appears well past the start
            // edge, an overlay (e.g. the KO splash) is covering the anchor side.
            constexpr int kMaxStartSearchPx = 24;
            constexpr int kMinVisibleFillRunPx = 8;
            int first_active_x = -1;
            for (int x = s_idx; x <= e_idx; ++x)
            {
                if (scores[x] >= active_thresh)
                {
                    first_active_x = x;
                    break;
                }
            }
            if (first_active_x < 0)
                return result;

            if (first_active_x - s_idx > kMaxStartSearchPx)
            {
                int active_run = 0;
                for (int x = first_active_x; x <= e_idx && scores[x] >= active_thresh; ++x)
                    ++active_run;
                if (active_run >= kMinVisibleFillRunPx)
                    result.left_occluded = true;
                return result;
            }

            const int max_gap = 0;
            const int end_edge_pad = is_p1 ? 0 : 3;
            int last_active_x = -1;
            int gap_count = 0;

            for (int x = first_active_x; x <= e_idx; ++x)
            {
                if (scores[x] >= active_thresh)
                {
                    last_active_x = x;
                    gap_count = 0;
                }
                else if (last_active_x >= 0)
                {
                    gap_count++;
                    if (gap_count > max_gap)
                        break;
                }
            }

            if (last_active_x < s_idx)
                return result;

            // Trim sharp score spikes starting from ~0.818 of inner span.
            int guard_start = s_idx + static_cast<int>(std::lround(SA_INNER_SPAN * 0.818));
            for (int x = std::max(s_idx + 1, guard_start); x <= last_active_x; ++x)
            {
                if (scores[x] - scores[x - 1] >= 3.5f && scores[x] >= 36.0f)
                {
                    last_active_x = x - 1;
                    break;
                }
            }

            while (last_active_x > s_idx && scores[last_active_x] < active_thresh)
            {
                --last_active_x;
            }

            int end_x = std::min(e_idx, last_active_x + end_edge_pad);

            double filled_px = static_cast<double>(end_x - s_idx + 1);
            double ratio = filled_px / SA_INNER_SPAN;
            result.value = std::clamp(ratio, 0.0, 1.0);
            return result;
        }

    } // namespace

    SaGaugeDetector::SaGaugeDetector()
    {
        config_.occluded_threshold = 10;
        config_.min_confidence = 0.3;
        config_.number_threshold = 0.7;
        config_.number_latch_frames = 3;
        config_.ca_level = 4;
        config_.number_roi_pad_x = 8;
        templates_initialized_ = false;

        for (int i = 0; i < 2; i++)
        {
            latch_level_[i] = 0;
            latch_count_[i] = 0;
            prev_value_[i] = 0.0;
            need_number_match_[i] = false;
            number_match_frames_[i] = 0;
            transition_hold_[i] = 0;
            number_match_x_[i] = -1;
        }
    }

    SaGaugeDetector::~SaGaugeDetector() {}

    void SaGaugeDetector::set_config(const SaGaugeConfig &cfg)
    {
        config_ = cfg;
    }

    bool SaGaugeDetector::initialize(const std::string &template_pack_path)
    {
        config_.template_pack_path = template_pack_path;
        number_templates_.clear();
        number_template_stats_.clear();

        auto compute_template_stats = [](const cv::Mat &templ) -> NumberTemplateStats
        {
            NumberTemplateStats stats;
            cv::Scalar tmean, tsdv;
            cv::meanStdDev(templ, tmean, tsdv);
            stats.mean = tmean[0];
            double templNorm = tsdv[0] * tsdv[0];
            stats.flat = templNorm < DBL_EPSILON;
            const double invArea =
                1.0 / (static_cast<double>(templ.rows) * static_cast<double>(templ.cols));
            templNorm = std::sqrt(templNorm);
            templNorm /= std::sqrt(invArea);
            stats.norm = templNorm;
            return stats;
        };

        namespace fs = std::filesystem;
        fs::path anchor_dir = fs::path(template_pack_path) / "anchor";
        if (!fs::exists(anchor_dir))
        {
            std::cerr << "[SaGauge] anchor dir not found: " << anchor_dir.string() << std::endl;
            templates_initialized_ = true;
            return false;
        }

        cv::Mat p1_master = imread((anchor_dir / "lower_p1_full_sa.png").string(), IMREAD_COLOR);
        cv::Mat p2_master = imread((anchor_dir / "lower_p2_full_sa.png").string(), IMREAD_COLOR);
        if (!p1_master.empty())
        {
            g_sa_calib[0] = calibrate_sa_master(p1_master, false);
        }
        if (!p2_master.empty())
        {
            g_sa_calib[1] = calibrate_sa_master(p2_master, true);
        }

        for (int level = 0; level <= 3; level++)
        {
            fs::path p = anchor_dir / number_template_file(level);
            TemplateEntry entry;
            entry.name = number_template_file(level);
            entry.gray_image = imread(p.string(), IMREAD_GRAYSCALE);
            if (entry.gray_image.empty())
            {
                std::cerr << "[SaGauge] Failed to load number template: " << p.string() << std::endl;
                continue;
            }
            // Validate template is grayscale (CV_8UC1)
            if (entry.gray_image.type() != CV_8UC1)
            {
                std::cerr << "[SaGauge] Template is not grayscale: " << p.string()
                          << " type=" << entry.gray_image.type() << std::endl;
                continue;
            }
            number_template_stats_[level] = compute_template_stats(entry.gray_image);
            number_templates_[level] = std::move(entry);
        }

        {
            fs::path p = anchor_dir / number_template_file(config_.ca_level);
            TemplateEntry entry;
            entry.name = number_template_file(config_.ca_level);
            entry.gray_image = imread(p.string(), IMREAD_GRAYSCALE);
            if (entry.gray_image.empty())
            {
                std::cerr << "[SaGauge] Failed to load CA template: " << p.string() << std::endl;
            }
            else
            {
                // Validate template is grayscale (CV_8UC1)
                if (entry.gray_image.type() != CV_8UC1)
                {
                    std::cerr << "[SaGauge] Template is not grayscale: " << p.string()
                              << " type=" << entry.gray_image.type() << std::endl;
                }
                else
                {
                    number_template_stats_[config_.ca_level] = compute_template_stats(entry.gray_image);
                    number_templates_[config_.ca_level] = std::move(entry);
                }
            }
        }

        templates_initialized_ = true;
        std::cout << "[SaGauge] Initialized: " << number_templates_.size() << " number templates"
                  << ", P1 calib=" << g_sa_calib[0].calibrated << " (slope=" << g_sa_calib[0].skew_slope << ")"
                  << ", P2 calib=" << g_sa_calib[1].calibrated << " (slope=" << g_sa_calib[1].skew_slope << ")"
                  << std::endl;
        return !number_templates_.empty();
    }

    void SaGaugeDetector::reset()
    {
        for (int i = 0; i < 2; i++)
        {
            latch_level_[i] = 0;
            latch_count_[i] = 0;
            prev_value_[i] = 0.0;
            need_number_match_[i] = false;
            number_match_frames_[i] = 0;
            transition_hold_[i] = 0;
            number_match_x_[i] = -1;
        }
    }

    int SaGaugeDetector::read_number(const Mat &roi_gray, double &out_conf, int player_index)
    {
        out_conf = 0.0;
        if (!templates_initialized_ || roi_gray.empty() || number_templates_.empty())
            return -1;

        const bool use_row_ncc = (roi_gray.type() == CV_8UC1);
        if (use_row_ncc)
            prepare_number_roi_stats(roi_gray);

        // The SA number is rendered at a nearly fixed horizontal offset in the
        // padded ROI. Search a narrow band around the last successful offset
        // instead of all pad_x*2+1 positions, falling back to the full ROI
        // when the peak lands on the band edge or no template matches.
        constexpr int kSearchRadiusPx = 2;
        int &last_x = number_match_x_[(player_index >= 0 && player_index < 2) ? player_index : 0];
        bool full_search = (last_x < 0);

        int best_level = -1;
        double best_conf = 0.0;
        int best_x = -1;
        bool edge_hit = false;

        auto run_pass = [&](bool full, int &out_level, double &out_best, int &out_x, bool &out_edge)
        {
            out_level = -1;
            out_best = 0.0;
            out_x = -1;
            out_edge = false;

            auto match_one = [&](int level, const Mat &tmpl, int &match_x, double &match_val, bool &is_edge) -> bool
            {
                if (tmpl.empty() || tmpl.cols > roi_gray.cols || tmpl.rows > roi_gray.rows)
                    return false;
                const int max_offset = roi_gray.cols - tmpl.cols;
                int lo = 0;
                int hi = max_offset;
                if (!full)
                {
                    const int center = std::clamp(last_x, 0, max_offset);
                    lo = std::max(0, center - kSearchRadiusPx);
                    hi = std::min(max_offset, center + kSearchRadiusPx);
                }

                if (use_row_ncc && tmpl.type() == CV_8UC1 && tmpl.rows == roi_gray.rows &&
                    static_cast<long long>(tmpl.rows) * tmpl.cols <= 32000)
                {
                    auto sit = number_template_stats_.find(level);
                    if (sit != number_template_stats_.end() &&
                        match_number_template_row(roi_gray, tmpl, sit->second, lo, hi, match_x, match_val))
                    {
                        is_edge = (!full) && ((match_x == lo && lo > 0) || (match_x == hi && hi < max_offset));
                        return true;
                    }
                }

                Mat used_roi = (lo == 0 && hi == max_offset)
                                   ? roi_gray
                                   : roi_gray.colRange(lo, hi + tmpl.cols);
                Mat result;
                matchTemplate(used_roi, tmpl, result, TM_CCOEFF_NORMED);
                double min_val, max_val;
                Point min_loc, max_loc;
                minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);
                match_x = lo + max_loc.x;
                match_val = max_val;
                is_edge = (!full) && ((match_x == lo && lo > 0) || (match_x == hi && hi < max_offset));
                return true;
            };

            for (int level = 3; level >= 0; --level)
            {
                auto it = number_templates_.find(level);
                if (it == number_templates_.end())
                    continue;
                int match_x = -1;
                double match_val = 0.0;
                bool is_edge = false;
                if (!match_one(level, it->second.gray_image, match_x, match_val, is_edge))
                    continue;
                if (match_val > out_best)
                {
                    out_best = match_val;
                    out_level = level;
                    out_x = match_x;
                    out_edge = is_edge;
                }
            }

            auto it_ca = number_templates_.find(config_.ca_level);
            if (it_ca != number_templates_.end())
            {
                int match_x = -1;
                double match_val = 0.0;
                bool is_edge = false;
                if (match_one(config_.ca_level, it_ca->second.gray_image, match_x, match_val, is_edge) &&
                    match_val > out_best)
                {
                    out_best = match_val;
                    out_level = config_.ca_level;
                    out_x = match_x;
                    out_edge = is_edge;
                }
            }
        };

        run_pass(full_search, best_level, best_conf, best_x, edge_hit);
        // A below-threshold reading is normally occlusion, not an offset
        // change, so only an edge peak (possible offset drift) warrants a
        // full-ROI retry. The offset is established by the first full search.
        if (!full_search && edge_hit)
        {
            run_pass(true, best_level, best_conf, best_x, edge_hit);
        }

        out_conf = best_conf;
        if (best_level < 0 || best_conf < config_.number_threshold)
            return -1;

        last_x = best_x;
        return best_level;
    }

    void SaGaugeDetector::prepare_number_roi_stats(const cv::Mat &roi_gray)
    {
        const int h = roi_gray.rows;
        const int w = roi_gray.cols;
        ncc_col_sum_.assign(w, 0.0);
        ncc_col_sq_.assign(w, 0.0);
        for (int y = 0; y < h; ++y)
        {
            const uchar *row = roi_gray.ptr<uchar>(y);
            for (int x = 0; x < w; ++x)
            {
                const double v = static_cast<double>(row[x]);
                ncc_col_sum_[x] += v;
                ncc_col_sq_[x] += v * v;
            }
        }

        ncc_pref_sum_.resize(w + 1);
        ncc_pref_sq_.resize(w + 1);
        ncc_pref_sum_[0] = 0.0;
        ncc_pref_sq_[0] = 0.0;
        double sum = 0.0;
        double sq = 0.0;
        for (int x = 0; x < w; ++x)
        {
            sum += ncc_col_sum_[x];
            sq += ncc_col_sq_[x];
            ncc_pref_sum_[x + 1] = sum;
            ncc_pref_sq_[x + 1] = sq;
        }
    }

    bool SaGaugeDetector::match_number_template_row(const cv::Mat &roi_gray,
                                                    const cv::Mat &tmpl,
                                                    const NumberTemplateStats &stats,
                                                    int lo, int hi,
                                                    int &match_x,
                                                    double &match_val) const
    {
        if (roi_gray.empty() || tmpl.empty() || roi_gray.type() != CV_8UC1 || tmpl.type() != CV_8UC1 ||
            tmpl.rows != roi_gray.rows || tmpl.cols > roi_gray.cols)
            return false;

        const int max_offset = roi_gray.cols - tmpl.cols;
        if (lo < 0 || hi > max_offset || lo > hi ||
            ncc_pref_sum_.size() != static_cast<size_t>(roi_gray.cols + 1) ||
            ncc_pref_sq_.size() != static_cast<size_t>(roi_gray.cols + 1))
            return false;

        if (stats.flat)
        {
            match_x = lo;
            match_val = 1.0;
            return true;
        }

        const int tw = tmpl.cols;
        const int th = tmpl.rows;
        const int area = tw * th;
        const double inv_area = 1.0 / static_cast<double>(area);
        const double mean_t = stats.mean;
        const double templ_norm = stats.norm;
        const size_t img_step = roi_gray.step;
        const size_t tpl_step = tmpl.step;
        const uchar *img_base = roi_gray.ptr<uchar>(0);
        const uchar *tpl_base = tmpl.ptr<uchar>(0);

        float best_val = -FLT_MAX;
        int best_x = lo;

        for (int x = lo; x <= hi; ++x)
        {
            int cross = 0;
            const uchar *ir = img_base + x;
            const uchar *tr = tpl_base;
            for (int y = 0; y < th; ++y)
            {
                cross += dot_u8_row(ir, tr, tw);
                ir += img_step;
                tr += tpl_step;
            }

            const double sum_i = ncc_pref_sum_[x + tw] - ncc_pref_sum_[x];
            const double sum_i2 = ncc_pref_sq_[x + tw] - ncc_pref_sq_[x];
            double num = static_cast<double>(cross) - sum_i * mean_t;
            const double wnd_mean2 = sum_i * sum_i * inv_area;
            const double diff2 = std::max(sum_i2 - wnd_mean2, 0.0);
            double norm;
            if (diff2 <= std::min(0.5, 10.0 * static_cast<double>(FLT_EPSILON) * sum_i2))
                norm = 0.0;
            else
                norm = std::sqrt(diff2) * templ_norm;

            const double abs_num = std::abs(num);
            double value;
            if (abs_num < norm)
                value = num / norm;
            else if (abs_num < norm * 1.125)
                value = (num > 0.0) ? 1.0 : -1.0;
            else
                value = 0.0;

            const float fvalue = static_cast<float>(value);
            if (fvalue > best_val)
            {
                best_val = fvalue;
                best_x = x;
            }
        }

        match_x = best_x;
        match_val = static_cast<double>(best_val);
        return true;
    }

    int SaGaugeDetector::apply_latch(int player_index, int raw_level)
    {
        if (raw_level < 0)
            return latch_level_[player_index];

        if (raw_level == latch_level_[player_index])
        {
            latch_count_[player_index] = 0;
            return latch_level_[player_index];
        }

        // Allow level changes of any magnitude once the new reading is
        // stable for the configured number of frames. Spending SA1/SA2/SA3
        // decreases the stored level by 1-3 at once (e.g. SA2: 3 -> 1), so
        // rejecting jumps larger than one leaves the level stuck forever.
        latch_count_[player_index]++;
        if (latch_count_[player_index] >= config_.number_latch_frames)
        {
            latch_level_[player_index] = raw_level;
            latch_count_[player_index] = 0;
        }
        return latch_level_[player_index];
    }

    void SaGaugeDetector::detect(const Mat &frame,
                                 int bottom_y,
                                 SaGaugeReading &out_p1,
                                 SaGaugeReading &out_p2)
    {
        out_p1 = SaGaugeReading{};
        out_p2 = SaGaugeReading{};

        const Mat &bgr = frame;

        auto clamp_roi_y = [&](int y_start, int y_end)
        {
            y_start = std::max(0, std::min(y_start, frame.rows - 1));
            y_end = std::max(y_start + 1, std::min(y_end, frame.rows));
            return std::make_pair(y_start, y_end);
        };

        int p1_w = (g_sa_calib[0].size.width > 0) ? g_sa_calib[0].size.width : SA_DEFAULT_WIDTH;
        int p1_h = (g_sa_calib[0].size.height > 0) ? g_sa_calib[0].size.height : SA_DEFAULT_HEIGHT;
        int p2_w = (g_sa_calib[1].size.width > 0) ? g_sa_calib[1].size.width : SA_DEFAULT_WIDTH;
        int p2_h = (g_sa_calib[1].size.height > 0) ? g_sa_calib[1].size.height : SA_DEFAULT_HEIGHT;

        // SA Gauge ROI starts at bottom_y (number) + offset
        int gauge_y = bottom_y + hud_offset::SA_GAUGE_Y;
        auto [p1_ys, p1_ye] = clamp_roi_y(gauge_y, gauge_y + p1_h);
        auto [p2_ys, p2_ye] = clamp_roi_y(gauge_y, gauge_y + p2_h);

        int p1_sa_x_start = SA_GAUGE_P1_X;
        int p1_sa_x_end = std::min(p1_sa_x_start + p1_w, frame.cols);
        int p2_sa_x_start = SA_GAUGE_P2_X;
        int p2_sa_x_end = std::min(p2_sa_x_start + p2_w, frame.cols);

        Mat p1_sa_bgr = bgr.rowRange(p1_ys, p1_ye).colRange(p1_sa_x_start, p1_sa_x_end);
        Mat p2_sa_bgr = bgr.rowRange(p2_ys, p2_ye).colRange(p2_sa_x_start, p2_sa_x_end);

        const SaFillDetection p1_fill = detect_sa_fill_bgr(p1_sa_bgr, true);
        const SaFillDetection p2_fill = detect_sa_fill_bgr(p2_sa_bgr, false);
        out_p1.value = p1_fill.value;
        out_p2.value = p2_fill.value;

        auto estimate_confidence = [&](const Mat &roi) -> double
        {
            if (roi.empty())
                return 0.0;
            Scalar mean_s, std_s;
            meanStdDev(roi, mean_s, std_s);
            if (mean_s[0] < 12.0)
                return 0.0;
            if (std_s[0] > 20.0)
                return 1.0;
            if (std_s[0] > 10.0)
                return 0.7;
            if (std_s[0] > 4.0)
                return 0.4;
            return 0.1;
        };

        Mat p1_sa_gray, p2_sa_gray;
        if (!p1_sa_bgr.empty())
            cvtColor(p1_sa_bgr, p1_sa_gray, COLOR_BGR2GRAY);
        if (!p2_sa_bgr.empty())
            cvtColor(p2_sa_bgr, p2_sa_gray, COLOR_BGR2GRAY);
        out_p1.confidence = estimate_confidence(p1_sa_gray);
        out_p2.confidence = estimate_confidence(p2_sa_gray);

        // Number ROI starts at bottom_y
        int num_y = bottom_y;
        auto [num_ys, num_ye] = clamp_roi_y(num_y, num_y + SA_NUMBER_HEIGHT);

        int pad = std::max(0, config_.number_roi_pad_x);
        int p1_num_x_start = std::max(0, SA_NUMBER_P1_X - pad);
        int p1_num_x_end = std::min(frame.cols, SA_NUMBER_P1_X + SA_NUMBER_WIDTH + pad);
        int p2_num_x_start = std::max(0, SA_NUMBER_P2_X - pad);
        int p2_num_x_end = std::min(frame.cols, SA_NUMBER_P2_X + SA_NUMBER_WIDTH + pad);

        int raw_num_p1 = -1, raw_num_p2 = -1;
        double num_conf_p1 = 0.0, num_conf_p2 = 0.0;

        if (p1_num_x_end > p1_num_x_start && num_ye > num_ys)
        {
            Mat p1_num_bgr = bgr.rowRange(num_ys, num_ye).colRange(p1_num_x_start, p1_num_x_end);
            Mat p1_num_roi;
            cvtColor(p1_num_bgr, p1_num_roi, COLOR_BGR2GRAY);
            raw_num_p1 = read_number(p1_num_roi, num_conf_p1, 0);
        }

        if (p2_num_x_end > p2_num_x_start && num_ye > num_ys)
        {
            Mat p2_num_bgr = bgr.rowRange(num_ys, num_ye).colRange(p2_num_x_start, p2_num_x_end);
            Mat p2_num_roi;
            cvtColor(p2_num_bgr, p2_num_roi, COLOR_BGR2GRAY);
            raw_num_p2 = read_number(p2_num_roi, num_conf_p2, 1);
        }

        out_p1.number_conf = num_conf_p1;
        out_p2.number_conf = num_conf_p2;

        const int prev_latch_p1 = latch_level_[0];
        const int prev_latch_p2 = latch_level_[1];

        // A normal level change (SA spend or level-up) legitimately resets the
        // bar, but CA promotion (3 -> CA) keeps the bar full. Only hold a
        // collapse from a substantial fill while the level is unchanged or
        // promoting to CA, filtering overlay/shine glitches without blocking
        // real gauge depletion or latching small effect transients.
        constexpr double kSuddenDropPrevMin = 0.50;
        constexpr double kSuddenDropDelta = 0.30;
        auto is_sudden_occlusion_drop = [&](double new_value, double prev_value,
                                            int raw_num, int latch_level) -> bool
        {
            const bool ca_promotion =
                (raw_num == config_.ca_level && latch_level < config_.ca_level);
            if (!ca_promotion && raw_num >= 0 && raw_num != latch_level)
                return false;
            if (prev_value < kSuddenDropPrevMin)
                return false;
            return (prev_value - new_value) >= kSuddenDropDelta;
        };

        const bool p1_conf_occluded = (out_p1.confidence < config_.min_confidence);
        const bool p2_conf_occluded = (out_p2.confidence < config_.min_confidence);
        bool p1_occluded = p1_conf_occluded || p1_fill.left_occluded;
        bool p2_occluded = p2_conf_occluded || p2_fill.left_occluded;

        if (p1_occluded)
        {
            out_p1.value = prev_value_[0];
        }
        else if (is_sudden_occlusion_drop(out_p1.value, prev_value_[0], raw_num_p1, prev_latch_p1))
        {
            out_p1.value = prev_value_[0];
            p1_occluded = true;
        }
        if (p2_occluded)
        {
            out_p2.value = prev_value_[1];
        }
        else if (is_sudden_occlusion_drop(out_p2.value, prev_value_[1], raw_num_p2, prev_latch_p2))
        {
            out_p2.value = prev_value_[1];
            p2_occluded = true;
        }

        out_p1.occluded = p1_occluded;
        out_p2.occluded = p2_occluded;

        // Hold previous value when unoccluded changes fall within the deadband to avoid 1px-scale noise.
        if (!out_p1.occluded && std::abs(out_p1.value - prev_value_[0]) < SA_VALUE_DEADBAND)
            out_p1.value = prev_value_[0];
        if (!out_p2.occluded && std::abs(out_p2.value - prev_value_[1]) < SA_VALUE_DEADBAND)
            out_p2.value = prev_value_[1];

        double delta_p1 = out_p1.value - prev_value_[0];
        double delta_p2 = out_p2.value - prev_value_[1];

        prev_value_[0] = out_p1.value;
        prev_value_[1] = out_p2.value;

        // Arm an 8-frame hold on gauge gain or rollover at level 1/2 so transient zero reads do not reset level.
        if ((latch_level_[0] == 1 || latch_level_[0] == 2) &&
            (delta_p1 >= SA_MIN_GAIN_DELTA || delta_p1 <= -0.5))
        {
            transition_hold_[0] = 8;
        }
        else if (latch_level_[0] != 1 && latch_level_[0] != 2)
        {
            transition_hold_[0] = 0;
        }
        else if (transition_hold_[0] > 0)
        {
            transition_hold_[0]--;
        }

        if ((latch_level_[1] == 1 || latch_level_[1] == 2) &&
            (delta_p2 >= SA_MIN_GAIN_DELTA || delta_p2 <= -0.5))
        {
            transition_hold_[1] = 8;
        }
        else if (latch_level_[1] != 1 && latch_level_[1] != 2)
        {
            transition_hold_[1] = 0;
        }
        else if (transition_hold_[1] > 0)
        {
            transition_hold_[1]--;
        }

        // Treat low-confidence zero readings as next level during level-up transition.
        int corrected_raw_p1 = raw_num_p1;
        if ((latch_level_[0] == 1 || latch_level_[0] == 2) && raw_num_p1 == 0 &&
            num_conf_p1 < 0.5 && transition_hold_[0] > 0)
        {
            corrected_raw_p1 = latch_level_[0] + 1;
        }

        int corrected_raw_p2 = raw_num_p2;
        if ((latch_level_[1] == 1 || latch_level_[1] == 2) && raw_num_p2 == 0 &&
            num_conf_p2 < 0.5 && transition_hold_[1] > 0)
        {
            corrected_raw_p2 = latch_level_[1] + 1;
        }

        int level_p1 = apply_latch(0, corrected_raw_p1);
        int level_p2 = apply_latch(1, corrected_raw_p2);

        if (raw_num_p1 == config_.ca_level)
        {
            level_p1 = config_.ca_level;
            latch_level_[0] = config_.ca_level;
        }
        if (raw_num_p2 == config_.ca_level)
        {
            level_p2 = config_.ca_level;
            latch_level_[1] = config_.ca_level;
        }

        out_p1.level = level_p1;
        out_p2.level = level_p2;
    }

} // namespace sf6
