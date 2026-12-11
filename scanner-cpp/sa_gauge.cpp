#include "sa_gauge.h"
#include "hud_offset.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <filesystem>
#include <numeric>
#include <iostream>
#include <cmath>

using namespace cv;
using namespace std;

namespace st6
{

    namespace
    {
        constexpr int SA_MASTER_Y_OFFSET = 17;
        constexpr int SA_DEFAULT_WIDTH = 259;
        constexpr int SA_DEFAULT_HEIGHT = 50;

        struct SaGaugeCalib
        {
            bool calibrated = false;
            float skew_slope = 0.50f;
            double full_start_x = 0.0;
            double full_end_x = 0.0;
            double calib_scale = 1.0;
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

        // Compute sheared vertical average luminance profile for calibration.
        std::vector<float> compute_sa_gray_profile(const cv::Mat &gray, float slope)
        {
            int h = gray.rows;
            int w = gray.cols;
            int max_shift = static_cast<int>(std::ceil(h * std::abs(slope))) + 2;
            int prof_w = w - max_shift;
            if (prof_w <= 16)
                return {};

            std::vector<float> lum(prof_w, 0.0f);
            for (int x = 0; x < prof_w; ++x)
            {
                float sum = 0.0f;
                for (int y = 0; y < h; ++y)
                {
                    int sx = std::clamp(x + static_cast<int>(std::lround(y * slope)), 0, w - 1);
                    sum += static_cast<float>(gray.at<uchar>(y, sx));
                }
                lum[x] = sum / static_cast<float>(h);
            }
            return lum;
        }

        // Compute sheared gauge fill score profile (P1: magenta/pink, P2: blue after flip).
        std::vector<float> compute_sa_color_profile(const cv::Mat &bgr, float slope, bool is_p1)
        {
            int h = bgr.rows;
            int w = bgr.cols;
            int max_shift = static_cast<int>(std::ceil(h * std::abs(slope))) + 2;
            int prof_w = w - max_shift;
            if (prof_w <= 16)
                return {};

            std::vector<float> score_prof(prof_w, 0.0f);
            for (int x = 0; x < prof_w; ++x)
            {
                float sum = 0.0f;
                for (int y = 0; y < h; ++y)
                {
                    int sx = std::clamp(x + static_cast<int>(std::lround(y * slope)), 0, w - 1);
                    const cv::Vec3b &px = bgr.at<cv::Vec3b>(y, sx);
                    float b = static_cast<float>(px[0]);
                    float g = static_cast<float>(px[1]);
                    float r = static_cast<float>(px[2]);

                    float fill_score = 0.0f;
                    if (is_p1)
                    {
                        // Pink/magenta fill has high R relative to G.
                        fill_score = r - g;
                        if (r < 80.0f || fill_score < 25.0f)
                            fill_score = 0.0f;
                    }
                    else
                    {
                        // Blue fill has high B relative to R.
                        fill_score = b - r;
                        if (b < 90.0f || fill_score < 20.0f)
                            fill_score = 0.0f;
                    }
                    sum += fill_score;
                }
                score_prof[x] = sum / static_cast<float>(h);
            }
            return score_prof;
        }

        double refine_peak_x(const std::vector<float> &lum, int peak_x)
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

            calib.size = work.size();
            int pad_y = std::max(6, work.rows / 5);
            int inner_h = std::max(1, work.rows - 2 * pad_y);
            cv::Mat roi = work(cv::Rect(0, pad_y, work.cols, inner_h));

            cv::Mat gray;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);

            float best_slope = 0.50f;
            float best_score = -1.0f;

            for (float s = 0.25f; s <= 0.85f; s += 0.005f)
            {
                auto lum = compute_sa_gray_profile(gray, s);
                if (lum.empty())
                    continue;

                int pw = static_cast<int>(lum.size());
                float left_peak = 0.0f;
                for (int x = 0; x < pw / 5; ++x)
                    left_peak = std::max(left_peak, lum[x]);

                float right_peak = 0.0f;
                for (int x = (pw * 4) / 5; x < pw; ++x)
                    right_peak = std::max(right_peak, lum[x]);

                float score = left_peak + right_peak;
                if (score > best_score)
                {
                    best_score = score;
                    best_slope = s;
                }
            }

            calib.skew_slope = best_slope;
            auto lum = compute_sa_gray_profile(gray, best_slope);
            if (lum.empty())
                return calib;

            int pw = static_cast<int>(lum.size());
            int left_idx = 0;
            for (int x = 1; x < pw / 5; ++x)
            {
                if (lum[x] > lum[left_idx])
                    left_idx = x;
            }
            int right_idx = pw - 1;
            for (int x = (pw * 4) / 5; x < pw; ++x)
            {
                if (lum[x] > lum[right_idx])
                    right_idx = x;
            }

            calib.full_start_x = refine_peak_x(lum, left_idx);
            calib.full_end_x = refine_peak_x(lum, right_idx);

            double span = calib.full_end_x - calib.full_start_x;
            if (span > 20.0)
            {
                calib.calib_scale = 1.0;
                for (int iter = 0; iter < 50; ++iter)
                {
                    double measured = ((calib.full_end_x - calib.full_start_x) / span) * calib.calib_scale;
                    double err = 1.0 - measured;
                    if (std::abs(err) < 1e-7)
                        break;
                    calib.calib_scale += err * 0.5;
                }
                calib.calibrated = true;
            }

            return calib;
        }

        double detect_sa_fill_bgr(const cv::Mat &bgr_roi, bool is_p1)
        {
            if (bgr_roi.empty() || bgr_roi.cols < 20 || bgr_roi.rows < 5)
                return 0.0;

            const SaGaugeCalib &calib = g_sa_calib[is_p1 ? 0 : 1];

            cv::Mat work = bgr_roi;
            if (!is_p1)
            {
                cv::flip(bgr_roi, work, 1);
            }

            int pad_y = std::max(6, work.rows / 5);
            int inner_h = std::max(1, work.rows - 2 * pad_y);
            cv::Mat inner = work(cv::Rect(0, pad_y, work.cols, inner_h));

            std::vector<float> scores = compute_sa_color_profile(inner, calib.skew_slope, is_p1);
            int prof_w = static_cast<int>(scores.size());
            if (prof_w <= 16)
                return 0.0;

            double start_x = 4.0;
            double end_x = static_cast<double>(prof_w - 4);
            if (calib.calibrated && calib.full_end_x < prof_w)
            {
                start_x = calib.full_start_x + 4.0;
                end_x = calib.full_end_x - 4.0;
            }

            int s_idx = std::clamp(static_cast<int>(std::lround(start_x)), 0, prof_w - 2);
            int e_idx = std::clamp(static_cast<int>(std::lround(end_x)), s_idx + 1, prof_w - 1);
            double span = static_cast<double>(e_idx - s_idx);
            if (span <= 8.0)
                return 0.0;

            // Scan left-to-right from the gauge origin to avoid right-side background spikes.
            const float active_thresh = 25.0f;
            const int max_gap = 3;
            int last_active_x = -1;
            int gap_count = 0;

            for (int x = s_idx; x <= e_idx; ++x)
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
                return 0.0;

            double ratio = (static_cast<double>(last_active_x - s_idx + 1) / span) * calib.calib_scale;
            return std::clamp(ratio, 0.0, 1.0);
        }
    } // namespace

    double SaGaugeDetector::detect_triangle_gauge_fill(const cv::Mat &gray_roi, bool is_p1)
    {
        if (gray_roi.empty())
            return 0.0;
        cv::Mat bgr;
        cv::cvtColor(gray_roi, bgr, cv::COLOR_GRAY2BGR);
        return detect_sa_fill_bgr(bgr, is_p1);
    }

    SaGaugeDetector::SaGaugeDetector()
    {
        config_.occluded_threshold = 10;
        config_.min_confidence = 0.3;
        config_.number_threshold = 0.75;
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

        namespace fs = std::filesystem;
        fs::path anchor_dir = fs::path(template_pack_path) / "anchor";
        if (!fs::exists(anchor_dir))
        {
            cerr << "[SaGauge] anchor dir not found: " << anchor_dir.string() << endl;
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
            Mat img = imread(p.string(), IMREAD_GRAYSCALE);
            if (img.empty())
            {
                cerr << "[SaGauge] Failed to load number template: " << p.string() << endl;
                continue;
            }
            if (img.type() != CV_8UC1)
                img.convertTo(img, CV_8UC1);
            number_templates_[level] = img;
        }

        {
            fs::path p = anchor_dir / number_template_file(config_.ca_level);
            Mat img = imread(p.string(), IMREAD_GRAYSCALE);
            if (img.empty())
            {
                cerr << "[SaGauge] Failed to load CA template: " << p.string() << endl;
            }
            else
            {
                if (img.type() != CV_8UC1)
                    img.convertTo(img, CV_8UC1);
                number_templates_[config_.ca_level] = img;
            }
        }

        templates_initialized_ = true;
        cout << "[SaGauge] Initialized: " << number_templates_.size() << " number templates"
             << ", P1 calib=" << g_sa_calib[0].calibrated << " (slope=" << g_sa_calib[0].skew_slope << ")"
             << ", P2 calib=" << g_sa_calib[1].calibrated << " (slope=" << g_sa_calib[1].skew_slope << ")"
             << endl;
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
        }
    }

    int SaGaugeDetector::read_number(const Mat &roi_gray, double &out_conf)
    {
        out_conf = 0.0;
        if (!templates_initialized_ || roi_gray.empty() || number_templates_.empty())
            return -1;

        int best_level = -1;
        double best_conf = 0.0;

        for (int level = 3; level >= 0; --level)
        {
            auto it = number_templates_.find(level);
            if (it == number_templates_.end())
                continue;
            const Mat &tmpl = it->second;
            if (tmpl.empty() || tmpl.cols > roi_gray.cols || tmpl.rows > roi_gray.rows)
                continue;

            Mat result;
            matchTemplate(roi_gray, tmpl, result, TM_CCOEFF_NORMED);
            double min_val, max_val;
            Point min_loc, max_loc;
            minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);

            if (max_val > best_conf)
            {
                best_conf = max_val;
                best_level = level;
            }
        }

        auto it_ca = number_templates_.find(config_.ca_level);
        if (it_ca != number_templates_.end())
        {
            const Mat &tmpl = it_ca->second;
            if (!tmpl.empty() && tmpl.cols <= roi_gray.cols && tmpl.rows <= roi_gray.rows)
            {
                Mat result;
                matchTemplate(roi_gray, tmpl, result, TM_CCOEFF_NORMED);
                double min_val, max_val;
                Point min_loc, max_loc;
                minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);

                if (max_val > best_conf)
                {
                    best_conf = max_val;
                    best_level = config_.ca_level;
                }
            }
        }

        out_conf = best_conf;
        if (best_level < 0 || best_conf < config_.number_threshold)
            return -1;

        return best_level;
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

        int diff = raw_level - latch_level_[player_index];
        if (std::abs(diff) > 1)
        {
            latch_count_[player_index] = 0;
            return latch_level_[player_index];
        }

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

        Mat bgr;
        if (frame.channels() == 3)
            bgr = frame;
        else if (frame.channels() == 4)
            cvtColor(frame, bgr, COLOR_BGRA2BGR);
        else
            cvtColor(frame, bgr, COLOR_GRAY2BGR);

        Mat gray;
        cvtColor(bgr, gray, COLOR_BGR2GRAY);

        auto clamp_roi_y = [&](int y_start, int y_end)
        {
            y_start = std::max(0, std::min(y_start, frame.rows - 1));
            y_end = std::max(y_start + 1, std::min(y_end, frame.rows));
            return std::make_pair(y_start, y_end);
        };

        int sa_y = bottom_y + SA_MASTER_Y_OFFSET;
        int p1_w = (g_sa_calib[0].size.width > 0) ? g_sa_calib[0].size.width : SA_DEFAULT_WIDTH;
        int p1_h = (g_sa_calib[0].size.height > 0) ? g_sa_calib[0].size.height : SA_DEFAULT_HEIGHT;
        int p2_w = (g_sa_calib[1].size.width > 0) ? g_sa_calib[1].size.width : SA_DEFAULT_WIDTH;
        int p2_h = (g_sa_calib[1].size.height > 0) ? g_sa_calib[1].size.height : SA_DEFAULT_HEIGHT;

        auto [p1_ys, p1_ye] = clamp_roi_y(sa_y, sa_y + p1_h);
        auto [p2_ys, p2_ye] = clamp_roi_y(sa_y, sa_y + p2_h);

        int p1_sa_x_start = SA_GAUGE_P1_X;
        int p1_sa_x_end = std::min(p1_sa_x_start + p1_w, frame.cols);
        int p2_sa_x_start = SA_GAUGE_P2_X;
        int p2_sa_x_end = std::min(p2_sa_x_start + p2_w, frame.cols);

        Mat p1_sa_bgr = bgr.rowRange(p1_ys, p1_ye).colRange(p1_sa_x_start, p1_sa_x_end);
        Mat p2_sa_bgr = bgr.rowRange(p2_ys, p2_ye).colRange(p2_sa_x_start, p2_sa_x_end);

        out_p1.value = detect_sa_fill_bgr(p1_sa_bgr, true);
        out_p2.value = detect_sa_fill_bgr(p2_sa_bgr, false);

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

        Mat p1_sa_gray = gray.rowRange(p1_ys, p1_ye).colRange(p1_sa_x_start, p1_sa_x_end);
        Mat p2_sa_gray = gray.rowRange(p2_ys, p2_ye).colRange(p2_sa_x_start, p2_sa_x_end);
        out_p1.confidence = estimate_confidence(p1_sa_gray);
        out_p2.confidence = estimate_confidence(p2_sa_gray);
        out_p1.occluded = (out_p1.confidence < config_.min_confidence);
        out_p2.occluded = (out_p2.confidence < config_.min_confidence);

        if (out_p1.occluded)
            out_p1.value = prev_value_[0];
        if (out_p2.occluded)
            out_p2.value = prev_value_[1];

        prev_value_[0] = out_p1.value;
        prev_value_[1] = out_p2.value;

        int num_y = bottom_y + hud_offset::SA_NUMBER_Y;
        auto [num_ys, num_ye] = clamp_roi_y(num_y, num_y + SA_NUMBER_HEIGHT);

        int pad = max(0, config_.number_roi_pad_x);
        int p1_num_x_start = max(0, SA_NUMBER_P1_X - pad);
        int p1_num_x_end = min(frame.cols, SA_NUMBER_P1_X + SA_NUMBER_WIDTH + pad);
        int p2_num_x_start = max(0, SA_NUMBER_P2_X - pad);
        int p2_num_x_end = min(frame.cols, SA_NUMBER_P2_X + SA_NUMBER_WIDTH + pad);

        int raw_num_p1 = -1, raw_num_p2 = -1;
        double num_conf_p1 = 0.0, num_conf_p2 = 0.0;

        if (p1_num_x_end > p1_num_x_start && num_ye > num_ys)
        {
            Mat p1_num_roi = gray.rowRange(num_ys, num_ye).colRange(p1_num_x_start, p1_num_x_end);
            raw_num_p1 = read_number(p1_num_roi, num_conf_p1);
        }

        if (p2_num_x_end > p2_num_x_start && num_ye > num_ys)
        {
            Mat p2_num_roi = gray.rowRange(num_ys, num_ye).colRange(p2_num_x_start, p2_num_x_end);
            raw_num_p2 = read_number(p2_num_roi, num_conf_p2);
        }

        out_p1.number_conf = num_conf_p1;
        out_p2.number_conf = num_conf_p2;

        int level_p1 = apply_latch(0, raw_num_p1);
        int level_p2 = apply_latch(1, raw_num_p2);

        out_p1.level = level_p1;
        out_p2.level = level_p2;
        out_p1.is_ca = (level_p1 == config_.ca_level);
        out_p2.is_ca = (level_p2 == config_.ca_level);
    }

} // namespace st6
