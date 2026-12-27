#include "attack_panel.h"
#include "scanner_profile.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

using namespace cv;
using namespace std;

namespace sf6
{
    AttackPanelReader::AttackPanelReader() {}
    AttackPanelReader::~AttackPanelReader() {}

    void AttackPanelReader::set_template_pack_path(const string &path)
    {
        if (template_pack_path_ != path)
        {
            template_pack_path_ = path;
            templates_loaded_ = false;
            roi_cache_valid_.fill(false);
        }
    }

    void AttackPanelReader::init_templates()
    {
        if (templates_loaded_)
            return;
        templates_loaded_ = true;
        digit_templates_ = {};
        if (template_pack_path_.empty())
            return;

        namespace fs = std::filesystem;
        const fs::path num_dir = fs::path(template_pack_path_) / "num";
        for (int d = 0; d <= 9; ++d)
        {
            const fs::path p = num_dir / (to_string(d) + ".png");
            if (!fs::exists(p))
                continue;
            Mat tmpl = imread(p.string(), IMREAD_GRAYSCALE);
            if (!tmpl.empty() && tmpl.type() == CV_8UC1)
            {
                DigitTemplate &dt = digit_templates_[d];
                dt.w = tmpl.cols;
                dt.h = tmpl.rows;
                const int n = dt.w * dt.h;
                double sum = 0.0;
                for (int y = 0; y < dt.h; ++y)
                {
                    const uchar *rp = tmpl.ptr<uchar>(y);
                    for (int x = 0; x < dt.w; ++x)
                        sum += rp[x];
                }
                const double mean = sum / static_cast<double>(n);
                dt.tprime.resize(n);
                double ssq = 0.0;
                for (int y = 0; y < dt.h; ++y)
                {
                    const uchar *rp = tmpl.ptr<uchar>(y);
                    float *op = dt.tprime.data() + (size_t)y * dt.w;
                    for (int x = 0; x < dt.w; ++x)
                    {
                        const double dv = static_cast<double>(rp[x]) - mean;
                        op[x] = static_cast<float>(dv);
                        ssq += dv * dv;
                    }
                }
                dt.norm = std::sqrt(ssq);
                dt.norm_sq = ssq;
            }
        }
    }

    // Read an unsigned integer from a ROI by digit template matching.
    // Digits are matched left-to-right; a gap larger than ~14.5 px ends the
    // number (this skips the following "(xx%)" scaling text).
    bool AttackPanelReader::read_number(const Mat &gray, int x0, int x1, int y0, int y1, int &value) const
    {
        value = -1;
        if (!templates_loaded_)
            return false;
        if (x0 < 0 || y0 < 0 || x1 > gray.cols || y1 > gray.rows || x1 <= x0 || y1 <= y0)
            return false;
        const Mat roi = gray(Rect(x0, y0, x1 - x0, y1 - y0));

        struct Cand
        {
            double cx;
            double score;
            int digit;
        };
        vector<Cand> cands;

        SCANNER_PROF_BEGIN(t_panel_digit_loop);
        const int roi_w = roi.cols;
        const int roi_h = roi.rows;
        Mat roi_f;
        roi.convertTo(roi_f, CV_32F);

        vector<long long> isum((size_t)(roi_w + 1) * (roi_h + 1), 0);
        vector<long long> isq((size_t)(roi_w + 1) * (roi_h + 1), 0);
        auto iidx = [roi_w](int y, int x) -> size_t
        {
            return (size_t)y * (roi_w + 1) + x;
        };
        for (int y = 1; y <= roi_h; ++y)
        {
            const uchar *rp = roi.ptr<uchar>(y - 1);
            for (int x = 1; x <= roi_w; ++x)
            {
                const long long v = rp[x - 1];
                isum[iidx(y, x)] = v + isum[iidx(y - 1, x)] +
                                   isum[iidx(y, x - 1)] - isum[iidx(y - 1, x - 1)];
                isq[iidx(y, x)] = v * v + isq[iidx(y - 1, x)] +
                                  isq[iidx(y, x - 1)] - isq[iidx(y - 1, x - 1)];
            }
        }

        for (int d = 0; d <= 9; ++d)
        {
            const DigitTemplate &tmpl = digit_templates_[d];
            if (tmpl.w <= 0 || tmpl.h <= 0 || tmpl.w > roi_w || tmpl.h > roi_h)
                continue;
            const int tw = tmpl.w;
            const int th = tmpl.h;
            const double tn = static_cast<double>(tw * th);
            const int out_w = roi_w - tw + 1;
            // 数字が現れる縦位置は 0..2px のみ（実測）。
            const int score_rows = std::min(2, roi_h - th) + 1;
            vector<float> scores((size_t)out_w * score_rows);

            for (int y = 0; y < score_rows; ++y)
            {
                for (int x = 0; x < out_w; ++x)
                {
                    float num_f = 0.0f;
#if defined(_M_X64) || defined(__SSE2__)
                    __m128 acc = _mm_setzero_ps();
                    float tail = 0.0f;
                    for (int ty = 0; ty < th; ++ty)
                    {
                        const float *ir = roi_f.ptr<float>(y + ty) + x;
                        const float *tp = tmpl.tprime.data() + (size_t)ty * tw;
                        int tx = 0;
                        for (; tx + 3 < tw; tx += 4)
                        {
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(ir + tx), _mm_loadu_ps(tp + tx)));
                        }
                        for (; tx < tw; ++tx)
                            tail += ir[tx] * tp[tx];
                    }
                    alignas(16) float lanes[4];
                    _mm_store_ps(lanes, acc);
                    num_f = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail;
#else
                    for (int ty = 0; ty < th; ++ty)
                    {
                        const float *ir = roi_f.ptr<float>(y + ty) + x;
                        const float *tp = tmpl.tprime.data() + (size_t)ty * tw;
                        for (int tx = 0; tx < tw; ++tx)
                            num_f += ir[tx] * tp[tx];
                    }
#endif
                    const double num = static_cast<double>(num_f);

                    const long long s = isum[iidx(y + th, x + tw)] - isum[iidx(y, x + tw)] -
                                        isum[iidx(y + th, x)] + isum[iidx(y, x)];
                    const long long q = isq[iidx(y + th, x + tw)] - isq[iidx(y, x + tw)] -
                                        isq[iidx(y + th, x)] + isq[iidx(y, x)];
                    const double sum2 = static_cast<double>(q);
                    const double diff2 = std::max(sum2 - static_cast<double>(s) * static_cast<double>(s) / tn, 0.0);
                    double score = 0.0;
                    if (diff2 > std::min(0.5, 10.0 * FLT_EPSILON * sum2))
                    {
                        const double num2 = num * num;
                        const double t2 = diff2 * tmpl.norm_sq;
                        // 0.70 未満は 0.72 の候補にならないので sqrt/除算を省略する。
                        if (num2 >= (0.70 * 0.70) * t2 && num2 < (1.125 * 1.125) * t2)
                        {
                            const double t = std::sqrt(t2);
                            if (std::fabs(num) < t)
                                score = num / t;
                            else if (std::fabs(num) < t * 1.125)
                                score = num > 0.0 ? 1.0 : -1.0;
                            else
                                score = 0.0;
                        }
                    }
                    scores[(size_t)y * out_w + x] = static_cast<float>(score);
                }
            }

            for (int y = 0; y < score_rows; ++y)
            {
                for (int x = 0; x < out_w; ++x)
                {
                    const float s = scores[(size_t)y * out_w + x];
                    if (s < 0.72f)
                        continue;
                    // local maximum in a 3x3 neighbourhood
                    bool isMax = true;
                    for (int dy = -1; dy <= 1 && isMax; ++dy)
                    {
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            const int yy = y + dy, xx = x + dx;
                            if (yy < 0 || xx < 0 || yy >= score_rows || xx >= out_w)
                                continue;
                            if (scores[(size_t)yy * out_w + xx] > s)
                            {
                                isMax = false;
                                break;
                            }
                        }
                    }
                    if (!isMax)
                        continue;
                    // Use the template centre; wider templates include margin.
                    cands.push_back({static_cast<double>(x0 + x) + tw * 0.5, s, d});
                }
            }
        }
        SCANNER_PROF_END(scanner_profile::Stage::AttackPanelDigitLoop, t_panel_digit_loop);
        if (cands.empty())
            return false;

        SCANNER_PROF_BEGIN(t_panel_cluster);
        // Cluster candidates at (nearly) the same horizontal position.
        sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b)
             {
                 if (a.cx != b.cx) return a.cx < b.cx;
                 return a.score > b.score; });
        struct Cluster
        {
            double cx;
            double score;
            int digit;
        };
        vector<Cluster> clusters;
        for (const Cand &c : cands)
        {
            if (!clusters.empty() && fabs(c.cx - clusters.back().cx) <= 6.0)
            {
                if (c.score > clusters.back().score)
                {
                    clusters.back().score = c.score;
                    clusters.back().digit = c.digit;
                    clusters.back().cx = (clusters.back().cx + c.cx) * 0.5;
                }
            }
            else
            {
                clusters.push_back({c.cx, c.score, c.digit});
            }
        }

        // The number starts at the leftmost cluster. Stop at a big gap or a
        // low-confidence cluster (punctuation / background noise).
        sort(clusters.begin(), clusters.end(), [](const Cluster &a, const Cluster &b) { return a.cx < b.cx; });
        string digits;
        double prev_cx = 0.0;
        for (size_t i = 0; i < clusters.size(); ++i)
        {
            const Cluster &cl = clusters[i];
            if (cl.score < 0.75)
            {
                if (!digits.empty())
                    break;
                continue;
            }
            if (!digits.empty() && (cl.cx - prev_cx) > 14.5)
                break;
            digits.push_back(static_cast<char>('0' + cl.digit));
            prev_cx = cl.cx;
            if (digits.size() >= 6)
                break;
        }
        SCANNER_PROF_END(scanner_profile::Stage::AttackPanelCluster, t_panel_cluster);
        if (digits.empty())
            return false;
        try
        {
            value = stoi(digits);
        }
        catch (...)
        {
            value = -1;
            return false;
        }
        return true;
    }

    bool AttackPanelReader::read(const Mat &normalized_frame, PanelData &out) const
    {
        out = PanelData{};
        if (normalized_frame.empty() || normalized_frame.type() != CV_8UC3)
            return false;
        // The ROI coordinates below are measured on the canonical 1920x1080
        // raster produced by RasterNormalizer.
        if (normalized_frame.cols != 1920 || normalized_frame.rows != 1080)
            return false;

        // Measured panel number rows (1920x1080):
        //   Damage row:       y = 174..197
        //   Combo Damage row: y = 204..227
        // Left column (P1) is right-aligned around x=723; right column (P2)
        // starts around x=1141.
        constexpr int panel_x = 660;
        constexpr int panel_y = 174;
        constexpr int panel_width = 600;
        constexpr int panel_height = 54;
        Mat gray;
        SCANNER_PROF_BEGIN(t_panel_gray);
        cvtColor(normalized_frame(Rect(panel_x, panel_y, panel_width, panel_height)),
                 gray, COLOR_BGR2GRAY);
        SCANNER_PROF_END(scanner_profile::Stage::AttackPanelGray, t_panel_gray);

        // 数字グリフは高輝度（白）なので、しきい値 200 の二値マスクで
        // 背景の透過変化を無視して前フレームと比較する。ROIごとにマスクが
        // ほぼ同じなら前回の読み取り値を再利用し、変化したROIだけOCRする。
        constexpr int kRoiX0[4] = {0, 478, 0, 478};
        constexpr int kRoiX1[4] = {70, 560, 70, 560};
        constexpr int kRoiY0[4] = {0, 0, 30, 30};
        constexpr int kRoiY1[4] = {24, 24, 54, 54};
        constexpr size_t kRoiMaskOffset[5] = {
            0,
            (size_t)(70 * 24),
            (size_t)(70 * 24 + 82 * 24),
            (size_t)(70 * 24 + 82 * 24 + 70 * 24),
            (size_t)(70 * 24 + 82 * 24 + 70 * 24 + 82 * 24)};
        constexpr size_t kMaskSize = kRoiMaskOffset[4];
        // -1 = always re-run OCR (P1 damage has a value transition with an
        // identical threshold mask, so it is intentionally not cached).
        constexpr int kMaxMaskDiff[4] = {-1, 8, 8, 0};
        if (cur_mask_.size() != kMaskSize)
        {
            cur_mask_.resize(kMaskSize);
            cache_mask_.resize(kMaskSize);
        }
        size_t mask_pos = 0;
        for (int r = 0; r < 4; ++r)
        {
            for (int y = kRoiY0[r]; y < kRoiY1[r]; ++y)
            {
                const uchar *gp = gray.ptr<uchar>(y) + kRoiX0[r];
                for (int x = kRoiX0[r]; x < kRoiX1[r]; ++x)
                    cur_mask_[mask_pos++] = gp[x - kRoiX0[r]] > 200 ? 1 : 0;
            }
        }
        bool recompute[4] = {true, true, true, true};
        for (int r = 0; r < 4; ++r)
        {
            const int limit = kMaxMaskDiff[r];
            if (!roi_cache_valid_[r] || limit < 0)
                continue;
            const size_t begin = kRoiMaskOffset[r];
            const size_t end = kRoiMaskOffset[r + 1];
            int mask_diff = 0;
            for (size_t i = begin; i < end; ++i)
            {
                if (cur_mask_[i] != cache_mask_[i] && ++mask_diff > limit)
                    break;
            }
            if (mask_diff <= limit)
                recompute[r] = false;
        }

        out = PanelData{};
        int v = -1;
        if (recompute[0])
        {
            SCANNER_PROF_BEGIN(t_p1_damage);
            const bool ok = read_number(gray, 0, 70, 0, 24, v);
            SCANNER_PROF_END(scanner_profile::Stage::AttackPanelP1Damage, t_p1_damage);
            roi_cache_value_[0] = ok ? v : -1;
            roi_cache_valid_[0] = true;
            if (ok)
                out.p1_damage = v;
        }
        else
        {
            out.p1_damage = roi_cache_value_[0];
        }
        if (recompute[1])
        {
            SCANNER_PROF_BEGIN(t_p2_damage);
            // 右列は左詰めで、6桁でも x=478..550 程度に収まる（%表記は不要）。
            const bool ok = read_number(gray, 478, 560, 0, 24, v);
            SCANNER_PROF_END(scanner_profile::Stage::AttackPanelP2Damage, t_p2_damage);
            roi_cache_value_[1] = ok ? v : -1;
            roi_cache_valid_[1] = true;
            if (ok)
                out.p2_damage = v;
        }
        else
        {
            out.p2_damage = roi_cache_value_[1];
        }
        if (recompute[2])
        {
            SCANNER_PROF_BEGIN(t_p1_combo);
            const bool ok = read_number(gray, 0, 70, 30, 54, v);
            SCANNER_PROF_END(scanner_profile::Stage::AttackPanelP1Combo, t_p1_combo);
            roi_cache_value_[2] = ok ? v : -1;
            roi_cache_valid_[2] = true;
            if (ok)
                out.p1_combo = v;
        }
        else
        {
            out.p1_combo = roi_cache_value_[2];
        }
        if (recompute[3])
        {
            SCANNER_PROF_BEGIN(t_p2_combo);
            const bool ok = read_number(gray, 478, 560, 30, 54, v);
            SCANNER_PROF_END(scanner_profile::Stage::AttackPanelP2Combo, t_p2_combo);
            roi_cache_value_[3] = ok ? v : -1;
            roi_cache_valid_[3] = true;
            if (ok)
                out.p2_combo = v;
        }
        else
        {
            out.p2_combo = roi_cache_value_[3];
        }
        for (int r = 0; r < 4; ++r)
        {
            if (recompute[r])
            {
                memcpy(cache_mask_.data() + kRoiMaskOffset[r],
                       cur_mask_.data() + kRoiMaskOffset[r],
                       kRoiMaskOffset[r + 1] - kRoiMaskOffset[r]);
            }
        }

        out.available = out.p1_damage >= 0 || out.p2_damage >= 0 || out.p1_combo >= 0 || out.p2_combo >= 0;
        return out.available;
    }

} // namespace sf6
