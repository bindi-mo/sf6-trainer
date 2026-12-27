#include "input_tracker.h"
#include "hud_offset.h"
#include "scanner_profile.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <cstdint>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif
#include <cmath>
#include <cstdlib>
#include <set>

using namespace cv;
using namespace std;

namespace st6
{
    namespace
    {
        // テンプレートのファイル名一覧（パック内の構成と一致させる）
        const vector<string> &template_names_for(const string &subdir)
        {
            static const vector<string> dir_names = {"1", "2", "3", "4", "6", "7", "8", "9"};
            static const vector<string> num_names = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "F", "minus"};
            static const vector<string> classic_names = {"LP", "MP", "HP", "LK", "MK", "HK"};
            static const vector<string> modern_names = {"L", "M", "H", "SP", "AUTO", "DP", "DI", "THROW"};
            static const vector<string> empty_names;

            if (subdir == "dir")
                return dir_names;
            if (subdir == "num")
                return num_names;
            if (subdir == "btn_classic" || subdir == "btn_classic_color")
                return classic_names;
            if (subdir == "btn_modern" || subdir == "btn_modern_color")
                return modern_names;
            return empty_names;
        }

        // ラベルを昇順に並べたシグネチャ（順序に依存しない比較用）
        string label_signature(vector<string> labels)
        {
            sort(labels.begin(), labels.end());
            string sig;
            for (const auto &l : labels)
            {
                sig += l;
                sig += '|';
            }
            return sig;
        }

        vector<string> sorted_labels(const vector<GlyphMatch> &matches)
        {
            vector<string> labels;
            for (const auto &m : matches)
                labels.push_back(m.label);
            sort(labels.begin(), labels.end());
            return labels;
        }

        inline int popcount64(uint64_t v)
        {
#ifdef _MSC_VER
            return static_cast<int>(__popcnt64(v));
#else
            return __builtin_popcountll(v);
#endif
        }
    }

    InputTracker::InputTracker()
    {
        templates_initialized_ = false;
        control_icon_offset_set_p1_ = false;
        control_icon_offset_set_p2_ = false;
        anchor_position_set_ = false;
    }

    InputTracker::~InputTracker() {}

    void InputTracker::set_template_pack_path(const std::string &path)
    {
        if (template_pack_path_ == path)
            return;
        template_pack_path_ = path;
        template_cache_.clear();
        templates_initialized_ = false;
        direction_cache_.clear();
        button_templates_.clear();
        direction_templates_.clear();
        direction_templates_loaded_ = false;
        counter_digits_.clear();
        counter_digits_loaded_ = false;
    }

    void InputTracker::init_templates()
    {
        if (templates_initialized_)
            return;

        // 既知のテンプレートセットを事前読み込みしてキャッシュ
        const std::vector<std::string> subdirs = {
            "dir", "num", "btn_classic", "btn_modern",
            "btn_classic_color", "btn_modern_color"};

        for (const auto &subdir : subdirs)
        {
            for (const auto &name : template_names_for(subdir))
            {
                // load_template 側でキャッシュと欠損の記録を行う
                load_template(subdir, name);
            }
        }

        templates_initialized_ = true;
    }

    TemplateEntry InputTracker::load_template(const std::string &subdir, const std::string &name)
    {
        // キャッシュから返す（読み込み失敗の空エントリもキャッシュされる）
        std::string cache_key = subdir + "/" + name;
        auto it = template_cache_.find(cache_key);
        if (it != template_cache_.end())
        {
            return it->second;
        }

        TemplateEntry entry;
        entry.name = name;
        string path = template_pack_path_ + "/" + subdir + "/" + name + ".png";
        Mat raw = imread(path, IMREAD_UNCHANGED);
        if (raw.empty())
        {
            std::cerr << "[InputTracker] Failed to load template: " << path << std::endl;
        }
        else
        {
            if (raw.channels() == 4)
            {
                // RGBA: アルファは無視して BGR / GRAY を作る
                cvtColor(raw, entry.color_image, COLOR_BGRA2BGR);
                cvtColor(raw, entry.gray_image, COLOR_BGRA2GRAY);
            }
            else if (raw.channels() == 3)
            {
                entry.color_image = raw;
                cvtColor(raw, entry.gray_image, COLOR_BGR2GRAY);
            }
            else
            {
                entry.gray_image = raw;
            }
        }

        template_cache_[cache_key] = entry;
        return entry;
    }

    vector<GlyphMatch> InputTracker::match_templates(const Mat &roi,
                                                     const std::string &subdir,
                                                     double threshold)
    {
        init_templates();

        vector<GlyphMatch> results;
        if (roi.empty())
            return results;

        Mat roi_gray;
        if (roi.channels() == 1)
            roi_gray = roi;
        else
            cvtColor(roi, roi_gray, COLOR_BGR2GRAY);

        // テンプレートディレクトリ内のファイルを走査（ここでは既知のファイル名を直接指定）
        SCANNER_PROF_BEGIN(t_btn_match_loop);
        for (const auto &name : template_names_for(subdir))
        {
            // キャッシュからテンプレートを取得 (ディスク読み込みなし)
            TemplateEntry entry = load_template(subdir, name);
            if (entry.gray_image.empty())
                continue;

            // カラーテンプレートがあれば色で、無ければグレースケールで照合する
            const bool use_color = !entry.color_image.empty();
            const Mat &image = use_color ? roi : roi_gray;
            const Mat &tmpl = use_color ? entry.color_image : entry.gray_image;

            // テンプレートがROIより大きい場合はスキップ
            if (tmpl.cols > image.cols || tmpl.rows > image.rows)
                continue;

            Mat result;
            matchTemplate(image, tmpl, result, TM_CCOEFF_NORMED);

            double min_val, max_val;
            Point min_loc, max_loc;
            minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);

            if (max_val >= threshold)
            {
                GlyphMatch gm;
                gm.label = name;
                gm.confidence = max_val;
                gm.location = max_loc;
                results.push_back(gm);
            }
        }
        SCANNER_PROF_END(scanner_profile::Stage::InputButtonMatchLoop, t_btn_match_loop);

        // 同じ位置に複数ラベルが一致した場合は、信頼度の高い1つだけを残す
        sort(results.begin(), results.end(),
             [](const GlyphMatch &a, const GlyphMatch &b)
             {
                 return a.confidence > b.confidence;
             });

        vector<GlyphMatch> kept;
        for (const auto &cand : results)
        {
            bool duplicate = false;
            for (const auto &k : kept)
            {
                if (std::abs(cand.location.x - k.location.x) < 10 &&
                    std::abs(cand.location.y - k.location.y) < 10)
                {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate)
                kept.push_back(cand);
        }

        // 左から右の位置順に並べる（同時押しを位置順で保持する）
        sort(kept.begin(), kept.end(),
             [](const GlyphMatch &a, const GlyphMatch &b)
             {
                 return a.location.x < b.location.x;
             });

        return kept;
    }

    vector<GlyphMatch> InputTracker::match_directions(const Mat &roi, double iou_threshold,
                                                      const string &cache_key)
    {
        // 方向矢印は白い図形（黒縁取り）。明るさで二値化してから、矢印テンプレートとの
        // IoU（一致度）で照合する。背景が明るい場面や発光でも安定する。
        // ニュートラル「N」は円形のため、矢印との IoU は最大でも 0.45 程度にしかならない。
        if (roi.empty())
            return {};

        SCANNER_PROF_BEGIN(t_dir_prep);
        Mat gray;
        if (roi.channels() == 1)
            gray = roi;
        else
            cvtColor(roi, gray, COLOR_BGR2GRAY);

        Mat bin_u8;
        threshold(gray, bin_u8, 220, 1, THRESH_BINARY);
        SCANNER_PROF_END(scanner_profile::Stage::InputDirPrep, t_dir_prep);

        {
            DirectionCacheEntry &cached = direction_cache_[cache_key];
            if (cached.valid && cached.threshold == iou_threshold &&
                cached.bin.size() == bin_u8.size() &&
                cached.bin.type() == bin_u8.type() &&
                std::memcmp(cached.bin.data, bin_u8.data,
                            cached.bin.total() * cached.bin.elemSize()) == 0)
            {
                return cached.result;
            }
        }

        if (!direction_templates_loaded_)
        {
            direction_templates_.clear();
            for (const auto &name : template_names_for("dir"))
            {
                TemplateEntry entry = load_template("dir", name);
                if (entry.gray_image.empty())
                    continue;

                Mat tmpl_bin;
                threshold(entry.gray_image, tmpl_bin, 128, 1, THRESH_BINARY);

                // テンプレートを図形部分だけのタイトな矩形に切り出す
                int x0 = tmpl_bin.cols, y0 = tmpl_bin.rows, x1 = -1, y1 = -1;
                for (int y = 0; y < tmpl_bin.rows; ++y)
                {
                    for (int x = 0; x < tmpl_bin.cols; ++x)
                    {
                        if (tmpl_bin.at<uchar>(y, x) > 0)
                        {
                            x0 = min(x0, x);
                            y0 = min(y0, y);
                            x1 = max(x1, x);
                            y1 = max(y1, y);
                        }
                    }
                }
                if (x1 < x0)
                    continue;

                DirectionTemplateEntry t;
                t.name = name;
                t.w = x1 - x0 + 1;
                t.h = y1 - y0 + 1;
                if (t.w > 64)
                    continue;
                t.row_masks.assign(t.h, 0);
                for (int y = y0; y <= y1; ++y)
                {
                    uint64_t mask = 0;
                    for (int x = x0; x <= x1; ++x)
                    {
                        if (tmpl_bin.at<uchar>(y, x) > 0)
                            mask |= (uint64_t(1) << (x - x0));
                    }
                    t.row_masks[y - y0] = mask;
                    t.tsum += popcount64(mask);
                }
                direction_templates_.push_back(std::move(t));
            }
            direction_templates_loaded_ = true;
        }

        const int bw = bin_u8.cols;
        const int bh = bin_u8.rows;
        vector<uint64_t> bin_rows(bh, 0);
        vector<int> prefix((size_t)(bw + 1) * (bh + 1), 0);
        auto pidx = [bw](int y, int x) -> size_t
        {
            return (size_t)y * (bw + 1) + x;
        };
        for (int y = 0; y < bh; ++y)
        {
            const uchar *rp = bin_u8.ptr<uchar>(y);
            uint64_t bits = 0;
            for (int x = 0; x < bw; ++x)
            {
                if (rp[x])
                    bits |= (uint64_t(1) << x);
            }
            bin_rows[y] = bits;
            for (int x = 1; x <= bw; ++x)
            {
                prefix[pidx(y + 1, x)] = rp[x - 1] + prefix[pidx(y, x)] +
                                         prefix[pidx(y + 1, x - 1)] - prefix[pidx(y, x - 1)];
            }
        }

        GlyphMatch best;
        double best_score = -1.0;
        vector<GlyphMatch> result;

        SCANNER_PROF_BEGIN(t_dir_match);
        for (const auto &t : direction_templates_)
        {
            if (t.w > bw || t.h > bh)
                continue;
            double max_val = 0.0;
            Point max_loc;
            const int y_max = bh - t.h;
            const int x_max = bw - t.w;
            for (int y = 0; y <= y_max; ++y)
            {
                for (int x = 0; x <= x_max; ++x)
                {
                    int inter = 0;
                    for (int dy = 0; dy < t.h; ++dy)
                        inter += popcount64(t.row_masks[dy] & (bin_rows[y + dy] >> x));
                    if (inter == 0)
                        continue;
                    const int win_sum = prefix[pidx(y + t.h, x + t.w)] -
                                        prefix[pidx(y, x + t.w)] -
                                        prefix[pidx(y + t.h, x)] +
                                        prefix[pidx(y, x)];
                    const int uni = win_sum + t.tsum - inter;
                    const double iou = uni > 0 ? static_cast<double>(inter) / static_cast<double>(uni) : 0.0;
                    if (iou > max_val)
                    {
                        max_val = iou;
                        max_loc = Point(x, y);
                    }
                }
            }

            if (max_val >= iou_threshold && max_val > best_score)
            {
                best_score = max_val;
                best.label = t.name;
                best.confidence = max_val;
                best.location = max_loc;
            }
        }
        SCANNER_PROF_END(scanner_profile::Stage::InputDirMatch, t_dir_match);

        if (best_score >= 0.0)
            result.push_back(best);

        DirectionCacheEntry &cached = direction_cache_[cache_key];
        cached.bin = bin_u8.clone();
        cached.threshold = iou_threshold;
        cached.result = result;
        cached.valid = true;
        return result;
    }

    vector<GlyphMatch> InputTracker::match_buttons(const Mat &roi, double threshold,
                                                   const std::string &control_type,
                                                   const std::string &player)
    {
        const string gray_dir = (control_type == "modern") ? "btn_modern" : "btn_classic";
        const string color_dir = (control_type == "modern") ? "btn_modern_color" : "btn_classic_color";

        // カラーテンプレートが1枚でもあればカラーのみで照合する
        // （グレースケールのボタンは色の違いを区別できないため）
        init_templates();
        auto set_it = button_templates_.find(color_dir);
        if (set_it == button_templates_.end())
        {
            ButtonTemplateSet set;
            for (const auto &name : template_names_for(color_dir))
            {
                TemplateEntry entry = load_template(color_dir, name);
                if (entry.gray_image.empty())
                    continue;
                if (entry.color_image.empty())
                {
                    set.fallback = true;
                    break;
                }
                const Mat &tmpl = entry.color_image;
                const int tw = tmpl.cols;
                const int th = tmpl.rows;
                const int n = tw * th;
                double sum_t[3] = {0.0, 0.0, 0.0};
                for (int y = 0; y < th; ++y)
                {
                    const uchar *tp = tmpl.ptr<uchar>(y);
                    for (int x = 0; x < tw; ++x)
                    {
                        for (int c = 0; c < 3; ++c)
                            sum_t[c] += tp[x * 3 + c];
                    }
                }
                ButtonTemplateEntry bt;
                bt.name = name;
                bt.w = tw;
                bt.h = th;
                bt.tprime.resize((size_t)n * 3);
                for (int y = 0; y < th; ++y)
                {
                    const uchar *tp = tmpl.ptr<uchar>(y);
                    float *op = bt.tprime.data() + (size_t)y * tw * 3;
                    for (int x = 0; x < tw; ++x)
                    {
                        for (int c = 0; c < 3; ++c)
                        {
                            const double mean = sum_t[c] / static_cast<double>(n);
                            const double d = static_cast<double>(tp[x * 3 + c]) - mean;
                            op[x * 3 + c] = static_cast<float>(d);
                            bt.norm += d * d;
                        }
                    }
                }
                bt.norm = std::sqrt(bt.norm);
                set.templates.push_back(std::move(bt));
            }
            set_it = button_templates_.emplace(color_dir, std::move(set)).first;
        }
        const ButtonTemplateSet &tmpl_set = set_it->second;
        if (tmpl_set.fallback)
            return match_templates(roi, color_dir, threshold);
        if (tmpl_set.templates.empty())
            return match_templates(roi, gray_dir, threshold);

        // 入力履歴のボタンアイコンは固定スロット（30px 間隔・最大3個）に
        // のみ描画される。探索をその候補位置（幅±3px、高さ0..3px）に限定し、
        // 照合式は OpenCV の TM_CCOEFF_NORMED（マルチチャンネル）と同じ式を使う。
        int slot0_center = 0;
        int slot_step = 0;
        if (player == "P1" && roi.cols == 113 && roi.rows == 34)
        {
            slot0_center = 16;
            slot_step = 30;
        }
        else if (player == "P2" && roi.cols == 110 && roi.rows == 34)
        {
            slot0_center = 92;
            slot_step = -30;
        }
        else
        {
            return match_templates(roi, color_dir, threshold);
        }
        if (roi.type() != CV_8UC3)
            return match_templates(roi, color_dir, threshold);
        constexpr int kMaxSlot = 2;
        constexpr int kXSlack = 2;
        constexpr int kYMax = 2;

        const int roi_w = roi.cols;
        const int roi_h = roi.rows;
        // 内積計算を float の連続配列で行うため、ROI を1回だけ変換する。
        Mat roi_f;
        roi.convertTo(roi_f, CV_32FC3);
        const float *roi_fp = roi_f.ptr<float>(0);
        // 窓内のチャンネル別合計・二乗和を求めるための積分画像。
        vector<long long> isum((size_t)(roi_w + 1) * (roi_h + 1) * 3, 0);
        vector<long long> isq((size_t)(roi_w + 1) * (roi_h + 1) * 3, 0);
        auto iidx = [roi_w](int y, int x, int c) -> size_t
        {
            return ((size_t)y * (roi_w + 1) + x) * 3 + c;
        };
        for (int y = 1; y <= roi_h; ++y)
        {
            const uchar *rp = roi.ptr<uchar>(y - 1);
            for (int x = 1; x <= roi_w; ++x)
            {
                const uchar *p = rp + (x - 1) * 3;
                for (int c = 0; c < 3; ++c)
                {
                    const long long v = p[c];
                    isum[iidx(y, x, c)] = v + isum[iidx(y - 1, x, c)] +
                                          isum[iidx(y, x - 1, c)] - isum[iidx(y - 1, x - 1, c)];
                    isq[iidx(y, x, c)] = v * v + isq[iidx(y - 1, x, c)] +
                                         isq[iidx(y, x - 1, c)] - isq[iidx(y - 1, x - 1, c)];
                }
            }
        }

        vector<GlyphMatch> results;
        SCANNER_PROF_BEGIN(t_btn_match_loop);
        for (const auto &bt : tmpl_set.templates)
        {
            const string &name = bt.name;
            if (bt.w > roi_w || bt.h > roi_h)
                continue;
            const int tw = bt.w;
            const int th = bt.h;
            const int n = tw * th;
            if (bt.norm < DBL_EPSILON)
                return match_templates(roi, color_dir, threshold);
            const double templ_norm = bt.norm;

            double best_val = -1.0;
            Point best_loc;
            const int y_max = std::min(kYMax, roi_h - th);
            for (int slot = 0; slot <= kMaxSlot; ++slot)
            {
                const int target_x = slot0_center + slot * slot_step - tw / 2;
                const int x_min = std::max(0, target_x - kXSlack);
                const int x_max = std::min(roi_w - tw, target_x + kXSlack);
                if (x_min > x_max || y_max < 0)
                    continue;

                for (int y = 0; y <= y_max; ++y)
                {
                    for (int x = x_min; x <= x_max; ++x)
                    {
                        float num_f = 0.0f;
#if defined(_M_X64) || defined(__SSE2__)
                        __m128 acc = _mm_setzero_ps();
                        float tail = 0.0f;
                        const int row_len = tw * 3;
                        for (int ty = 0; ty < th; ++ty)
                        {
                            const float *ir = roi_fp + (size_t)(y + ty) * roi_w * 3 + (size_t)x * 3;
                            const float *tp = bt.tprime.data() + (size_t)ty * row_len;
                            int k = 0;
                            for (; k + 3 < row_len; k += 4)
                            {
                                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(ir + k), _mm_loadu_ps(tp + k)));
                            }
                            for (; k < row_len; ++k)
                                tail += ir[k] * tp[k];
                        }
                        alignas(16) float lanes[4];
                        _mm_store_ps(lanes, acc);
                        num_f = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail;
#else
                        for (int ty = 0; ty < th; ++ty)
                        {
                            const float *ir = roi_fp + (size_t)(y + ty) * roi_w * 3 + (size_t)x * 3;
                            const float *tp = bt.tprime.data() + (size_t)ty * tw * 3;
                            const int row_len = tw * 3;
                            for (int k = 0; k < row_len; ++k)
                                num_f += ir[k] * tp[k];
                        }
#endif
                        const double num = static_cast<double>(num_f);

                        double wnd_sum2 = 0.0;
                        double wnd_mean2 = 0.0;
                        const int y2 = y + th;
                        const int x2 = x + tw;
                        for (int c = 0; c < 3; ++c)
                        {
                            const long long s = isum[iidx(y2, x2, c)] - isum[iidx(y, x2, c)] -
                                                isum[iidx(y2, x, c)] + isum[iidx(y, x, c)];
                            const long long q = isq[iidx(y2, x2, c)] - isq[iidx(y, x2, c)] -
                                                isq[iidx(y2, x, c)] + isq[iidx(y, x, c)];
                            wnd_sum2 += static_cast<double>(q);
                            wnd_mean2 += static_cast<double>(s) * static_cast<double>(s) / static_cast<double>(n);
                        }
                        double diff2 = std::max(wnd_sum2 - wnd_mean2, 0.0);
                        double score = 0.0;
                        if (diff2 <= std::min(0.5, 10.0 * FLT_EPSILON * wnd_sum2))
                        {
                            score = 0.0;
                        }
                        else
                        {
                            const double t = std::sqrt(diff2) * templ_norm;
                            if (std::fabs(num) < t)
                                score = num / t;
                            else if (std::fabs(num) < t * 1.125)
                                score = num > 0.0 ? 1.0 : -1.0;
                            else
                                score = 0.0;
                        }

                        if (score > best_val)
                        {
                            best_val = score;
                            best_loc = Point(x, y);
                        }
                    }
                }
            }

            if (best_val >= threshold)
            {
                GlyphMatch gm;
                gm.label = name;
                gm.confidence = best_val;
                gm.location = best_loc;
                results.push_back(gm);
            }
        }
        SCANNER_PROF_END(scanner_profile::Stage::InputButtonMatchLoop, t_btn_match_loop);

        // 同じ位置に複数ラベルが一致した場合は、信頼度の高い1つだけを残す
        sort(results.begin(), results.end(),
             [](const GlyphMatch &a, const GlyphMatch &b)
             {
                 return a.confidence > b.confidence;
             });

        vector<GlyphMatch> kept;
        for (const auto &cand : results)
        {
            bool duplicate = false;
            for (const auto &k : kept)
            {
                if (std::abs(cand.location.x - k.location.x) < 10 &&
                    std::abs(cand.location.y - k.location.y) < 10)
                {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate)
                kept.push_back(cand);
        }

        // 左から右の位置順に並べる（同時押しを位置順で保持する）
        sort(kept.begin(), kept.end(),
             [](const GlyphMatch &a, const GlyphMatch &b)
             {
                 return a.location.x < b.location.x;
             });

        return kept;
    }

    int InputTracker::read_counter(const Mat &roi)
    {
        if (roi.empty())
            return -1;

        SCANNER_PROF_BEGIN(t_counter_prep);
        Mat gray;
        if (roi.channels() == 1)
            gray = roi;
        else
            cvtColor(roi, gray, COLOR_BGR2GRAY);

        // カウンタの数字は白で描かれる。明るい画素を切り出して連結成分にする
        // （背景の壁が明るい場面でも数字だけが残るよう 225 で二値化する）
        Mat bw;
        threshold(gray, bw, 225, 255, THRESH_BINARY);

        Mat labels, stats, centroids;
        int n = connectedComponentsWithStats(bw, labels, stats, centroids, 8);

        struct Comp
        {
            int x, y, w, h, label;
        };
        vector<Comp> comps;
        for (int i = 1; i < n; ++i)
        {
            int x = stats.at<int>(i, CC_STAT_LEFT);
            int y = stats.at<int>(i, CC_STAT_TOP);
            int w = stats.at<int>(i, CC_STAT_WIDTH);
            int h = stats.at<int>(i, CC_STAT_HEIGHT);
            int area = stats.at<int>(i, CC_STAT_AREA);
            if (h < 12 || w < 2 || area < 15)
                continue;
            // 行の下部にある区切り線・ドットを除外する
            if (y + h >= gray.rows - 2)
                continue;
            comps.push_back({x, y, w, h, i});
        }
        SCANNER_PROF_END(scanner_profile::Stage::InputCounterPrep, t_counter_prep);
        if (comps.empty())
            return -1;

        sort(comps.begin(), comps.end(),
             [](const Comp &a, const Comp &b)
             { return a.x < b.x; });
        if (comps.size() > 2)
            return -1;

        SCANNER_PROF_BEGIN(t_counter_templates);
        // 数字テンプレートを二値化し、タイトな矩形に切り出して 16x24 に正規化する
        constexpr int kDigitW = 16;
        constexpr int kDigitH = 24;
        static const vector<string> digit_names = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
        if (!counter_digits_loaded_)
        {
            counter_digits_.clear();
            for (const auto &name : digit_names)
            {
                TemplateEntry te = load_template("num", name);
                if (te.gray_image.empty())
                    continue;
                Mat tbin;
                threshold(te.gray_image, tbin, 128, 255, THRESH_BINARY);
                int x0 = tbin.cols, y0 = tbin.rows, x1 = -1, y1 = -1;
                for (int y = 0; y < tbin.rows; ++y)
                {
                    for (int x = 0; x < tbin.cols; ++x)
                    {
                        if (tbin.at<uchar>(y, x) > 0)
                        {
                            x0 = min(x0, x);
                            y0 = min(y0, y);
                            x1 = max(x1, x);
                            y1 = max(y1, y);
                        }
                    }
                }
                if (x1 < x0)
                    continue;
                Mat tight = tbin(Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1));
                Mat norm_tpl;
                resize(tight, norm_tpl, Size(kDigitW, kDigitH), 0, 0, INTER_LINEAR);
                norm_tpl.convertTo(norm_tpl, CV_32F, 1.0 / 255.0);
                const int n = kDigitW * kDigitH;
                const float *p = norm_tpl.ptr<float>(0);
                double sum = 0.0;
                for (int i = 0; i < n; ++i)
                    sum += p[i];
                const double mean = sum / static_cast<double>(n);
                CounterDigitTemplate tpl;
                tpl.name = name;
                tpl.tprime.resize(n);
                double ssq = 0.0;
                for (int i = 0; i < n; ++i)
                {
                    const double d = static_cast<double>(p[i]) - mean;
                    tpl.tprime[i] = static_cast<float>(d);
                    ssq += d * d;
                }
                tpl.norm = std::sqrt(ssq);
                counter_digits_.push_back(std::move(tpl));
            }
            counter_digits_loaded_ = true;
        }
        SCANNER_PROF_END(scanner_profile::Stage::InputCounterTemplates, t_counter_templates);
        const auto &digits = counter_digits_;
        if (digits.empty())
            return -1;

        SCANNER_PROF_BEGIN(t_counter_match);
        string text;
        for (const auto &c : comps)
        {
            Mat comp_mask = (labels(Rect(c.x, c.y, c.w, c.h)) == c.label);
            Mat norm_comp;
            resize(comp_mask, norm_comp, Size(kDigitW, kDigitH), 0, 0, INTER_LINEAR);
            norm_comp.convertTo(norm_comp, CV_32F, 1.0 / 255.0);
            const int n = kDigitW * kDigitH;
            const float *ip = norm_comp.ptr<float>(0);
            double sum = 0.0;
            double sum_sq = 0.0;
            for (int i = 0; i < n; ++i)
            {
                sum += ip[i];
                sum_sq += static_cast<double>(ip[i]) * ip[i];
            }
            const double diff2 = std::max(sum_sq - sum * sum / static_cast<double>(n), 0.0);

            double best_score = -1.0;
            string best_label;
            for (const auto &d : digits)
            {
                double num = 0.0;
                for (int i = 0; i < n; ++i)
                    num += static_cast<double>(ip[i]) * d.tprime[i];

                double score = 0.0;
                if (diff2 <= std::min(0.5, 10.0 * FLT_EPSILON * sum_sq))
                {
                    score = 0.0;
                }
                else
                {
                    const double t = std::sqrt(diff2) * d.norm;
                    if (std::fabs(num) < t)
                        score = num / t;
                    else if (std::fabs(num) < t * 1.125)
                        score = num > 0.0 ? 1.0 : -1.0;
                    else
                        score = 0.0;
                }
                if (score > best_score)
                {
                    best_score = score;
                    best_label = d.name;
                }
            }
            if (best_score < counter_digit_min_score)
            {
                SCANNER_PROF_END(scanner_profile::Stage::InputCounterMatch, t_counter_match);
                return -1;
            }
            text += best_label;
        }
        SCANNER_PROF_END(scanner_profile::Stage::InputCounterMatch, t_counter_match);

        if (text.empty())
            return -1;
        try
        {
            return stoi(text);
        }
        catch (...)
        {
            return -1;
        }
    }

    // Compute per-pixel max channel and apply CLAHE to reduce tint and glow variance.
    Mat InputTracker::toMaxChannelAndClahe(const Mat &src)
    {
        if (src.empty())
            return Mat();

        Mat base;
        if (src.channels() >= 3)
        {
            std::vector<Mat> ch;
            split(src, ch);
            max(ch[0], ch[1], base);
            max(base, ch[2], base);
        }
        else
        {
            base = src.clone();
        }

        Ptr<CLAHE> clahe = createCLAHE(2.0, Size(4, 4));
        Mat enhanced;
        clahe->apply(base, enhanced);
        return enhanced;
    }

    ControlTypeResult InputTracker::detect_control_badge(const Mat &frame, double threshold, const std::string &player, const cv::Point &anchor_pos)
    {
        ControlTypeResult result;
        result.control_type = "";
        result.confidence = 0.0;
        result.resolved = false;

        // classic.png / modern.png は操作系分類器テンプレート（ボタングリフではない）
        // これらを明示的にマッチングして操作系を判定
        // テンプレートの実サイズを ROI 決定に使用
        TemplateEntry classic_entry = this->load_template("btn_classic", "classic");
        TemplateEntry modern_entry = this->load_template("btn_modern", "modern");
        Mat classic_tmpl = classic_entry.gray_image;
        Mat modern_tmpl = modern_entry.gray_image;

        // 両テンプレートのうち大きい方のサイズをベースに、マッチング用の余裕を持たせた ROI サイズを採用
        // ROI とテンプレートが同じサイズだと matchTemplate の試行位置が 1 か所になり、1px のずれで検出漏れするため
        int badge_w = 0;
        int badge_h = 0;
        if (!classic_tmpl.empty())
        {
            badge_w = std::max(badge_w, classic_tmpl.cols);
            badge_h = std::max(badge_h, classic_tmpl.rows);
        }
        if (!modern_tmpl.empty())
        {
            badge_w = std::max(badge_w, modern_tmpl.cols);
            badge_h = std::max(badge_h, modern_tmpl.rows);
        }
        // テンプレートがロードできない場合はフォールバック値
        if (badge_w == 0 || badge_h == 0)
        {
            badge_w = 48;
            badge_h = 48;
        }
        // ROI をテンプレートより大きめに取り、位置ずれを吸収する
        // const int roi_padding = 12;
        // badge_w += 2 * roi_padding;
        // badge_h += 2 * roi_padding;

        // 操作系バッジ位置 (anchor_pos はバッジ左上の絶対座標)
        // P1: x=-705, y=-27, P2: x=765, y=-27 (タイマー左上基準)
        int badge_x = anchor_pos.x;
        int badge_y = anchor_pos.y;

        // バッジ位置をクランプ
        int x_start = std::max(0, badge_x);
        int y_start = std::max(0, badge_y);
        int x_end = std::min(frame.cols, badge_x + badge_w);
        int y_end = std::min(frame.rows, badge_y + badge_h);

        Mat roi;
        if (x_end > x_start && y_end > y_start)
        {
            roi = frame.rowRange(y_start, y_end).colRange(x_start, x_end);
        }
        else
        {
            // フォールバック: 画面上部 1/3
            y_end = frame.rows / 3;
            int x_mid = frame.cols / 2;
            if (player == "P1")
            {
                roi = frame.rowRange(0, y_end).colRange(0, x_mid);
            }
            else if (player == "P2")
            {
                roi = frame.rowRange(0, y_end).colRange(x_mid, frame.cols);
            }
            else
            {
                roi = frame.rowRange(0, y_end);
            }
        }

        double classic_conf = 0.0;
        double modern_conf = 0.0;

        if (!classic_tmpl.empty())
        {
            Mat roi_gray, tmpl_gray;
            cvtColor(roi, roi_gray, COLOR_BGR2GRAY);
            if (classic_tmpl.channels() == 3)
                cvtColor(classic_tmpl, tmpl_gray, COLOR_BGR2GRAY);
            else
                tmpl_gray = classic_tmpl.clone();

            if (tmpl_gray.cols <= roi_gray.cols && tmpl_gray.rows <= roi_gray.rows)
            {
                Mat result_mat;
                matchTemplate(roi_gray, tmpl_gray, result_mat, TM_CCOEFF_NORMED);
                double min_val, max_val;
                Point min_loc, max_loc;
                minMaxLoc(result_mat, &min_val, &max_val, &min_loc, &max_loc);
                classic_conf = max_val;
                if (classic_conf >= threshold)
                    result.location = max_loc;
            }
        }

        if (!modern_tmpl.empty())
        {
            Mat roi_gray, tmpl_gray;
            cvtColor(roi, roi_gray, COLOR_BGR2GRAY);
            if (modern_tmpl.channels() == 3)
                cvtColor(modern_tmpl, tmpl_gray, COLOR_BGR2GRAY);
            else
                tmpl_gray = modern_tmpl.clone();

            roi_gray = toMaxChannelAndClahe(roi);
            tmpl_gray = toMaxChannelAndClahe(modern_tmpl);

            if (tmpl_gray.cols <= roi_gray.cols && tmpl_gray.rows <= roi_gray.rows)
            {
                Mat result_mat;
                matchTemplate(roi_gray, tmpl_gray, result_mat, TM_CCOEFF_NORMED);
                double min_val, max_val;
                Point min_loc, max_loc;
                minMaxLoc(result_mat, &min_val, &max_val, &min_loc, &max_loc);
                modern_conf = max_val;
                if (modern_conf >= threshold)
                    result.location = max_loc;
            }
        }

        // どちらも閾値未満の場合は control_type は空文字（未判定）
        if (classic_conf < threshold && modern_conf < threshold)
        {
            // フォールバック: 入力ボタングリフから操作系を推定
            // classic: LP/MP/HP/LK/MK/HK, modern: L/M/H/SP/AUTO/DP/DI
            double fallback_threshold = threshold * 0.75;
            auto classic_btn_matches = this->match_templates(roi, "btn_classic", fallback_threshold);
            auto modern_btn_matches = this->match_templates(roi, "btn_modern", fallback_threshold);

            if (!modern_btn_matches.empty() && classic_btn_matches.empty())
            {
                result.control_type = "modern";
                result.confidence = modern_btn_matches[0].confidence;
                result.location = modern_btn_matches[0].location;
                result.resolved = true;
                return result;
            }
            if (!classic_btn_matches.empty() && modern_btn_matches.empty())
            {
                result.control_type = "classic";
                result.confidence = classic_btn_matches[0].confidence;
                result.location = classic_btn_matches[0].location;
                result.resolved = true;
                return result;
            }

            result.control_type = "";
            result.confidence = 0.0;
            result.resolved = false;
            return result;
        }

        // 両方検出された場合は信頼度の高い方を採用
        // 位置情報も保存（キャラクター名ROI計算用）
        if (classic_conf >= modern_conf)
        {
            result.control_type = "classic";
            result.confidence = classic_conf;
        }
        else
        {
            result.control_type = "modern";
            result.confidence = modern_conf;
        }
        result.resolved = true;

        return result;
    }

    ControlTypeResult InputTracker::resolve_control_type(const Mat &frame, double threshold, const std::string &player, const cv::Point &anchor_pos)
    {
        return detect_control_badge(frame, threshold, player, anchor_pos);
    }

    void InputTracker::set_control_type(const std::string &player, const std::string &control_type)
    {
        if (player == "P1")
            control_type_p1_ = control_type;
        else if (player == "P2")
            control_type_p2_ = control_type;
    }

    void InputTracker::set_control_icon_offset(const std::string &player, int offset_x, int offset_y)
    {
        if (player == "P1")
        {
            control_icon_offset_p1_ = cv::Point(offset_x, offset_y);
            control_icon_offset_set_p1_ = true;
        }
        else if (player == "P2")
        {
            control_icon_offset_p2_ = cv::Point(offset_x, offset_y);
            control_icon_offset_set_p2_ = true;
        }
    }

    cv::Point InputTracker::get_control_icon_offset(const std::string &player) const
    {
        if (player == "P1" && control_icon_offset_set_p1_)
            return control_icon_offset_p1_;
        if (player == "P2" && control_icon_offset_set_p2_)
            return control_icon_offset_p2_;
        return cv::Point(0, 0);
    }

    void InputTracker::set_anchor_position(const cv::Point &pos)
    {
        anchor_position_ = pos;
        anchor_position_set_ = true;
    }

    InputRow InputTracker::read_input_row(const Mat &frame, const std::string &player)
    {
        InputRow row;
        row.row_index = 0;
        row.counter_value = -1;
        row.valid = false;

        if (frame.empty())
            return row;

        // 入力履歴の座標は正規化 1920x1080 基準。異なるサイズはリサイズして合わせる
        Mat resized;
        const Mat *src = &frame;
        if (frame.cols != 1920 || frame.rows != 1080)
        {
            resize(frame, resized, Size(1920, 1080), 0, 0, INTER_AREA);
            src = &resized;
        }

        const int row_y = hud_offset::INPUT_ROW_TOP_Y;
        if (row_y < 0 || row_y + hud_offset::INPUT_ROW_PITCH > src->rows)
            return row;

        int counter_x0, counter_x1, dir_x0, dir_x1, btn_x0, btn_x1;
        if (player == "P2")
        {
            counter_x0 = hud_offset::INPUT_P2_COUNTER_X0;
            counter_x1 = hud_offset::INPUT_P2_COUNTER_X1;
            dir_x0 = hud_offset::INPUT_P2_DIR_X0;
            dir_x1 = hud_offset::INPUT_P2_DIR_X1;
            btn_x0 = hud_offset::INPUT_P2_BTN_X0;
            btn_x1 = hud_offset::INPUT_P2_BTN_X1;
        }
        else
        {
            counter_x0 = hud_offset::INPUT_P1_COUNTER_X0;
            counter_x1 = hud_offset::INPUT_P1_COUNTER_X1;
            dir_x0 = hud_offset::INPUT_P1_DIR_X0;
            dir_x1 = hud_offset::INPUT_P1_DIR_X1;
            btn_x0 = hud_offset::INPUT_P1_BTN_X0;
            btn_x1 = hud_offset::INPUT_P1_BTN_X1;
        }

        Mat counter_roi = (*src)(Rect(counter_x0, row_y, counter_x1 - counter_x0, hud_offset::INPUT_ROW_PITCH));
        Mat dir_roi = (*src)(Rect(dir_x0, row_y, dir_x1 - dir_x0, hud_offset::INPUT_ROW_PITCH));
        Mat btn_roi = (*src)(Rect(btn_x0, row_y, btn_x1 - btn_x0, hud_offset::INPUT_ROW_PITCH));

        SCANNER_PROF_BEGIN(t_counter);
        row.counter_value = read_counter(counter_roi);
        SCANNER_PROF_END(scanner_profile::Stage::InputCounter, t_counter);
        SCANNER_PROF_BEGIN(t_directions);
        row.directions = match_directions(dir_roi, input_glyph_threshold, player);
        SCANNER_PROF_END(scanner_profile::Stage::InputDirections, t_directions);

        // プレイヤーごとに設定された操作系を使用（未設定は classic）
        string control_type = "classic";
        if (player == "P1" && !control_type_p1_.empty())
            control_type = control_type_p1_;
        else if (player == "P2" && !control_type_p2_.empty())
            control_type = control_type_p2_;

        SCANNER_PROF_BEGIN(t_buttons);
        row.buttons = match_buttons(btn_roi, button_glyph_threshold, control_type, player);
        SCANNER_PROF_END(scanner_profile::Stage::InputButtons, t_buttons);

        // ニュートラル: 方向グリフが無く、カウンターだけ読めている行
        if (row.directions.empty() && row.counter_value > 0)
        {
            GlyphMatch neutral;
            neutral.label = "5";
            neutral.confidence = 1.0;
            neutral.location = Point(0, 0);
            row.directions.push_back(neutral);
        }

        // 空行（カウンターも無く、グリフも無い）は無効
        row.valid = (row.counter_value > 0 || !row.directions.empty() || !row.buttons.empty());

        return row;
    }

    void InputTracker::update_player(PlayerState &state, const std::string &player,
                                     const Mat &frame, int frame_number,
                                     std::vector<InputEventRecord> &completed)
    {
        InputRow row;
        SCANNER_PROF_BEGIN(t_read_row);
        row = read_input_row(frame, player);
        SCANNER_PROF_END(player == "P2" ? scanner_profile::Stage::InputReadRowP2
                                        : scanner_profile::Stage::InputReadRowP1,
                         t_read_row);
        if (!row.valid)
            return;

        const vector<string> dirs = sorted_labels(row.directions);
        const vector<string> btns = sorted_labels(row.buttons);

        bool new_event = false;
        if (!state.has_active)
        {
            new_event = true;
        }
        else if (dirs != state.active.directions || btns != state.active.buttons)
        {
            new_event = true;
        }
        else if (row.counter_value == 1 && state.last_counter > 1)
        {
            // 同じ入力でもカウンターが 1 に戻ったら別イベント（連打など）
            new_event = true;
        }

        if (new_event)
        {
            if (state.has_active)
            {
                state.active.frame_end = frame_number - 1;
                if (state.last_counter > 0)
                    state.active.hold_frames = state.last_counter;
                else
                    state.active.hold_frames = state.active.frame_end - state.active.frame_start + 1;
                completed.push_back(state.active);
            }

            state.active = InputEventRecord();
            state.active.player = player;
            state.active.frame_start = frame_number;
            state.active.frame_end = frame_number;
            state.active.directions = dirs;
            state.active.buttons = btns;
            state.active.counter_value = row.counter_value;
            state.active.hold_frames = 1;
            state.has_active = true;
        }
        else
        {
            state.active.frame_end = frame_number;
            state.active.counter_value = row.counter_value;
            if (row.counter_value > 0)
                state.active.hold_frames = row.counter_value;
            else
                state.active.hold_frames = frame_number - state.active.frame_start + 1;
        }

        state.last_counter = row.counter_value;
    }

    void InputTracker::update_input_events(const Mat &frame, int frame_number,
                                           std::vector<InputEventRecord> &completed)
    {
        update_player(state_p1_, "P1", frame, frame_number, completed);
        update_player(state_p2_, "P2", frame, frame_number, completed);
    }

    const InputEventRecord *InputTracker::current_event(const std::string &player) const
    {
        if (player == "P1" && state_p1_.has_active)
            return &state_p1_.active;
        if (player == "P2" && state_p2_.has_active)
            return &state_p2_.active;
        return nullptr;
    }

} // namespace st6
