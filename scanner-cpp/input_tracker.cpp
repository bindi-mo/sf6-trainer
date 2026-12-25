#include "input_tracker.h"
#include "hud_offset.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cstring>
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

    vector<GlyphMatch> InputTracker::match_directions(const Mat &roi, double iou_threshold)
    {
        // 方向矢印は白い図形（黒縁取り）。明るさで二値化してから、矢印テンプレートとの
        // IoU（一致度）で照合する。背景が明るい場面や発光でも安定する。
        // ニュートラル「N」は円形のため、矢印との IoU は最大でも 0.45 程度にしかならない。
        if (roi.empty())
            return {};

        Mat gray;
        if (roi.channels() == 1)
            gray = roi;
        else
            cvtColor(roi, gray, COLOR_BGR2GRAY);

        Mat bin;
        threshold(gray, bin, 220, 1, THRESH_BINARY);
        bin.convertTo(bin, CV_32F);

        GlyphMatch best;
        double best_score = -1.0;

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

            Mat tight = tmpl_bin(Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1));
            if (tight.cols > bin.cols || tight.rows > bin.rows)
                continue;

            const double tsum = countNonZero(tight);

            Mat win_sum, inter;
            matchTemplate(bin, Mat::ones(tight.size(), CV_32F), win_sum, TM_CCORR);
            Mat tf;
            tight.convertTo(tf, CV_32F);
            matchTemplate(bin, tf, inter, TM_CCORR);

            Mat uni = win_sum + tsum - inter;
            Mat iou;
            divide(inter, uni, iou);

            double max_val = 0.0;
            Point max_loc;
            minMaxLoc(iou, nullptr, &max_val, nullptr, &max_loc);

            if (max_val >= iou_threshold && max_val > best_score)
            {
                best_score = max_val;
                best.label = name;
                best.confidence = max_val;
                best.location = max_loc;
            }
        }

        if (best_score < 0.0)
            return {};
        return {best};
    }

    vector<GlyphMatch> InputTracker::match_buttons(const Mat &roi, double threshold,
                                                   const std::string &control_type)
    {
        const string gray_dir = (control_type == "modern") ? "btn_modern" : "btn_classic";
        const string color_dir = (control_type == "modern") ? "btn_modern_color" : "btn_classic_color";

        // カラーテンプレートが1枚でもあればカラーのみで照合する
        // （グレースケールのボタンは色の違いを区別できないため）
        init_templates();
        bool has_color = false;
        for (const auto &name : template_names_for(color_dir))
        {
            if (!load_template(color_dir, name).color_image.empty())
            {
                has_color = true;
                break;
            }
        }

        return match_templates(roi, has_color ? color_dir : gray_dir, threshold);
    }

    int InputTracker::read_counter(const Mat &roi)
    {
        if (roi.empty())
            return -1;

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
        if (comps.empty())
            return -1;

        sort(comps.begin(), comps.end(),
             [](const Comp &a, const Comp &b)
             { return a.x < b.x; });
        if (comps.size() > 2)
            return -1;

        // 数字テンプレートを二値化し、タイトな矩形に切り出して 16x24 に正規化する
        constexpr int kDigitW = 16;
        constexpr int kDigitH = 24;
        static const vector<string> digit_names = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
        vector<pair<string, Mat>> digits;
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
            digits.push_back({name, norm_tpl});
        }
        if (digits.empty())
            return -1;

        string text;
        for (const auto &c : comps)
        {
            Mat comp_mask = (labels(Rect(c.x, c.y, c.w, c.h)) == c.label);
            Mat norm_comp;
            resize(comp_mask, norm_comp, Size(kDigitW, kDigitH), 0, 0, INTER_LINEAR);
            norm_comp.convertTo(norm_comp, CV_32F, 1.0 / 255.0);

            double best_score = -1.0;
            string best_label;
            for (const auto &d : digits)
            {
                Mat corr;
                matchTemplate(norm_comp, d.second, corr, TM_CCOEFF_NORMED);
                double score = corr.at<float>(0, 0);
                if (score > best_score)
                {
                    best_score = score;
                    best_label = d.first;
                }
            }
            if (best_score < counter_digit_min_score)
                return -1;
            text += best_label;
        }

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

        row.counter_value = read_counter(counter_roi);
        row.directions = match_directions(dir_roi, input_glyph_threshold);

        // プレイヤーごとに設定された操作系を使用（未設定は classic）
        string control_type = "classic";
        if (player == "P1" && !control_type_p1_.empty())
            control_type = control_type_p1_;
        else if (player == "P2" && !control_type_p2_.empty())
            control_type = control_type_p2_;

        row.buttons = match_buttons(btn_roi, button_glyph_threshold, control_type);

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
        InputRow row = read_input_row(frame, player);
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
