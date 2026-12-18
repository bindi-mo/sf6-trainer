#ifndef TEMPLATE_ENTRY_H
#define TEMPLATE_ENTRY_H

#include <opencv2/core.hpp>
#include <string>

// 汎用テンプレートエントリ。全テンプレート管理クラスで共通利用する。
struct TemplateEntry
{
    std::string name;
    cv::Mat image;          // 元画像 (BGR)
    cv::Mat gray_img;       // グレースケール版
    cv::Mat max_channel_img; // 最大チャンネル版
};

// 後方互換性のためのエイリアス
using CharNameTemplate = TemplateEntry;

#endif // TEMPLATE_ENTRY_H
