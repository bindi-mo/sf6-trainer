#ifndef TEMPLATE_ENTRY_H
#define TEMPLATE_ENTRY_H

#include <opencv2/core.hpp>
#include <string>

// 汎用テンプレートエントリ。全テンプレート管理クラスで共通利用する。
struct TemplateEntry
{
    std::string name;
    cv::Mat gray_image; // グレースケール画像 (CV_8UC1)
};

// 後方互換性のためのエイリアス
using CharNameTemplate = TemplateEntry;

#endif // TEMPLATE_ENTRY_H
