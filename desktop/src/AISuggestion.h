#pragma once
#include "Score.h"
#include <juce_core/juce_core.h>
namespace studio {
inline Score applySuggestion(const Score& original, const std::string& id, const juce::var& response) {
    if (!response.isObject() || response["track_id"].toString().toStdString()!=id || !response["notes"].isArray())
        throw std::runtime_error("模型声部或建议格式不符");
    Score next=original;
    auto target=std::find_if(next.tracks.begin(),next.tracks.end(),[&](const Track& t) { return t.id==id; });
    if(target==next.tracks.end() || target->notes.empty()) throw std::runtime_error("续写目标不存在或没有音符");
    const auto number=[](const juce::var& v) {
        if (!v.isInt() && !v.isInt64() && !v.isDouble()) throw std::runtime_error("模型音符字段不是数字");
        const double n=static_cast<double>(v);
        if(!std::isfinite(n)) throw std::runtime_error("模型返回了非有限音符");
        return n;
    };
    double endOriginal=0;
    for(const auto& n:target->notes) endOriginal=std::max(endOriginal,n.start+n.duration);
    const double start=std::ceil((endOriginal-1e-8)/next.barBeats())*next.barBeats();
    if (std::abs(number(response["start_beat"])-start)>1e-6 || std::abs(number(response["end_beat"])-(start+next.barBeats()))>1e-6)
        throw std::runtime_error("模型续写区间与请求不符");
    const auto& notes=*response["notes"].getArray();
    if(notes.isEmpty() || notes.size()>128) throw std::runtime_error("模型续写为空或超过128个音符");
    for(const auto& v:notes) {
        if(!v.isObject()) throw std::runtime_error("模型音符格式无效");
        const double p=number(v["pitch"]), velocity=number(v["velocity"]);
        if(p!=std::floor(p) || p<0 || p>127 || velocity!=std::floor(velocity) || velocity<1 || velocity>127)
            throw std::runtime_error("模型音高或力度无效");
        Note n {static_cast<int>(p),number(v["start_beat"]),number(v["duration_beats"]),static_cast<int>(velocity)};
        if(n.start<start-1e-6 || n.duration<=0 || n.start+n.duration>start+next.barBeats()+1e-6)
            throw std::runtime_error("模型音符超出续写区间");
        for(const auto& old:target->notes) if(old.pitch==n.pitch && old.start<n.start+n.duration-1e-6 && n.start<old.start+old.duration-1e-6)
            throw std::runtime_error("模型生成同音高重叠；没有修改原工程");
        target->notes.push_back(n);
    }
    next.bars=std::max(next.bars,static_cast<int>(std::ceil((start+next.barBeats())/next.barBeats())));
    validate(next); return next;
}
}
